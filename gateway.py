import asyncio
from datetime import datetime, timezone
from contextlib import aclosing
from dataclasses import dataclass
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import re
import tempfile
import time
from uuid import uuid4

from claude_agent_sdk import (
    AssistantMessage, ClaudeAgentOptions, HookMatcher, ResultError, ResultMessage,
    InMemorySessionStore, StreamEvent, TextBlock, ToolUseBlock, create_sdk_mcp_server,
    project_key_for_directory, query, tool,
)


DEFAULT_MODELS = ('claude-opus-5-5', 'sonnet', 'haiku')
PREFIX = 'mcp__client__'
NAME = re.compile(r'[A-Za-z0-9_-]{1,64}')
CALL_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
MAX_BODY = 16 * 1024 * 1024
WIRE_ENV = {
    'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
    'CLAUDE_CODE_DISABLE_TERMINAL_TITLE': '1',
    'CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK': '1',
    'CLAUDE_CODE_DISABLE_REFUSAL_RETRY': '1',
    'CLAUDE_CODE_DISABLE_REPLAYED_THINKING_PROBE': '1',
    'CLAUDE_CODE_MAX_RETRIES': '0',
    'CLAUDE_CODE_RETRY_WATCHDOG': '0',
    'DISABLE_AUTO_COMPACT': '1',
    'DISABLE_AUTOUPDATER': '1',
    # Keep SDK-generated breakpoints at the same TTL as our prefix breakpoint.
    'FORCE_PROMPT_CACHING_5M': '1',
}


class Invalid(ValueError):
    def __init__(self, field, message):
        super().__init__(f'{field}: {message}')
        self.field = field


class UpstreamError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def uid(prefix):
    return prefix + uuid4().hex


def dumps(value):
    return json.dumps(value, ensure_ascii=True, separators=(',', ':'), allow_nan=False)


def invalid_constant(value):
    raise ValueError(f'Invalid JSON constant: {value}')


def fields(obj, allowed, field):
    if not isinstance(obj, dict):
        raise Invalid(field, 'expected an object')
    for key in obj.keys() - set(allowed.split()):
        raise Invalid(f'{field}.{key}' if field else key, 'unsupported field')


def text(value, field):
    if not isinstance(value, str):
        raise Invalid(field, 'expected a string')
    return value


def message_text(value, field, accepted):
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or not value:
        raise Invalid(field, 'expected a string or nonempty list of text blocks')
    parts = []
    for i, block in enumerate(value):
        path = f'{field}[{i}]'
        fields(block, 'type text annotations', path)
        if block.get('type') not in accepted:
            raise Invalid(f'{path}.type', 'unsupported content type; only text is supported')
        if block.get('annotations') not in (None, []):
            raise Invalid(f'{path}.annotations', 'annotations are not supported')
        parts.append(text(block.get('text'), f'{path}.text'))
    return '\n'.join(parts)


@dataclass
class Request:
    model: str
    stream: bool
    instructions: str
    turns: list
    tools: list
    max_output_tokens: int | None
    effort: str | None


def parse(body):
    fields(body, 'model input instructions stream tools tool_choice store previous_response_id '
           'parallel_tool_calls max_output_tokens reasoning include', '')
    model = text(body.get('model'), 'model')
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', model) or model.startswith('-'):
        raise Invalid('model', 'expected a Claude model name or alias')
    if body.get('previous_response_id') is not None:
        raise Invalid('previous_response_id', 'resend the full transcript in input')
    if body.get('store', False) is not False:
        raise Invalid('store', 'only false is supported')
    stream = body.get('stream', False)
    if not isinstance(stream, bool):
        raise Invalid('stream', 'expected a boolean')
    if body.get('parallel_tool_calls', True) is not True:
        raise Invalid('parallel_tool_calls', 'disabling parallel tool calls is not supported')
    if body.get('include') not in (None, []):
        raise Invalid('include', 'additional output fields are not supported')
    max_tokens = body.get('max_output_tokens')
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 16):
        raise Invalid('max_output_tokens', 'expected an integer of at least 16')
    effort = None
    if body.get('reasoning') is not None:
        reasoning = body['reasoning']
        fields(reasoning, 'effort', 'reasoning')
        effort = reasoning.get('effort')
        if effort not in (None, 'low', 'medium', 'high'):
            raise Invalid('reasoning.effort', 'supported values are low, medium, and high')
    instructions = []
    if body.get('instructions') is not None:
        instructions.append(text(body['instructions'], 'instructions'))
    tools = body.get('tools', [])
    if not isinstance(tools, list):
        raise Invalid('tools', 'expected a list')
    names = set()
    specs = []
    for i, spec in enumerate(tools):
        path = f'tools[{i}]'
        fields(spec, 'type name description parameters strict', path)
        if spec.get('type') != 'function':
            raise Invalid(f'{path}.type', 'only client-declared functions are supported')
        name = text(spec.get('name'), f'{path}.name')
        if not NAME.fullmatch(name) or name in names:
            raise Invalid(f'{path}.name', 'invalid or duplicate function name')
        names.add(name)
        if spec.get('strict') is not None and spec['strict'] is not False:
            raise Invalid(f'{path}.strict', 'strict schema enforcement is not supported')
        schema = spec.get('parameters')
        if schema is None:
            schema = {'type': 'object', 'properties': {}}
        if (not isinstance(schema, dict) or schema.get('type') != 'object'
                or not isinstance(schema.get('properties', {}), dict)):
            raise Invalid(f'{path}.parameters', 'expected an object JSON Schema')
        specs.append((name, text(spec.get('description') or '', f'{path}.description'),
                      {'properties': {}, **schema}))
    choice = body.get('tool_choice', 'auto')
    if choice == 'none':
        specs = []
    elif choice != 'auto':
        raise Invalid('tool_choice', 'supported values are auto and none')

    items = body.get('input')
    if isinstance(items, str):
        items = [{'role': 'user', 'content': items}]
    if not isinstance(items, list) or not items:
        raise Invalid('input', 'expected a string or nonempty transcript')
    turns = []
    pending = set()
    seen = set()
    collecting_outputs = False

    def add(role, block):
        if turns and turns[-1]['type'] == role:
            turns[-1]['message']['content'].append(block)
        else:
            turns.append({'type': role, 'message': {'role': role, 'content': [block]},
                          'parent_tool_use_id': None})

    for i, item in enumerate(items):
        path = f'input[{i}]'
        if not isinstance(item, dict):
            raise Invalid(path, 'expected an object')
        kind = item.get('type', 'message')
        if kind == 'message':
            fields(item, 'type role content id status phase', path)
            role = item.get('role')
            if role not in ('system', 'developer', 'user', 'assistant'):
                raise Invalid(f'{path}.role', 'unsupported message role')
            value = message_text(item.get('content'), f'{path}.content',
                                 ('output_text', 'input_text') if role == 'assistant' else ('input_text',))
            if role in ('system', 'developer'):
                if turns:
                    raise Invalid(f'{path}.role', 'system and developer messages must appear before dialogue')
                instructions.append(value)
                continue
            if pending and (role != 'assistant' or collecting_outputs):
                raise Invalid(path, 'supply all outstanding function outputs before continuing')
            add(role, {'type': 'text', 'text': value})
        elif kind == 'function_call':
            fields(item, 'type call_id name arguments id status', path)
            call = text(item.get('call_id'), f'{path}.call_id')
            name = text(item.get('name'), f'{path}.name')
            if not CALL_ID.fullmatch(call) or call in seen:
                raise Invalid(f'{path}.call_id', 'invalid or duplicate call ID')
            if not NAME.fullmatch(name):
                raise Invalid(f'{path}.name', 'invalid function name')
            if pending and collecting_outputs:
                raise Invalid(path, 'finish the previous batch of tool outputs first')
            arg = text(item.get('arguments'), f'{path}.arguments')
            try:
                arg = json.loads(arg, parse_constant=invalid_constant)
                dumps(arg)
            except (ValueError, RecursionError):
                raise Invalid(f'{path}.arguments', 'expected a JSON-encoded object') from None
            if not isinstance(arg, dict):
                raise Invalid(f'{path}.arguments', 'expected a JSON-encoded object')
            seen.add(call)
            pending.add(call)
            collecting_outputs = False
            add('assistant', {'type': 'tool_use', 'id': call, 'name': PREFIX + name, 'input': arg})
        elif kind == 'function_call_output':
            fields(item, 'type call_id output id status', path)
            call = text(item.get('call_id'), f'{path}.call_id')
            if call not in pending:
                raise Invalid(f'{path}.call_id', 'does not match an outstanding function call')
            value = message_text(item.get('output'), f'{path}.output', ('input_text',))
            pending.remove(call)
            collecting_outputs = True
            add('user', {'type': 'tool_result', 'tool_use_id': call, 'content': value})
        else:
            raise Invalid(f'{path}.type', 'unsupported input item type')
    if pending:
        raise Invalid('input', 'missing matching function_call_output items')
    if not turns or turns[0]['type'] != 'user' or turns[-1]['type'] != 'user':
        raise Invalid('input', 'dialogue must begin and end with user input or tool results')
    return Request(model, stream, '\n\n'.join(instructions), turns, specs, max_tokens, effort)


def sdk_error_status(result):
    status = result.api_error_status
    return status if status in (400, 401, 403, 429, 503, 529) else 502


async def inference(request, cwd):
    # Mark a replayed user turn, before the SDK's trailing environment block.
    # Live input and replayed history are rendered differently by the SDK.
    turn = request.turns[-3] if len(request.turns) >= 3 else request.turns[-1]
    block = turn['message']['content'][-1]
    if block['type'] != 'text' or block['text'].strip():
        block['cache_control'] = {'type': 'ephemeral'}
    # The SDK repairs trailing tool_use blocks in stored history as interrupted.
    # Replay the last assistant call batch immediately before its live results.
    live_start = -2 if request.turns[-1]['message']['content'][0]['type'] == 'tool_result' else -1

    async def replay():
        for turn in request.turns[live_start:]:
            yield turn

    async def never_execute(_args):
        raise RuntimeError('Client tools must be deferred, never executed by the gateway')

    deferred = set()

    async def defer(data, call_id, _context):
        if data['tool_name'] not in allowed or not call_id:
            return {'hookSpecificOutput': {'hookEventName': 'PreToolUse',
                                           'permissionDecision': 'deny'}}
        deferred.add(call_id)
        return {'hookSpecificOutput': {'hookEventName': 'PreToolUse',
                                       'permissionDecision': 'defer'}}

    allowed = {PREFIX + name for name, _, _ in request.tools}
    servers = {}
    if request.tools:
        specs = [tool(name, description, schema)(never_execute)
                 for name, description, schema in request.tools]
        servers['client'] = create_sdk_mcp_server('client', tools=specs)
    env = WIRE_ENV.copy()
    if request.max_output_tokens is not None:
        env['CLAUDE_CODE_MAX_OUTPUT_TOKENS'] = str(request.max_output_tokens)
    resume = None
    store = None
    if request.turns[:live_start]:
        # User frames on SDK stdin each start a turn. Seed history instead,
        # using a new request-local session containing only client input.
        resume = str(uuid4())
        store = InMemorySessionStore()
        key = {'project_key': project_key_for_directory(cwd), 'session_id': resume}
        entries = []
        parent = None
        for turn in request.turns[:live_start]:
            uuid = str(uuid4())
            message = dict(turn['message'])
            if turn['type'] == 'assistant':
                message.update(id=uid('msg_'), model=request.model, type='message',
                               stop_reason='tool_use' if any(b['type'] == 'tool_use'
                                                             for b in message['content']) else 'end_turn',
                               stop_sequence=None, usage={'input_tokens': 0, 'output_tokens': 0})
            entries.append({'type': turn['type'], 'message': message, 'uuid': uuid,
                            'parentUuid': parent, 'sessionId': resume, 'cwd': cwd,
                            'timestamp': datetime.now(timezone.utc).isoformat(),
                            'isSidechain': False, 'userType': 'external'})
            parent = uuid
        await store.append(key, entries)
    options = ClaudeAgentOptions(
        model=request.model, cwd=cwd, system_prompt=request.instructions or 'You are a helpful assistant.',
        tools=[], allowed_tools=sorted(allowed), mcp_servers=servers, strict_mcp_config=True,
        setting_sources=[], max_turns=1, effort=request.effort, env=env,
        extra_args={'no-session-persistence': None, 'disable-slash-commands': None},
        hooks={'PreToolUse': [HookMatcher(hooks=[defer])]} if allowed else {},
        include_partial_messages=request.stream, resume=resume, session_store=store,
    )
    result = None
    calls = set()
    async with aclosing(query(prompt=replay(), options=options)) as run:
        async for msg in run:
            if isinstance(msg, StreamEvent) and msg.parent_tool_use_id is None:
                event = msg.event
                if event.get('type') == 'content_block_delta':
                    delta = event.get('delta', {})
                    if delta.get('type') == 'text_delta':
                        yield 'delta', delta['text']
            if isinstance(msg, AssistantMessage) and msg.parent_tool_use_id is None:
                if msg.error:
                    continue
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        yield 'text', block.text
                    elif isinstance(block, ToolUseBlock):
                        if block.name not in allowed:
                            raise UpstreamError('Claude returned an undeclared function')
                        if block.id not in calls:
                            calls.add(block.id)
                            yield 'call', block
            if isinstance(msg, ResultMessage):
                result = msg
    if result is None:
        raise UpstreamError('Claude SDK ended without a result')
    if result.is_error:
        raise UpstreamError('Claude SDK reported an inference error', sdk_error_status(result))
    if calls != deferred:
        raise UpstreamError('Claude SDK did not defer all tool calls')
    yield 'result', result


class Response:
    def __init__(self, request, send):
        self.send = send
        self.sequence = 0
        self.current = None
        self.response = {'id': uid('resp_'), 'object': 'response', 'created_at': int(time.time()),
                         'status': 'in_progress', 'model': request.model, 'output': [],
                         'error': None, 'incomplete_details': None, 'usage': None}

    def event(self, event, **data):
        self.send(event, {'type': event, 'sequence_number': self.sequence, **data})
        self.sequence += 1

    def added(self, item):
        index = len(self.response['output'])
        self.response['output'].append(item)
        self.event('response.output_item.added', output_index=index, item=item)
        return index

    def text_delta(self, delta):
        if self.current is None:
            item = {'type': 'message', 'id': uid('msg_'), 'role': 'assistant',
                    'content': [], 'status': 'in_progress'}
            index = self.added(item)
            part = {'type': 'output_text', 'text': '', 'annotations': []}
            item['content'].append(part)
            self.event('response.content_part.added', item_id=item['id'], output_index=index,
                       content_index=0, part=part)
            self.current = (index, item, part)
        index, item, _ = self.current
        self.event('response.output_text.delta', item_id=item['id'], output_index=index,
                   content_index=0, delta=delta, logprobs=[])

    def finish_text(self, text):
        if self.current is None:
            self.text_delta(text)
        index, item, part = self.current
        self.current = None
        part['text'] = text
        item['status'] = 'completed'
        position = {'item_id': item['id'], 'output_index': index, 'content_index': 0}
        self.event('response.output_text.done', **position, text=text, logprobs=[])
        self.event('response.content_part.done', **position, part=part)
        self.event('response.output_item.done', output_index=index, item=item)

    def call(self, block):
        args = dumps(block.input)
        item = {'type': 'function_call', 'id': uid('fc_'), 'call_id': block.id,
                'status': 'in_progress', 'name': block.name[len(PREFIX):], 'arguments': ''}
        index = self.added(item)
        position = {'item_id': item['id'], 'output_index': index}
        self.event('response.function_call_arguments.delta', **position, delta=args)
        self.event('response.function_call_arguments.done', **position, arguments=args)
        item.update(status='completed', arguments=args)
        self.event('response.output_item.done', output_index=index, item=item)

    def finish(self, result):
        usage = result.usage or {}
        cached = usage.get('cache_read_input_tokens') or 0
        inp = (usage.get('input_tokens') or 0) + (usage.get('cache_creation_input_tokens') or 0) + cached
        out = usage.get('output_tokens') or 0
        self.response['usage'] = {'input_tokens': inp, 'input_tokens_details': {'cached_tokens': cached},
                                  'output_tokens': out, 'output_tokens_details': {'reasoning_tokens': 0},
                                  'total_tokens': inp + out}
        if result.stop_reason == 'max_tokens':
            self.response.update(status='incomplete', incomplete_details={'reason': 'max_output_tokens'})
            self.event('response.incomplete', response=self.response)
        else:
            self.response['status'] = 'completed'
            self.event('response.completed', response=self.response)


async def respond(request, response, timeout, cwd):
    # wait_for also bounds SDK startup; never retry a failed turn.
    async def consume():
        response.event('response.created', response=response.response)
        response.event('response.in_progress', response=response.response)
        async with aclosing(inference(request, cwd)) as run:
            async for kind, value in run:
                if kind == 'delta':
                    response.text_delta(value)
                elif kind == 'text':
                    response.finish_text(value)
                elif kind == 'call':
                    response.call(value)
                else:
                    response.finish(value)
        return response.response
    return await asyncio.wait_for(consume(), timeout)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(self.server.inference_timeout + 5)

    def log_message(self, *_args):
        pass

    def json(self, status, payload):
        data = dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message, kind, param=None):
        self.json(status, {'error': {'message': message, 'type': kind, 'param': param, 'code': None}})

    def authorized(self):
        token = self.server.token
        if token and not compare_digest(self.headers.get('Authorization', '').encode(),
                                        f'Bearer {token}'.encode()):
            self.error(401, 'Invalid gateway bearer token', 'authentication_error')
            return False
        return True

    def do_GET(self):
        if self.path in ('/health', '/healthz'):
            self.json(200, {'status': 'ok'})
        elif self.path == '/v1/models' and self.authorized():
            self.json(200, {'object': 'list', 'data': [{'id': m, 'object': 'model', 'created': 0,
                                                       'owned_by': 'anthropic'} for m in self.server.models]})
        elif self.path != '/v1/models':
            self.error(404, 'Unknown endpoint', 'invalid_request_error')

    def do_POST(self):
        if self.path != '/v1/responses':
            self.error(404, 'Unknown endpoint', 'invalid_request_error')
            return
        if not self.authorized():
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= MAX_BODY:
                raise Invalid('body', f'expected Content-Length between 1 and {MAX_BODY}')
            if self.headers.get('Transfer-Encoding'):
                raise Invalid('body', 'transfer encodings are not supported')
            data = self.rfile.read(length)
            if len(data) != length:
                raise Invalid('body', 'incomplete request body')
            payload = json.loads(data, parse_constant=invalid_constant)
            dumps(payload)
            request = parse(payload)
        except Invalid as exc:
            self.error(400, str(exc), 'invalid_request_error', exc.field)
            return
        except (ValueError, RecursionError, TimeoutError):
            self.error(400, 'Expected a valid JSON request body', 'invalid_request_error', 'body')
            return

        started = False
        queued = []

        def send(event, payload):
            nonlocal started
            if not request.stream:
                return
            # Wait for real output before committing SSE so early upstream errors can use JSON.
            frame = f'event: {event}\ndata: {dumps(payload)}\n\n'.encode()
            if not started:
                queued.append(frame)
                if event in ('response.created', 'response.in_progress'):
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                started = True
                self.wfile.writelines(queued)
                queued.clear()
            else:
                self.wfile.write(frame)
            self.wfile.flush()

        response = Response(request, send)
        try:
            result = asyncio.run(respond(request, response, self.server.inference_timeout,
                                         self.server.inference_cwd.name))
            if not request.stream:
                self.json(200, result)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            if isinstance(exc, UpstreamError):
                status, message = exc.status, str(exc)
            elif isinstance(exc, ResultError):
                status = sdk_error_status(exc)
                message = 'Claude SDK reported an inference error'
            elif isinstance(exc, TimeoutError):
                status, message = 504, 'Claude SDK timed out'
            else:
                logging.warning('Claude SDK failure: %s', type(exc).__name__)
                status, message = 502, 'Claude SDK could not complete inference'
            kind = {400: 'invalid_request_error', 401: 'authentication_error',
                    429: 'rate_limit_error'}.get(status, 'upstream_error')
            try:
                if started:
                    response.response.update(status='failed', error={'code': kind, 'message': message})
                    response.event('response.failed', response=response.response)
                else:
                    self.error(status, message, kind)
            except OSError:
                pass


class Server(ThreadingHTTPServer):
    def __init__(self, address, token='', models=DEFAULT_MODELS, timeout=180):
        self.token = token
        self.models = models
        self.inference_timeout = timeout
        # The SDK includes cwd in the upstream prompt. Keep it stable without
        # sharing any transcript or exposing the gateway's source directory.
        self.inference_cwd = tempfile.TemporaryDirectory(prefix='claude-gateway-')
        super().__init__(address, Handler)

    def server_close(self):
        super().server_close()
        self.inference_cwd.cleanup()


def main():
    host = os.getenv('CLAUDE_GATEWAY_HOST', '127.0.0.1')
    port = int(os.getenv('CLAUDE_GATEWAY_PORT', '8933'))
    token = os.getenv('CLAUDE_GATEWAY_TOKEN', '')
    models = tuple(x.strip() for x in os.getenv('CLAUDE_GATEWAY_MODELS', ','.join(DEFAULT_MODELS)).split(',')
                   if x.strip())
    timeout = float(os.getenv('CLAUDE_GATEWAY_TIMEOUT', '180'))
    if host not in ('127.0.0.1', 'localhost') and not token:
        raise SystemExit('CLAUDE_GATEWAY_TOKEN is required when binding outside loopback')
    with Server((host, port), token, models, timeout) as server:
        print(f'Listening on {server.server_address[0]}:{server.server_address[1]}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
