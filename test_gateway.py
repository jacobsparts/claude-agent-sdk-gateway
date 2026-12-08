import contextlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from threading import Thread
import unittest
from unittest.mock import patch

from gateway import Server


@contextlib.contextmanager
def serve(server):
    with server:
        t = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        t.start()
        try:
            yield server
        finally:
            server.shutdown()
            t.join()


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.do_POST()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        body = json.loads(raw) if raw else {}
        self.server.requests.append((self.command, self.path, body))
        if not self.path.startswith('/v1/messages?'):
            self.send_error(404)
            return
        if self.server.fail:
            payload = b'{"type":"error","error":{"type":"overloaded_error","message":"try later"}}'
            self.send_response(529)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(payload)
            return
        blocks = self.server.blocks
        reason = 'tool_use' if any(b['type'] == 'tool_use' for b in blocks) else 'end_turn'
        msg = {'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': body['model'],
               'content': [], 'stop_reason': None, 'stop_sequence': None,
               'usage': {'input_tokens': 100, 'output_tokens': 1}}
        events = [{'type': 'message_start', 'message': msg}]
        for i, block in enumerate(blocks):
            if block['type'] == 'text':
                start = dict(block, text='')
                delta = {'type': 'text_delta', 'text': block['text']}
            else:
                start = dict(block, input={})
                delta = {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}
            events.extend([{'type': 'content_block_start', 'index': i, 'content_block': start},
                           {'type': 'content_block_delta', 'index': i, 'delta': delta},
                           {'type': 'content_block_stop', 'index': i}])
        events.extend([{'type': 'message_delta', 'delta': {'stop_reason': reason, 'stop_sequence': None},
                        'usage': {'output_tokens': 10}}, {'type': 'message_stop'}])
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for e in events:
            self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())


class GatewayTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.upstream = stack.enter_context(serve(ThreadingHTTPServer(('127.0.0.1', 0), Upstream)))
        self.upstream.requests = []
        self.upstream.fail = False
        self.upstream.blocks = [{'type': 'text', 'text': 'hello'}]
        env = {'ANTHROPIC_BASE_URL': f'http://127.0.0.1:{self.upstream.server_port}',
               'ANTHROPIC_API_KEY': 'test-only-key', 'CLAUDE_CODE_OAUTH_TOKEN': ''}
        stack.enter_context(patch.dict(os.environ, env))
        os.environ.pop('CLAUDECODE', None)
        self.gateway = stack.enter_context(serve(Server(('127.0.0.1', 0), timeout=25)))

    def request(self, body=None, path='/v1/responses'):
        conn = HTTPConnection('127.0.0.1', self.gateway.server_port, timeout=30)
        try:
            conn.request('GET' if body is None else 'POST', path,
                         None if body is None else json.dumps({'model': 'claude-opus-5-5', **body}))
            response = conn.getresponse()
            raw = response.read().decode()
            if response.getheader('Content-Type') == 'text/event-stream':
                return response.status, [json.loads(line[6:]) for line in raw.splitlines()
                                         if line.startswith('data: ')]
            return response.status, json.loads(raw)
        finally:
            conn.close()

    def assert_requests(self, n):
        self.assertEqual([(method, path.split('?')[0]) for method, path, _ in self.upstream.requests],
                         [('POST', '/v1/messages')] * n)

    def test_buffered_and_streaming(self):
        status, response = self.request({'input': 'Hello'})
        self.assertEqual(status, 200, response)
        self.assertEqual(response['output'][0]['content'][0]['text'], 'hello')
        self.assert_requests(1)
        status, events = self.request({'input': 'Hello', 'stream': True})
        self.assertEqual(status, 200, events)
        self.assertEqual(events[-1]['type'], 'response.completed')
        self.assertEqual(events[-1]['response']['output'][0]['content'][0]['text'], 'hello')
        self.assert_requests(2)

    def test_batch_and_edited_transcript(self):
        tools = [{'type': 'function', 'name': 'lookup', 'description': 'Lookup', 'strict': False,
                  'parameters': {'type': 'object', 'properties': {'x': {'type': 'string'}}}}]
        self.upstream.blocks = [{'type': 'tool_use', 'id': f'toolu_{i}', 'name': 'mcp__client__lookup',
                                 'input': {'x': str(i)}} for i in (1, 2)]
        status, events = self.request({'input': 'Original', 'tools': tools, 'stream': True})
        self.assertEqual(status, 200, events)
        self.assertEqual(events[-1]['type'], 'response.completed', events)
        calls = events[-1]['response']['output']
        self.assertEqual([c['call_id'] for c in calls], ['toolu_1', 'toolu_2'])
        self.assert_requests(1)
        self.upstream.blocks = [{'type': 'text', 'text': 'done'}]
        for suffix in ('first version', 'edited version'):
            transcript = [{'role': 'system', 'content': 'Be concise'},
                          {'role': 'user', 'content': f'User: {suffix}'}, *calls,
                          *[{'type': 'function_call_output', 'call_id': c['call_id'],
                             'output': f'Result {c["call_id"]}: {suffix}'} for c in calls]]
            status, result = self.request({'input': transcript, 'tools': tools})
            self.assertEqual(status, 200, result)
            messages = self.upstream.requests[-1][2]['messages']
            self.assertIn(f'User: {suffix}', json.dumps(messages))
            self.assertIn(f'Result toolu_1: {suffix}', json.dumps(messages))
            self.assertIn(f'Result toolu_2: {suffix}', json.dumps(messages))
        self.assert_requests(3)

    def test_text_transcript_is_one_request(self):
        input_items = [{'role': 'user', 'content': 'First user turn'},
                       {'role': 'assistant', 'content': 'Earlier assistant answer'},
                       {'role': 'user', 'content': 'Latest user turn'}]
        status, result = self.request({'input': input_items})
        self.assertEqual(status, 200, result)
        self.assert_requests(1)
        messages = json.dumps(self.upstream.requests[0][2]['messages'])
        for item in input_items:
            self.assertIn(item['content'], messages)

    def test_cache_breakpoint_lags_appended_transcript(self):
        items = [{'role': 'user', 'content': 'Initial input'}]
        self.assertEqual(self.request({'input': items})[0], 200)
        items += [{'role': 'assistant', 'content': 'hello'},
                  {'role': 'user', 'content': 'Follow-up'}]
        self.assertEqual(self.request({'input': items})[0], 200)
        items += [{'role': 'assistant', 'content': 'hello'},
                  {'role': 'user', 'content': 'Newest input'}]
        self.assertEqual(self.request({'input': items})[0], 200)
        self.assert_requests(3)
        first, second, third = (body for _, _, body in self.upstream.requests)
        self.assertEqual(first['system'], second['system'])
        marked = [block['text'] for message in third['messages'] if message['role'] == 'user'
                  for block in message['content'] if 'cache_control' in block]
        self.assertEqual(marked, ['Follow-up'])
        prefix = first['messages'][0]['content'][0]
        self.assertEqual(prefix['cache_control'], {'type': 'ephemeral'})
        self.assertEqual(prefix, second['messages'][0]['content'][0])
        # The SDK puts its dynamic environment context in the final message.
        environment = first['messages'][-1]['content']
        self.assertIn('Primary working directory', json.dumps(environment))
        self.assertEqual(environment, second['messages'][-1]['content'])

    def test_cache_breakpoint_can_mark_previous_tool_result(self):
        items = [{'role': 'user', 'content': 'Check inventory'}]
        tools = [{'type': 'function', 'name': 'lookup'}]
        for i in range(2):
            call = f'toolu_{i}'
            items += [{'type': 'function_call', 'name': 'lookup', 'arguments': '{}', 'call_id': call},
                      {'type': 'function_call_output', 'call_id': call, 'output': f'Inventory {i}'}]
            status, result = self.request({'input': items, 'tools': tools})
            self.assertEqual(status, 200, result)
        self.assert_requests(2)
        messages = self.upstream.requests[-1][2]['messages']
        marked = [block['tool_use_id'] for message in messages if message['role'] == 'user'
                  for block in message['content'] if block['type'] == 'tool_result'
                  and 'cache_control' in block]
        self.assertEqual(marked, ['toolu_0'])

    def test_no_retry(self):
        self.upstream.fail = True
        status, result = self.request({'input': 'Hello', 'stream': True})
        self.assertNotEqual(status, 200, result)
        self.assert_requests(1)

    def test_local_endpoints_and_validation(self):
        for path in ('/health', '/healthz', '/v1/models'):
            self.assertEqual(self.request(path=path)[0], 200)
        status, result = self.request({'input': 'hi', 'previous_response_id': 'resp_missing'})
        self.assertEqual(status, 400)
        self.assertEqual(result['error']['param'], 'previous_response_id')
        self.assert_requests(0)


if __name__ == '__main__':
    unittest.main()
