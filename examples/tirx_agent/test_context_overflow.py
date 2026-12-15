"""CPU-only checks: python3 -m unittest examples.tirx_agent.test_context_overflow -v.

The v12p pc-lc256b run (2026-12-15, grouped_fp8_gemm episode 3) died on one episode: a turn continued
at 260255 tokens asked for the 1889 tokens its 262144 window had left, SGLang silently clamped that to
1887, and the next request of 262142 input tokens was over SGLang's 262138-token input limit. slime
retried the 400 sixty times and the exception ended the run. These tests replay that against a server
double with SGLang 0.5.20's length rules."""

import unittest
from types import SimpleNamespace
from unittest import mock

import httpx

from .core import ContextOverflow, run_episode
from .generate import InferenceRejected, SGLANG_RESERVED_TOKENS, request_window, send_generate
from .test_core import Environment, Sample, Tokenizer

URL = 'http://router/generate'


def rejection(status, message):
    request = httpx.Request('POST', URL)
    response = httpx.Response(status, json={'error': {'message': message}}, request=request)
    return httpx.HTTPStatusError(f'Client error {status}', request=request, response=response)


class Server:
    """SGLang 0.5.20's /generate length rules for a context of context_len tokens: an input of
    context_len - 6 tokens or more is a 400 (validate_input_length); input + max_new_tokens over
    context_len is a 400 (TokenizerManager._validate_one_request); otherwise max_new_tokens is clamped
    to context_len - 2 - input without notice (the scheduler). The model never calls a tool: every
    chunk is a run of 'a' that stops at its length."""

    def __init__(self, context_len):
        self.context_len = context_len
        self.requests = []
        self.rejected = []
        self.clamped = 0

    async def post(self, url, request, headers=None, retry_rejections=True):
        self.retry_rejections = retry_rejections
        ids, wanted = request['input_ids'], request['sampling_params']['max_new_tokens']
        self.requests.append((len(ids), wanted))
        limit = self.context_len - 1 - 5
        if len(ids) >= limit:
            self.rejected.append(len(ids))
            raise rejection(400, f'Input length ({len(ids)} tokens) exceeds the maximum allowed length '
                                 f'({limit} tokens). Use a shorter input or enable --allow-auto-truncate.')
        if len(ids) + wanted > self.context_len:
            self.rejected.append(len(ids))
            raise rejection(400, "Requested token count exceeds the model's maximum context length")
        new = min(wanted, self.context_len - 2 - len(ids))
        self.clamped += new < wanted
        return {'meta_info': {'output_token_logprobs': [[-0.1, 97, None]] * new,
                              'finish_reason': {'type': 'length'}}}


class ContextOverflowTests(unittest.IsolatedAsyncioTestCase):
    CONTEXT = 8192

    async def episode(self, server, max_context, window):
        async def infer(ids, remaining):
            request = {'input_ids': ids, 'sampling_params': {'max_new_tokens': remaining}}
            return await send_generate(server.post, URL, request, window)

        async def evaluate(source, metadata):
            raise AssertionError('No candidate is written, so nothing is evaluated')

        return await run_episode(None, Sample(), Tokenizer(), infer, Environment(), evaluate,
                                 max_turns=4, max_context=max_context, max_generated_tokens=10 ** 6)

    async def test_the_full_context_window_sends_an_input_over_the_server_limit(self):
        # Before the fix: the loop counted against the full context (max_context = context_tokens).
        # The clamped chunk left 2 tokens "free", and the next request was over SGLang's limit. The
        # rejection now ends this episode at the context limit instead of killing the run.
        server = Server(self.CONTEXT)
        result = await self.episode(server, self.CONTEXT, self.CONTEXT)
        self.assertEqual(server.clamped, 1)
        self.assertEqual(server.rejected, [self.CONTEXT - 2])
        self.assertEqual(server.requests[-1], (self.CONTEXT - 2, 2))
        self.assertFalse(server.retry_rejections)
        self.assertEqual((result.metadata['tirx_termination'], result.status), ('context_limit', 'truncated'))
        self.assertEqual(result.reward, -1.0)  # graded as every context_limit ending without a candidate
        self.assertIn('exceeds the maximum allowed length', result.metadata['tirx_context_overflow']['error'])
        self.assertEqual(result.metadata['tirx_context_overflow']['window'], self.CONTEXT - 2)

    async def test_the_request_window_keeps_every_request_inside_the_server_limit(self):
        server = Server(self.CONTEXT)
        window = request_window(SimpleNamespace(sglang_context_length=self.CONTEXT), self.CONTEXT)
        self.assertEqual(window, self.CONTEXT - SGLANG_RESERVED_TOKENS)
        result = await self.episode(server, window, window)
        self.assertEqual((server.rejected, server.clamped), ([], 0))
        self.assertTrue(all(n + new <= window and n < self.CONTEXT - 6 for n, new in server.requests))
        self.assertEqual((result.metadata['tirx_termination'], result.status), ('context_limit', 'truncated'))
        self.assertNotIn('tirx_context_overflow', result.metadata)
        self.assertEqual(len(result.tokens), window)

    def test_request_window_follows_the_server_context(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as checkpoint:
            # Qwen3.8's checkpoint states its context in text_config, as SGLang reads it.
            config = {'text_config': {'max_position_embeddings': 262144}}
            (Path(checkpoint) / 'config.json').write_text(json.dumps(config))
            args = SimpleNamespace(sglang_context_length=None, hf_checkpoint=checkpoint)
            self.assertEqual(request_window(args, 262144), 262138)
            self.assertEqual(request_window(args, 131072), 131072)  # the server limit does not bind
        self.assertEqual(request_window(SimpleNamespace(sglang_context_length=131072), 262144), 131066)
        unknown = SimpleNamespace(sglang_context_length=None, hf_checkpoint='/missing')
        self.assertEqual(request_window(unknown, 32768), 32762)
        self.assertEqual(request_window(SimpleNamespace(), 131072), 131066)

    async def test_a_request_over_the_window_is_refused_unsent(self):
        server = Server(self.CONTEXT)
        for ids, new in (([1] * 100, 101), ([1] * 50, 0)):
            with self.assertRaises(ContextOverflow):
                await send_generate(server.post, URL, {'input_ids': ids, 'sampling_params': {'max_new_tokens': new}},
                                    200)
        self.assertEqual(server.requests, [])

    async def test_other_rejections_are_inference_rejected_and_server_errors_propagate(self):
        def post(error):
            async def send(url, request, headers=None, retry_rejections=True):
                raise error
            return send
        request = {'input_ids': [1], 'sampling_params': {'max_new_tokens': 1}}
        with self.assertRaisesRegex(InferenceRejected, r'\(422\).*bad sampling'):
            await send_generate(post(rejection(422, 'bad sampling params')), URL, request, 10)
        with self.assertRaisesRegex(ContextOverflow, 'too long'):
            await send_generate(post(rejection(400, "The input (9 tokens) is longer than the model's "
                                                          "context length (8 tokens).")), URL, request, 10)
        for status in (429, 503):
            with self.assertRaises(httpx.HTTPStatusError):
                await send_generate(post(rejection(status, 'busy')), URL, request, 10)

    async def test_slime_post_sends_a_rejected_request_once(self):
        from slime.utils.http_utils import _post

        calls = []

        def handler(request):
            calls.append(request.url.path)
            status = 400 if request.url.path == '/generate' else 503
            return httpx.Response(status, json={'error': {'message': 'Input length (9 tokens) exceeds the '
                                                                     'maximum allowed length (8 tokens).'}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with mock.patch('slime.utils.http_utils.asyncio.sleep', new=mock.AsyncMock()):
            with self.assertRaises(httpx.HTTPStatusError) as caught:
                await _post(client, 'http://router/generate', {}, 60, retry_rejections=False)
            self.assertEqual((caught.exception.response.status_code, len(calls)), (400, 1))
            # A server error is still retried; so is a rejection by default (other slime callers).
            calls.clear()
            with self.assertRaises(httpx.HTTPStatusError):
                await _post(client, 'http://router/other', {}, 3, retry_rejections=False)
            self.assertEqual(len(calls), 3)
            calls.clear()
            with self.assertRaises(httpx.HTTPStatusError):
                await _post(client, 'http://router/generate', {}, 3)
            self.assertEqual(len(calls), 3)
        await client.aclose()


if __name__ == '__main__':
    unittest.main()
