"""Chat with local and cloud models (dofit.cloud): requests and streamed answers, no network."""
import io
import json
import os
import tempfile
import unittest
import urllib.error
from unittest import mock

from dofit import cloud

MSGS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "2+2?"}]


class FakeResponse(io.BytesIO):
    def __init__(self, lines):
        super().__init__("".join(l + "\n" for l in lines).encode())


def sse(*events):
    return [f"data: {json.dumps(e)}" for e in events]


class Requests(unittest.TestCase):
    def test_openai(self):
        url, body = cloud.build_request("openai", "http://127.0.0.1:8080/v1/", "local", MSGS, "be brief")
        self.assertEqual(url, "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(body["messages"][0], {"role": "system", "content": "be brief"})
        self.assertEqual(body["messages"][1:], MSGS)
        self.assertTrue(body["stream"])

    def test_anthropic(self):
        url, body = cloud.build_request("anthropic", "https://api.anthropic.com/v1",
                                        "claude-opus-5-5", MSGS, "be brief")
        self.assertEqual(url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(body["system"], "be brief")       # not a message for Claude
        self.assertEqual(body["messages"], MSGS)
        self.assertIn("max_tokens", body)
        h = cloud.headers_for("anthropic", "k")
        self.assertEqual(h["x-api-key"], "k")
        self.assertIn("anthropic-version", h)

    def test_gemini(self):
        url, body = cloud.build_request("gemini", "https://g/v1beta", "gemini-2.5-flash", MSGS)
        self.assertEqual(url, "https://g/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse")
        self.assertEqual([c["role"] for c in body["contents"]], ["user", "model", "user"])
        self.assertNotIn("systemInstruction", body)

    def test_no_key_no_auth_header(self):         # local llama-server needs no key
        self.assertEqual(cloud.headers_for("openai", ""), {})


class Streaming(unittest.TestCase):
    def run_stream(self, kind, lines):
        with mock.patch.object(cloud.urllib.request, "urlopen", return_value=FakeResponse(lines)):
            return list(cloud.stream_chat(kind, "http://x", "k", "m", MSGS))

    def test_openai_with_reasoning(self):
        lines = sse({"choices": [{"delta": {"reasoning_content": "hmm"}}]},
                    {"choices": [{"delta": {"content": "4"}}]}) + ["", "data: [DONE]"] + \
            sse({"choices": [{"delta": {"content": "never"}}]})
        self.assertEqual(self.run_stream("openai", lines), [("think", "hmm"), ("text", "4")])

    def test_anthropic(self):
        lines = ["event: message_start"] + sse(
            {"type": "message_start"},
            {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "t"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "4"}},
            {"type": "message_stop"})
        self.assertEqual(self.run_stream("anthropic", lines), [("think", "t"), ("text", "4")])

    def test_anthropic_error_event(self):
        lines = sse({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
        with self.assertRaisesRegex(cloud.CloudError, "busy"):
            self.run_stream("anthropic", lines)

    def test_gemini(self):
        lines = sse({"candidates": [{"content": {"parts": [{"text": "x", "thought": True},
                                                           {"text": "4"}]}}]})
        self.assertEqual(self.run_stream("gemini", lines), [("think", "x"), ("text", "4")])

    def test_stop(self):
        lines = sse(*[{"choices": [{"delta": {"content": str(i)}}]} for i in range(5)])
        with mock.patch.object(cloud.urllib.request, "urlopen", return_value=FakeResponse(lines)):
            got = []
            for _, t in cloud.stream_chat("openai", "http://x", "", "m", MSGS,
                                          stop=lambda: len(got) >= 2):
                got.append(t)
        self.assertEqual(got, ["0", "1"])

    def test_http_error_message(self):
        err = urllib.error.HTTPError("http://x", 401, "Unauthorized", {},
                                     io.BytesIO(b'{"error": {"message": "invalid x-api-key"}}'))
        with mock.patch.object(cloud.urllib.request, "urlopen", side_effect=err):
            with self.assertRaisesRegex(cloud.CloudError, "401.*API key.*invalid x-api-key"):
                list(cloud.stream_chat("anthropic", "http://x", "bad", "m", MSGS))

    def test_list_models(self):
        with mock.patch.object(cloud.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(
                {"models": [{"name": "models/b", "supportedGenerationMethods": ["generateContent"]},
                            {"name": "models/embed", "supportedGenerationMethods": ["embedContent"]},
                            {"name": "models/a", "supportedGenerationMethods": ["generateContent"]}]
                 }).encode())):
            self.assertEqual(cloud.list_models("gemini", "http://g", "k"), ["a", "b"])
        with mock.patch.object(cloud.urllib.request, "urlopen", return_value=io.BytesIO(
                b'{"data": [{"id": "z"}, {"id": "y"}]}')):
            self.assertEqual(cloud.list_models("openai", "http://o", "k"), ["y", "z"])


class Settings(unittest.TestCase):
    def test_round_trip_private(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "gui.json")
            self.assertEqual(cloud.load_config(path), {})
            cloud.save_config({"keys": {"Claude (Anthropic)": "sk"}}, path)
            self.assertEqual(cloud.load_config(path)["keys"]["Claude (Anthropic)"], "sk")
            if os.name != "nt":
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_path_is_looked_up_at_call_time(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gui.json")
            with mock.patch.object(cloud, "CONFIG_PATH", path):
                cloud.save_config({"x": 1})
                self.assertEqual(cloud.load_config(), {"x": 1})
            self.assertTrue(os.path.isfile(path))

    def test_env_key(self):
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "g"}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            self.assertEqual(cloud.env_key("Gemini (Google)"), "g")
        self.assertEqual(cloud.env_key("Other (OpenAI-compatible)"), "")


if __name__ == "__main__":
    unittest.main()
