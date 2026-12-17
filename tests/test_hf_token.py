"""Gated and private Hugging Face models: the user's token is sent, and only to Hugging Face."""
import io
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

from dofit import hf


def http_error(code):
    return urllib.error.HTTPError("https://huggingface.co/x", code, "no", {}, io.BytesIO())


class Token(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = {k: v for k, v in os.environ.items()
               if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH")}
        env["HF_HOME"] = self.tmp.name
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def save_login(self, token):
        with open(os.path.join(self.tmp.name, "token"), "w") as f:
            f.write(token + "\n")

    def test_no_token(self):
        self.assertEqual(hf.hf_token(), "")
        self.assertNotIn("Authorization", hf._headers())

    def test_token_from_hf_auth_login(self):
        self.save_login("hf_saved")
        self.assertEqual(hf._headers()["Authorization"], "Bearer hf_saved")

    def test_environment_wins_over_saved_login(self):
        self.save_login("hf_saved")
        os.environ["HF_TOKEN"] = "hf_env"
        self.assertEqual(hf.hf_token(), "hf_env")

    def test_header_reads_send_the_token(self):
        self.save_login("hf_saved")
        seen = []

        def opener(req, timeout=None):
            seen.append(req.get_header("Authorization"))
            raise http_error(403)
        with mock.patch.object(hf._OPENER, "open", side_effect=opener):
            with self.assertRaisesRegex(hf.AccessError, "no access to google/gemma.*license"):
                hf.RangeFile("https://huggingface.co/f", 10, "google/gemma").read(4)
        self.assertEqual(seen, ["Bearer hf_saved"])

    def test_gated_model_without_token_says_how_to_log_in(self):
        with mock.patch("urllib.request.urlopen", side_effect=http_error(401)):
            with self.assertRaisesRegex(hf.AccessError, "gated.*hf auth login.*HF_TOKEN"):
                hf.RangeFile("https://huggingface.co/f", 10, "google/gemma").read(4)

    def test_download_refused_is_a_plain_message(self):
        variant = hf.Variant("google/gemma", "Q4_0", [("m.gguf", 10)], 10)
        with mock.patch.object(hf, "MODELS", os.path.join(self.tmp.name, "models")), \
                mock.patch("urllib.request.urlopen", side_effect=http_error(401)):
            with self.assertRaisesRegex(hf.AccessError, "accept its license"):
                hf.download(variant, out=io.StringIO())

    def test_other_errors_pass_through(self):
        with mock.patch("urllib.request.urlopen", side_effect=http_error(404)):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                hf.RangeFile("https://huggingface.co/f", 10, "a/b").read(4)
        self.assertNotIsInstance(cm.exception, hf.AccessError)


class Redirects(unittest.TestCase):
    def follow(self, url, to):
        req = urllib.request.Request(url, headers={"Authorization": "Bearer hf_x", "Range": "bytes=0-9"})
        return hf._KeepTokenHome().redirect_request(req, None, 302, "Found", {}, to)

    def test_token_stays_with_hugging_face(self):
        new = self.follow("https://huggingface.co/a/b/resolve/main/m.gguf",
                          "https://cas-bridge.xethub.hf.co/signed?x=1")
        self.assertFalse(new.has_header("Authorization"))
        self.assertEqual(new.get_header("Range"), "bytes=0-9")

    def test_same_host_keeps_the_token(self):
        new = self.follow("https://huggingface.co/a/b/resolve/main/m.gguf",
                          "https://huggingface.co/api/resolve-cache/m.gguf")
        self.assertEqual(new.get_header("Authorization"), "Bearer hf_x")


if __name__ == "__main__":
    unittest.main()
