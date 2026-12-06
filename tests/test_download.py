import io
import os
import tempfile
import unittest
from unittest import mock

from dofit import hf

DATA = bytes(range(256)) * 40          # 10 KiB "model"


class FakeResponse(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def fake_urlopen(req, timeout=None):
    rng = req.get_header("Range")
    if rng:
        start = int(rng.split("=")[1].rstrip("-"))
        return FakeResponse(DATA[start:], 206)
    return FakeResponse(DATA, 200)


class Download(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.patches = [mock.patch.object(hf, "MODELS", os.path.join(root, "models")),
                        mock.patch.dict(os.environ, {"HF_HOME": os.path.join(root, "hf"),
                                                     "LLAMA_CACHE": os.path.join(root, "lc")}),
                        mock.patch("urllib.request.urlopen", side_effect=fake_urlopen)]
        for p in self.patches:
            p.start()
        self.v = hf.Variant("org/M-GGUF", "Q4_K_M", [("M-Q4_K_M.gguf", len(DATA))], len(DATA))
        self.dest = os.path.join(hf.MODELS, "org", "M-GGUF", "M-Q4_K_M.gguf")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_downloads_with_progress(self):
        out = io.StringIO()
        path = hf.download(self.v, out=out, chunk=1024)
        self.assertEqual(path, self.dest)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), DATA)
        self.assertIn("downloading", out.getvalue())
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_resumes_a_partial_download(self):
        os.makedirs(os.path.dirname(self.dest))
        with open(self.dest + ".part", "wb") as f:
            f.write(DATA[:4000])
        hf.download(self.v, out=io.StringIO(), chunk=1024)
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), DATA)

    def test_reuses_a_copy_in_the_hugging_face_cache(self):
        snap = os.path.join(os.environ["HF_HOME"], "hub", "models--org--M-GGUF", "snapshots", "abc")
        os.makedirs(snap)
        have = os.path.join(snap, "M-Q4_K_M.gguf")
        with open(have, "wb") as f:
            f.write(DATA)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("no download")):
            self.assertEqual(hf.download(self.v, out=io.StringIO()), have)


    def test_dropped_connection_resumes_by_itself(self):
        calls = []

        class Drops(FakeResponse):
            def read(self, n=-1):
                if self.tell() >= 3000:
                    raise ConnectionResetError("reset by peer")
                return super().read(n)

        def flaky(req, timeout=None):
            calls.append(req.get_header("Range"))
            if len(calls) == 1:
                return Drops(DATA, 200)
            return fake_urlopen(req)

        out = io.StringIO()
        with mock.patch("urllib.request.urlopen", side_effect=flaky), \
                mock.patch("time.sleep") as sleep:
            path = hf.download(self.v, out=out, chunk=1024)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), DATA)
        self.assertEqual(calls, [None, "bytes=3072-"])
        self.assertIn("connection lost", out.getvalue())
        sleep.assert_called_once()

    def test_gives_up_after_retries_without_progress(self):
        def down(req, timeout=None):
            raise OSError("network unreachable")
        with mock.patch("urllib.request.urlopen", side_effect=down), \
                mock.patch("time.sleep") as sleep:
            with self.assertRaisesRegex(OSError, "run the same command again"):
                hf.download(self.v, out=io.StringIO())
        self.assertEqual(sleep.call_count, hf.RETRIES)

    def test_not_found_is_not_retried(self):
        import urllib.error
        def missing(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=missing), \
                mock.patch("time.sleep") as sleep:
            with self.assertRaises(urllib.error.HTTPError):
                hf.download(self.v, out=io.StringIO())
        sleep.assert_not_called()


    def test_reconnects_when_a_connection_slows_to_a_crawl(self):
        clock = [1000.0]
        calls = []

        class Slows(FakeResponse):
            def read(self, n=-1):
                clock[0] += 0.01 if self.tell() < 5000 else 30   # then 34 B/s
                return super().read(n)

        def route(req, timeout=None):
            calls.append(req.get_header("Range"))
            return Slows(DATA, 200) if len(calls) == 1 else fake_urlopen(req)

        out = io.StringIO()
        with mock.patch("urllib.request.urlopen", side_effect=route), \
                mock.patch("time.time", side_effect=lambda: clock[0]), \
                mock.patch("time.sleep"), mock.patch.object(hf, "STALL_WINDOW", 0.045):
            path = hf.download(self.v, out=out, chunk=1024)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), DATA)
        self.assertEqual(len(calls), 2)
        self.assertIn("slowed to", out.getvalue())


if __name__ == "__main__":
    unittest.main()
