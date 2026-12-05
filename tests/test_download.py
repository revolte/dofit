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


if __name__ == "__main__":
    unittest.main()
