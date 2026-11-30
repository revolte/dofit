import os
import tempfile
import unittest

from modelfit import planner
from modelfit.gguf_reader import read_gguf

from .helpers import write_gguf

U32, F32, STR, ARR, U64 = 4, 6, 8, 9, 10


class ReadsHeaders(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "tiny.gguf")

    def tearDown(self):
        self.dir.cleanup()

    def tiny_llama(self, n_layers=2):
        meta = {"general.architecture": (STR, "llama"),
                "general.name": (STR, "tiny"),
                "llama.block_count": (U32, n_layers),
                "llama.embedding_length": (U32, 64),
                "llama.feed_forward_length": (U32, 128),
                "llama.attention.head_count": (U32, 4),
                "llama.attention.head_count_kv": (U32, 2),
                "llama.context_length": (U32, 4096),
                "tokenizer.ggml.scores": (ARR, (U32, list(range(5000)))),  # skipped
                "tokenizer.ggml.small": (ARR, (U32, [1, 2, 3]))}
        tensors, off = [], 0
        for name, size in [("token_embd.weight", 1000)] + [
                (f"blk.{i}.{t}.weight", s) for i in range(n_layers)
                for t, s in (("attn_q", 300), ("attn_k", 150), ("ffn_up", 500))] + [
                ("output.weight", 800)]:
            tensors.append((name, (64, 8), 8, off))
            off += size
        write_gguf(self.path, meta, tensors, off)
        return off

    def test_metadata_and_tensor_sizes(self):
        total = self.tiny_llama()
        m = read_gguf(self.path)
        self.assertEqual(m.arch, "llama")
        self.assertEqual(m.get("block_count"), 2)
        self.assertEqual(m.metadata["tokenizer.ggml.small"], [1, 2, 3])
        self.assertNotIn("tokenizer.ggml.scores", m.metadata)
        self.assertEqual(m.array_lengths["tokenizer.ggml.scores"], 5000)
        sizes = {t.name: t.nbytes for t in m.tensors}
        self.assertEqual(sizes["blk.1.ffn_up.weight"], 500)
        self.assertEqual(sizes["output.weight"], 800)  # last tensor: up to end of file
        self.assertEqual(sum(sizes.values()), total)
        self.assertEqual(m.tensors[0].type_name, "Q8_0")

    def test_profile(self):
        self.tiny_llama(n_layers=3)
        p = planner.profile(read_gguf(self.path))
        self.assertEqual(p.n_layers, 3)
        self.assertEqual(p.n_slots, 4)
        self.assertEqual(p.layer_bytes, [950, 950, 950])
        self.assertEqual(p.embd_bytes, 1000)
        self.assertFalse(p.tied_embeddings)
        self.assertFalse(p.is_moe)
        # K and V: 2 heads x 16 dims x 2 bytes (f16) each
        self.assertEqual(p.kv_bytes_per_token, [128] * 3)

    def test_not_gguf(self):
        with open(self.path, "wb") as f:
            f.write(b"PK\3\4 not a model")
        with self.assertRaises(ValueError):
            read_gguf(self.path)


if __name__ == "__main__":
    unittest.main()
