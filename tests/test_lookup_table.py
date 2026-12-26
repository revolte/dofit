"""Qwen4's n-gram table (per_layer_token_embd) stays on disk: it must not be planned as GPU
memory or RAM. Before 0.1.30 it was counted in the output layer, and the plan was CPU only."""
import dataclasses
import json
import os
import tempfile
import unittest
from unittest import mock

from dofit import engines, hf, planner, recommend
from dofit.gguf_reader import GGUFModel, Tensor

from .helpers import GiB, load_profile
from .test_moe_cache import p16v

GB = 10 ** 9
NEW, OLD = "/new/llama-server", "/old/llama-server"


def qwen4(table=int(11.52 * GB)):
    """Qwen3.6-35B-A3B with Qwen4's lookup table."""
    return dataclasses.replace(load_profile("qwen3.6-35b-a3b-mtp"), lazy_bytes=table)


def header(table_bytes):
    meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 1,
            "qwen4exp.embedding_length": 64, "qwen4exp.attention.head_count": 4}
    return GGUFModel("m.gguf", meta, [
        Tensor("token_embd.weight", (64, 8), 8, 0, 1000),
        Tensor("blk.0.attn_q.weight", (64, 8), 8, 0, 300),
        Tensor("output.weight", (64, 8), 8, 0, 800),
        Tensor("per_layer_token_embd.weight", (128, 160_000_000), 20, 0, table_bytes)])


class Profile(unittest.TestCase):
    def test_big_table_is_kept_apart(self):
        p = planner.profile(header(int(11.52 * GB)))
        self.assertEqual((p.lazy_bytes, p.output_bytes), (int(11.52 * GB), 800))
        self.assertEqual(p.total_bytes, int(11.52 * GB) + 2100)   # still the size of the file
        self.assertEqual(p.quant, "Q8_0")                         # the model's, not the table's
        self.assertLess(p.n_params_b, 1)

    def test_small_table_is_ordinary_weights(self):
        p = planner.profile(header(GiB))
        self.assertEqual((p.lazy_bytes, p.output_bytes), (0, 800 + GiB))


class Planning(unittest.TestCase):
    def test_table_changes_neither_memory_nor_speed(self):
        hw = p16v()
        a, _ = planner.make_plan(load_profile("qwen3.6-35b-a3b-mtp"), hw)
        b, _ = planner.make_plan(qwen4(), hw)
        self.assertEqual((a.strategy, a.gpu_bytes, a.ram_bytes, a.est_tok_s),
                         (b.strategy, b.gpu_bytes, b.ram_bytes, b.est_tok_s))
        self.assertGreater(b.ngl, 0)

    def test_table_line(self):
        self.assertIn("11.5 of", planner.table_line(qwen4()))
        self.assertEqual(planner.table_line(qwen4(0)), "")


class Flags(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(engines._HELP, {NEW: "--load-mode M\n--lazy-mode [on|off]\n", OLD: "--fit\n"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_new_server(self):
        self.assertEqual(engines.lazy_args(NEW, qwen4()),
                         ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"])
        self.assertEqual(engines.lazy_missing(NEW, qwen4()), "")

    def test_old_server_gets_no_unknown_flags_but_a_warning(self):
        self.assertEqual(engines.lazy_args(OLD, qwen4()), [])
        self.assertIn("update llama.cpp", engines.lazy_missing(OLD, qwen4()))

    def test_other_models_are_unchanged(self):
        for server in (NEW, OLD):
            self.assertEqual(engines.lazy_args(server, qwen4(0)), [])
            self.assertEqual(engines.lazy_missing(server, qwen4(0)), "")

    def test_users_flags_win(self):
        self.assertEqual(engines.lazy_args(NEW, qwen4(), ["--lazy-mode", "off"]), [])
        self.assertEqual(engines.lazy_args(NEW, qwen4(), ["--no-mmap"]), [])
        self.assertNotIn("-ot", engines.lazy_args(NEW, qwen4(), ["-ot", "x=CPU"]))


class OtherQuants(unittest.TestCase):
    def variant(self, quant, gb):
        return hf.Variant("u/Q", quant, [("Q.gguf", int(gb * GB))], int(gb * GB), "q")

    def test_scaled_like_the_published_files(self):
        # unsloth/Qwen4-35B-A3B-GGUF: size of the file, and of the part that needs memory
        ref_v = self.variant("UD-Q4_K_M", 35.2)
        ref = qwen4()
        k = (35.2 * GB - ref.lazy_bytes) / (ref.total_bytes - ref.lazy_bytes)
        ref = dataclasses.replace(ref, layer_bytes=[int(b * k) for b in ref.layer_bytes],
                                  embd_bytes=int(ref.embd_bytes * k), output_bytes=int(ref.output_bytes * k))
        for quant, size, memory in (("UD-IQ1_S", 21.3, 9.8), ("UD-IQ4_XS", 32.0, 20.5),
                                    ("UD-Q5_K_M", 42.4, 27.0), ("UD-Q8_K_XL", 62.3, 40.5)):
            p = hf.scaled_profile(ref, ref_v, self.variant(quant, size))
            self.assertAlmostEqual((p.total_bytes - p.lazy_bytes) / GB, memory, delta=0.07 * memory, msg=quant)
            self.assertAlmostEqual(p.total_bytes / GB, size, delta=0.1, msg=quant)

    def test_bits_per_weight_leave_the_table_out(self):
        p = dataclasses.replace(qwen4(), n_params_b=35.0)
        self.assertAlmostEqual(recommend._bpw(self.variant("UD-IQ4_XS", 32.0), p), 4.7, places=1)

    def test_old_cached_profile_is_read_again(self):
        v = self.variant("UD-IQ4_XS", 32.0)
        for output, reads in ((12 * GB, 1), (GB // 5, 0)):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(hf, "CACHE", d), \
                    mock.patch.object(hf, "RangeFile") as rf, \
                    mock.patch.object(hf, "read_gguf_stream", return_value=header(int(11.52 * GB))) as read:
                rf.return_value.fetched = 1
                old = dataclasses.asdict(dataclasses.replace(qwen4(0), output_bytes=output))
                del old["lazy_bytes"]
                old.update(vocab_id="x", _size=v.size)
                with open(os.path.join(d, os.path.basename(hf._cache_path(v))), "w") as f:
                    json.dump(old, f)
                hf.fetch_profile(v)
                self.assertEqual(read.call_count, reads)


if __name__ == "__main__":
    unittest.main()
