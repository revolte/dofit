"""Write a tiny llama model with random weights (for testing the engine without a download).

usage: python make_tiny_model.py <llama.cpp dir> <out.gguf> [vocab file in models/] [pre-tokenizer]
Uses the tokenizer of llama.cpp's models/ggml-vocab-llama-spm.gguf (or the one given) and a ChatML
template. With a pre-tokenizer name, the tokenizer says it is that one: for checking that the
engine knows the tokenizer of a new model family, such as "qwen4".
The replies are random text; the point is to exercise loading, chat formatting and streaming.
"""
import sys

import numpy as np

llama_dir, out = sys.argv[1], sys.argv[2]
vocab = sys.argv[3] if len(sys.argv) > 3 else "ggml-vocab-llama-spm.gguf"
pre = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, f"{llama_dir}/gguf-py")
import gguf  # noqa: E402

src = gguf.GGUFReader(f"{llama_dir}/models/{vocab}")
w = gguf.GGUFWriter(out, "llama")
n_embd, n_head, n_layer, n_ff, n_ctx = 64, 4, 2, 128, 2048
w.add_name("tiny-test")
w.add_context_length(n_ctx)
w.add_embedding_length(n_embd)
w.add_block_count(n_layer)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head)
w.add_rope_dimension_count(n_embd // n_head)
w.add_layer_norm_rms_eps(1e-5)
w.add_file_type(gguf.LlamaFileType.ALL_F32)

n_vocab = 0
for name, field in src.fields.items():
    if not name.startswith("tokenizer.") or name == "tokenizer.chat_template":
        continue
    t = field.types[0]
    if t == gguf.GGUFValueType.ARRAY:
        sub = field.types[1]
        vals = [field.contents(i) for i in range(len(field.data))]
        if name == "tokenizer.ggml.tokens":
            n_vocab = len(vals)
        w.add_key_value(name, vals, t, sub_type=sub)
    elif name == "tokenizer.ggml.pre" and pre:
        w.add_key_value(name, pre, t)
    else:
        w.add_key_value(name, field.contents(), t)
w.add_chat_template(
    "{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}")

rng = np.random.default_rng(0)


def t(name, *shape):
    w.add_tensor(name, (rng.standard_normal(shape) * 0.05).astype(np.float32))


t("token_embd.weight", n_vocab, n_embd)
w.add_tensor("output_norm.weight", np.ones(n_embd, dtype=np.float32))
if n_vocab < 100000:  # a big tokenizer shares the input weights (smaller file)
    t("output.weight", n_vocab, n_embd)
for i in range(n_layer):
    w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(n_embd, dtype=np.float32))
    for p in ("q", "k", "v", "output"):
        t(f"blk.{i}.attn_{p}.weight", n_embd, n_embd)
    w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(n_embd, dtype=np.float32))
    t(f"blk.{i}.ffn_gate.weight", n_ff, n_embd)
    t(f"blk.{i}.ffn_up.weight", n_ff, n_embd)
    t(f"blk.{i}.ffn_down.weight", n_embd, n_ff)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {out} ({n_vocab} tokens)")
