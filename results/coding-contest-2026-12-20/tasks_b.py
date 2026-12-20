# Part B: facts about real tools, checked against this PC's tools on 2026-12-20. (question, list of accepted regexes)
import re
Q = [
 ("Which llama-server option sets the context size? Reply with only the option.", [r"(^|\s)(-c|--ctx-size)\b"]),
 ("Which llama-server option sets how many layers go to the GPU? Reply with only the option.", [r"-ngl\b|--n-gpu-layers\b|--gpu-layers\b"]),
 ("Which llama-server option keeps the MoE expert weights of the first N layers on the CPU? Reply with only the option.", [r"--n-cpu-moe\b|-ncmoe\b"]),
 ("Which llama-server option requires clients to send an API key? Reply with only the option.", [r"--api-key\b"]),
 ("Which llama-server option sets the number of parallel slots? Reply with only the option.", [r"(^|\s)(-np|--parallel)\b"]),
 ("Which llama-server option loads a model directly from a Hugging Face repo? Reply with only the option.", [r"(^|\s)(-hf|-hfr|--hf-repo)\b"]),
 ("Give the llama.cpp command that quantizes model-f16.gguf to Q4_K_M and writes out.gguf. Reply with only the command.", [r"llama-quantize\s+(\S+\s+)*model-f16\.gguf\s+out\.gguf\s+q4_k_m\b"]),
 ("In an Ollama Modelfile, what is the PARAMETER name for the context length? Reply with only the name.", [r"\bnum_ctx\b"]),
 ("In an Ollama Modelfile, what is the PARAMETER name for the number of layers sent to the GPU? Reply with only the name.", [r"\bnum_gpu\b(?!_)"]),
 ("In an Ollama Modelfile, what is the PARAMETER name for the repetition penalty? Reply with only the name.", [r"\brepeat_penalty\b"]),
 ("Which git command undoes the last commit but keeps its changes staged? Reply with only the command.", [r"git\s+reset\s+--soft\s+HEAD(~1?|\^)?(\s|$)"]),
 ("Which git command prints only the name of the current branch? Reply with only the command.", [r"git\s+branch\s+--show-current|git\s+rev-parse\s+--abbrev-ref\s+HEAD|git\s+symbolic-ref\s+--short\s+HEAD"]),
 ("Which curl option makes it follow redirects? Reply with only the option.", [r"(^|\s)(-L|--location)\b"]),
 ("Give the tar command that extracts archive.tar.gz into the existing folder out. Reply with only the command.", [r"tar\s+(-?[a-z]*x[a-z]*f?\s+archive\.tar\.gz|.*-x.*-f\s*archive\.tar\.gz).*(-C\s*out|--directory[= ]out)|tar\s+-C\s*out\s+-?[a-z]*x"]),
 ("Which environment variable limits which NVIDIA GPUs a CUDA program can see? Reply with only the name.", [r"\bCUDA_VISIBLE_DEVICES\b"]),
 ("Which Python standard library module (3.11+) reads TOML files? Reply with only the module name.", [r"\btomllib\b"]),
 ("Which nvidia-smi command prints only the used GPU memory as CSV? Reply with only the command.", [r"nvidia-smi\s+.*--query-gpu=memory\.used.*--format=csv|nvidia-smi\s+--format=csv.*--query-gpu=memory\.used"]),
 ("Which pip option installs a package for the current user only? Reply with only the option.", [r"--user\b"]),
]
# Python output questions: the answer is checked against what Python 3 really prints (computed when the exam runs)
P = [
 "print(round(2.5), round(3.5))",
 "print([1, 2, 3, 4, 5][::-2])",
 "print(bool('False'))",
 "x = [[0] * 2] * 2\nx[0][0] = 1\nprint(x)",
 "print(0.1 + 0.2 == 0.3)",
 "print('a,b,,c'.split(','))",
 "print(sorted(['b', 'A', 'a', 'B']))",
 "def f(a, l=[]):\n    l.append(a)\n    return l\nf(1)\nprint(f(2))",
 "print(int('0x1A', 16))",
 "print(7 // -2, 7 % -2)",
 "print({True: 'a', 1: 'b', 1.0: 'c'})",
 "a = (1)\nb = (1,)\nprint(type(a).__name__, type(b).__name__)",
 "print(' x '.strip() or 'empty', ''.strip() or 'empty')",
 "print(list(zip([1, 2, 3], 'ab')))",
 "print(-7 // 2 * 2 + -7 % 2)",
 "s = {1, 2, 3}\ns.discard(5)\nprint(len(s), 2 in s)",
 "print('%s-%r' % ('a', 'a'))",
 "print([i for i in range(10) if i % 3 == 0][-1])",
 "import itertools\nprint(list(itertools.accumulate([1, 2, 3, 4])))",
 "x = 10\ndef g():\n    x = 5\n    return [x for _ in range(2)]\nprint(g(), x)",
 "print(max([], default='none'))",
 "print('abc'[5:], len('abc'[5:]))",
]
def grade_fact(ans, pats):
    a = ans.strip().strip("`").replace("```", " ")
    return any(re.search(p, a, re.I | re.M) for p in pats)
