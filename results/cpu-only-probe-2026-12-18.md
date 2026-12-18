# CPU-only machine, rehearsed on the P16v (GPU hidden, i9-13900H, 2026-12-18)

`dofit bench` before and after `dofit probe`, predicted vs measured tok/s (start of chat / after 1841 tokens):

| model | default numbers | after `dofit probe` |
|---|---|---|
| Qwen3-0.6B Q8_0 | -35% / -30% | -9% / +7% |
| Qwen3-4B Q4_K_M | -11% / -7% | **+27% / +45%** |
| Qwen3-4B Q6_K | -8% / -5% | **+28% / +44%** |

The probe makes the 4B worse: it takes the geometric mean of two bandwidths 78-80% apart (0.6B much faster per byte than
4B), and real models are like the 4B. NOT fixed yet: wait for the AMD Lenovo and Intel Dell (Windows) before changing it.
