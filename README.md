# ternary-llm-arm-cpu-kernels

This repository asks whether BITCOS, the ternary weight layout from "Breaking the 1.58-bit Barrier for Ternary LLMs" (Georganas, Heinecke and Dubey, [arXiv 2609.16338](https://arxiv.org/abs/2609.16338)), makes decode matrix-vector products faster on Apple Silicon CPUs (ARM64 NEON). BITCOS stores a presence bitmap plus a compacted sign vector, and I compare it with five-trit and 2-bit packing. On NEON the answer is no. BITCOS stores fewer bytes than five-trit packing once 37.5 to 40% of the weights are zero, but its kernel is about two to three times slower than five-trit at every zero density from 0.30 to 0.60.

## What I found

NEON has no bit-deposit instruction, so placing the sign bits costs too many instructions. `make results` regenerates every number below from the raw rows in `results/`.

<!-- results:begin -->

- BITCOS is the smallest of the three ternary formats once enough weights are zero. For a 6912x2560 layer it overtakes five-trit packing at a zero density between 0.375 and 0.400. At 40% zeros it needs 1.676 bits per weight against 1.688 for five-trit and 2.0625 for 2-bit, counting scales, row offsets and padding.
- On NEON the smaller format does not give a faster kernel. With 4 threads reading weights from DRAM, the best BITCOS kernel ran at 0.33 to 0.45 times the speed of five-trit and 0.21 to 0.33 times the speed of 2-bit across all shapes and zero densities from 0.30 to 0.60 (above 1 would mean faster).
- The BITCOS kernel is limited by its instruction count. NEON has no bit-deposit (pdep) and no mask registers, so placing the compacted sign bits is expensive: the leanest NEON BITCOS kernel executes 61 instructions per 32 weights, against 13 for five-trit and 7 for 2-bit (the AVX2 version with hardware pdep needs 29). One core decodes 16.2 G weights/s of BITCOS (3.4 GB/s) against 73.5 G weights/s for 2-bit; the best measured read bandwidth was 90 GB/s, so BITCOS would need about 26 cores to become memory-bound.
- Qwen2.5 weights ternarized after training have fewer zeros than trained ternary models. Absmean ternarization with one scale per tensor gave weighted zero densities of qwen2.5-0.5b 0.350, qwen2.5-1.5b 0.347; the paper reports 0.30 to 0.51 for 29 trained ternary models.

### Storage

Exact bytes from `ternbench info` for shape ffn_up_6912x2560 (`results/accounting.jsonl`):

| Target zeros | Measured zeros | BITCOS codes only | BITCOS total | Five-trit total | 2-bit total | Q4_0 total | BITCOS smaller than five-trit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.300 | 0.2998 | 1.7002 | 1.7766 | 1.6875 | 2.0625 | 4.5000 | no |
| 0.350 | 0.3501 | 1.6499 | 1.7263 | 1.6875 | 2.0625 | 4.5000 | no |
| 0.375 | 0.3751 | 1.6249 | 1.7012 | 1.6875 | 2.0625 | 4.5000 | no |
| 0.400 | 0.4002 | 1.5998 | 1.6762 | 1.6875 | 2.0625 | 4.5000 | yes |
| 0.450 | 0.4499 | 1.5501 | 1.6264 | 1.6875 | 2.0625 | 4.5000 | yes |
| 0.500 | 0.5001 | 1.4999 | 1.5763 | 1.6875 | 2.0625 | 4.5000 | yes |
| 0.550 | 0.5501 | 1.4499 | 1.5263 | 1.6875 | 2.0625 | 4.5000 | yes |
| 0.600 | 0.6000 | 1.4000 | 1.4763 | 1.6875 | 2.0625 | 4.5000 | yes |

### Decode matvec, 4 threads, weights from DRAM

Median microseconds per call for shape ffn_up_6912x2560 (`results/gemv_sweep.jsonl`):

| Zeros | 2-bit us | Five-trit us | BITCOS rank us | BITCOS gather us | BITCOS pdep-table us | Q4_0 us | Best BITCOS speed vs five-trit | vs 2-bit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.30 | 115 | 158 | 526 | 445 | 672 | 191 | 0.40 (0.31 to 0.43) | 0.26 (0.22 to 0.28) |
| 0.35 | 117 | 186 | 592 | 460 | 616 | 208 | 0.43 (0.38 to 0.51) | 0.26 (0.24 to 0.33) |
| 0.40 | 111 | 166 | 563 | 464 | 482 | 194 | 0.40 (0.34 to 0.44) | 0.27 (0.21 to 0.30) |
| 0.45 | 115 | 183 | 494 | 465 | 674 | 196 | 0.39 (0.38 to 0.39) | 0.25 (0.24 to 0.26) |
| 0.50 | 93.4 | 138 | 428 | 442 | 517 | 176 | 0.33 (0.28 to 0.35) | 0.21 (0.19 to 0.23) |
| 0.55 | 79.7 | 124 | 390 | 351 | 463 | 161 | 0.40 (0.37 to 0.44) | 0.25 (0.23 to 0.27) |
| 0.60 | 108 | 163 | 399 | 397 | 532 | 176 | 0.42 (0.37 to 0.45) | 0.24 (0.22 to 0.37) |

### Where BITCOS becomes faster, if anywhere

All shapes, thread counts and cache states:

| Shape | Threads | Weights | BITCOS faster than five-trit from | faster than 2-bit from |
| --- | --- | --- | --- | --- |
| attn_qo_2560x2560 | 1 | hot | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| attn_qo_2560x2560 | 1 | stream | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| attn_qo_2560x2560 | 4 | hot | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| attn_qo_2560x2560 | 4 | stream | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_up_6912x2560 | 1 | hot | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_up_6912x2560 | 1 | stream | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_up_6912x2560 | 4 | hot | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_up_6912x2560 | 4 | stream | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_down_2560x6912 | 1 | hot | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_down_2560x6912 | 1 | stream | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_down_2560x6912 | 4 | hot | none in 0.30 to 0.60 | none in 0.30 to 0.60 |
| ffn_down_2560x6912 | 4 | stream | none in 0.30 to 0.60 | none in 0.30 to 0.60 |

### Cost of each unpacking design

Shape ffn_up_6912x2560 at 40% zeros:

| Kernel | Bits per weight | ps per weight, 1 thread, in cache | GB/s of weights, 1 thread, in cache | GB/s of weights, 4 threads, from DRAM |
| --- | --- | --- | --- | --- |
| 2-bit (TQ2) | 2.062 | 13.6 | 18.9 | 41.1 |
| five-trit (TQ1) | 1.688 | 23.5 | 9.0 | 22.5 |
| BITCOS, rank table + TBL scatter | 1.676 | 74.5 | 2.8 | 6.6 |
| BITCOS, gather activations | 1.676 | 61.6 | 3.4 | 8.0 |
| BITCOS, 64 KB software pdep table | 1.676 | 92.4 | 2.3 | 7.7 |
| Q4_0 (4.5 bits) | 4.500 | 24.1 | 23.3 | 51.2 |

### Instructions per 32 weights

Counted from the disassembly of each block function (`results/instruction_counts.jsonl`):

| Kernel | Instructions per 256 weights | per 32 weights |
| --- | --- | --- |
| 2-bit (TQ2), NEON | 57 | 7.1 |
| five-trit (TQ1), NEON | 101 | 12.6 |
| BITCOS gather, NEON | 489 | 61.1 |
| BITCOS rank table + TBL, NEON | 537 | 67.1 |
| BITCOS software pdep table, NEON | 600 | 75.0 |
| 2-bit (TQ2), AVX2 | 54 | 6.8 |
| five-trit (TQ1), AVX2 | 135 | 16.9 |
| BITCOS with hardware pdep, AVX2 | 233 | 29.1 |

### Roofline

From `results/bandwidth.jsonl`; the chart is in `docs/roofline.svg`:

| Kernel | Bytes per weight | G weights/s per core (in cache) | GB/s one core asks for | Memory roof, G weights/s | Cores to reach the roof | Measured, 4 threads from DRAM, G weights/s |
| --- | --- | --- | --- | --- | --- | --- |
| 2-bit (TQ2) | 0.2578 | 73.5 | 18.9 | 347 | 4.7 | 159.5 |
| five-trit (TQ1) | 0.2109 | 42.5 | 9.0 | 424 | 10.0 | 106.7 |
| BITCOS, rank table + TBL scatter | 0.2095 | 13.4 | 2.8 | 427 | 31.8 | 31.4 |
| BITCOS, gather activations | 0.2095 | 16.2 | 3.4 | 427 | 26.3 | 38.2 |
| BITCOS, 64 KB software pdep table | 0.2095 | 10.8 | 2.3 | 427 | 39.5 | 36.7 |
| Q4_0 (4.5 bits) | 0.5625 | 41.4 | 23.3 | 159 | 3.8 | 91.1 |

### Qwen2.5 weights ternarized after training

From `results/qwen_density.jsonl` and `results/qwen_gemv.jsonl`:

| Model (MLX 4-bit, ternarized after the fact) | Absmean scale | Linear layers | Zero density, weighted | Range over layers | BITCOS codes, bits per weight | Layers where BITCOS beats five-trit in total bytes |
| --- | --- | --- | --- | --- | --- | --- |
| qwen2.5-0.5b | per 256 weights | 24 | 0.350 | 0.346 to 0.358 | 1.650 | 0 of 24 |
| qwen2.5-0.5b | per tensor | 168 | 0.350 | 0.317 to 0.434 | 1.650 | 0 of 24 |
| qwen2.5-1.5b | per 256 weights | 196 | 0.350 | 0.316 to 0.375 | 1.650 | 0 of 196 |
| qwen2.5-1.5b | per tensor | 196 | 0.347 | 0.318 to 0.388 | 1.653 | 0 of 196 |

| Matrix | Shape | Zeros | Threads | Five-trit us | Best BITCOS us | Same on synthetic, us | BITCOS speed vs five-trit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen1.5b_L14_down_proj | 1536x8960 | 0.351 | 1 | 329 | 847 | 882 | 0.39 (0.38 to 0.47) |
| qwen1.5b_L14_down_proj | 1536x8960 | 0.351 | 4 | 150 | 377 | 359 | 0.40 (0.39 to 0.45) |
| qwen1.5b_L14_q_proj | 1536x1536 | 0.371 | 1 | 55.5 | 142 | 152 | 0.39 (0.38 to 0.39) |
| qwen1.5b_L14_q_proj | 1536x1536 | 0.371 | 4 | 34.8 | 76.4 | 79.3 | 0.46 (0.43 to 0.49) |
| qwen1.5b_L14_up_proj | 8960x1536 | 0.346 | 1 | 324 | 831 | 844 | 0.39 (0.38 to 0.49) |
| qwen1.5b_L14_up_proj | 8960x1536 | 0.346 | 4 | 147 | 361 | 377 | 0.41 (0.39 to 0.43) |

### Colab

From `results/colab/colab_rows.jsonl`:

| Measurement | Result |
| --- | --- |
| Zero density of released ternary checkpoints (BitNet b1.58 2B4T) | not yet run |
| AVX2 BITCOS (hardware pdep) against five-trit and 2-bit, Colab CPU | not yet run |

Conditions: Apple M3 (4 performance and 4 efficiency cores, 16 GB), shared with other builds: 1-minute load average 3.3 to 7.6 during the sweep. Runs a, b, 10 rounds in all, each the median of 25 timed calls after 5 warm-up calls. Kernels take turns within each round and speed ratios are paired within a round; intervals are 95% bootstrap intervals over rounds. "From DRAM" cycles through 64 MB of copies of each matrix so the weights cannot stay in cache.

<!-- results:end -->

## Quick start

You need macOS on Apple Silicon (M1 or later), the Xcode command line tools and [uv](https://docs.astral.sh/uv/).

```bash
make setup      # uv sync, then build build/ternbench and build/test_kernels
make check      # ruff, format, mypy --strict, C++ unit tests, pytest
make demo       # offline: storage per format, correctness checks, stored findings
make results    # rebuild every table from results/*.jsonl (no timing)
make sweep      # timing runs; each goes through the machine's shared job queue
```

`make build-x86` builds the AVX2 kernels for x86-64. On a Mac they run under Rosetta 2 for correctness only. The Colab notebook in `notebooks/` times them on a real x86 CPU.

## How it works

```mermaid
flowchart LR
    W[Ternary matrix] --> E{Encoders}
    E --> T2[2-bit: 66 B per 256]
    E --> T1[Five-trit: 54 B per 256]
    E --> B[BITCOS: bitmap + compacted signs]
    E --> Q[Q4_0: 18 B per 32]
    B --> S{Sign placement on NEON}
    S --> R[Rank table + TBL]
    S --> G[Gather activations]
    S --> P[Software pdep table]
    T2 & T1 & R & G & P --> D[int8 codes, SDOT with int8 activations]
    Q --> D
    D --> Y[y = W x]
```

All three ternary formats store one fp16 scale per 256 weights and feed int8 codes to the same SDOT instruction. They differ only in how the codes are unpacked, and their outputs are identical bit for bit.

BITCOS needs a stand-in for `pdep` on NEON, because the compacted sign bit for the k-th non-zero weight has to reach that weight's lane. I built three versions. The first computes each lane's rank with a 2 KB table and moves sign bytes with a two-register TBL. The second skips the scatter and gathers the activations of present weights next to their signs. The third uses a 64 KB software bit-deposit table. DESIGN.md explains each one.

During decode the weights come from DRAM, so "from DRAM" timings cycle through 64 MB of copies of each matrix, the way a decode step walks every layer once per token. "In cache" timings reuse one copy and show the instruction limit.

Instructions per 32 weights come from the disassembly of each kernel's block function (`ternkern icount`). These counts do not depend on machine load, which timings do.

## How it was tested

- `build/test_kernels` runs about 138,000 C++ checks. They cover every five-trit byte code, the scatter tables, encode and decode round trips at zero densities 0 to 1, exact byte accounting, and every kernel against a double-precision reference.
- `ternbench verify` runs 200 random shapes and densities, plus the all-zero and all-non-zero edge cases. Every NEON and AVX2 ternary kernel must match its scalar reference bit for bit, Q4_0 must match within a relative error of 1e-5, and the three ternary formats must agree with each other. The AVX2 build was checked under Rosetta 2. See `results/verify.jsonl`.
- pytest covers the Python byte formulas against the C++ allocations, the safetensors reader and MLX dequantizer on synthetic files, resumable suites, the report from both partial and complete runs (with and without Colab rows), the disassembly counter, and a local run of every notebook cell.
- Timing ran in two sweeps (runs a and b) with different random matrices, at three BitNet b1.58 2B4T layer shapes, seven zero densities, 1 and 4 threads, and both cache states. Each run has 5 rounds of 25 timed calls. Kernels take turns within each round, and speed ratios are paired within a round.

## Limits and failures seen

- The Mac was shared with other builds running at the same time. The load average for each timing row is in the raw files, and the conditions line above gives the range. Ratios are more reliable than absolute microseconds. The first smoke run happened at a load average near 20 (88 a minute earlier); the sweeps ran at 3 to 8.
- Threads can land on efficiency cores. macOS has no core pinning, and the binary's request for the user-interactive QoS class only suggests performance cores.
- My NEON kernels may not be the best possible. The gather version cut the count from 67 to 61 instructions per 32 weights, while five-trit needs 13. A better trick may exist, and DESIGN.md lists the ideas I did not build. SVE2 has a bit-deposit instruction (BDEP), but the M3 has no SVE.
- I did not reproduce the paper's x86 or GPU results. The AVX2 kernels exist and are correct under Rosetta 2, but this Mac cannot time them. The Colab notebook will.
- The Qwen weights were ternarized after training. They come from 4-bit MLX checkpoints passed through BitNet's absmean rule. They show realistic magnitude spreads and say nothing about model quality, and their zero density (about 0.35) is lower than that of the paper's trained models. Qwen2.5-0.5B's hidden size, 896, is not a multiple of 256, so only 24 of its 168 layers could be priced in total bytes.
- Some things failed during the build. The first BITCOS kernel was five times slower than 2-bit in the smoke run, which led to the two other designs. The disassembly counter first missed loops whose branch target had a short address, and a unit test caught it. `ruff --fix` rewrote the generated notebook, which then disagreed with its generator. Notebooks are now excluded from ruff, and a test checks that the notebook matches the generator.
- The coding assistant that built this repository wrote the synthetic matrices, the test cases, the expected values and the analysis. No person has checked them.

## Credits

- BITCOS layout and the question: E. Georganas, A. Heinecke, P. Dubey, "Breaking the 1.58-bit Barrier for Ternary LLMs", arXiv 2609.16338 (2026). The zero density 0.4219 used in the demo and the 0.30 to 0.51 range come from that paper's Table I. No code was released, so the kernels here are my own reading of the method.
- The 2-bit and five-trit layouts follow llama.cpp's TQ2_0 and TQ1_0 (MIT), including the NEON shift-and-add trit extraction. Q4_0 follows llama.cpp's Q4_0.
- The absmean ternarization rule comes from BitNet b1.58 (Ma et al., 2024). Layer shapes are from BitNet b1.58 2B4T.
- The fp16 conversion and thread pool were copied from my sibling repository `llm-inference-engine-cpp` (same author, MIT).
- Related ternary CPU kernels I did not benchmark: bitnet.cpp (I2_S, TL1, TL2) and T-MAC.
