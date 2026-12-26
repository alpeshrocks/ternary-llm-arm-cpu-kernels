# Design notes

## The question

BITCOS stores a ternary matrix as one presence bit per weight plus one sign bit per non-zero weight, so it costs 2 - z bits per weight at zero density z. Five-trit packing costs 1.625 bits and 2-bit packing 2 bits, whatever the density. The paper shows the smaller layout wins on AVX-512, AVX2 and an Intel GPU. Decode matvec is usually limited by memory bandwidth, so fewer bytes should mean more speed. The open question is whether that holds on a CPU whose vector unit lacks the instructions the paper relies on.

## What the paper's kernels lean on

On AVX-512 the presence bits go straight into a mask register (`kmovd`), and `pdep` drops the compacted sign bits onto the present positions in one instruction. Masked moves then pick +s or -s. The paper counts three unpacking instructions per 32 weights. Its AVX2 kernel has no mask registers, so presence expansion costs five instructions, but it still uses `pdep`.

NEON has neither. There are no predicate registers, and no bit-deposit or bit-compress instruction (SVE2 has BDEP and BEXT, but the M3 has no SVE). Each replacement below was built and timed.

## Three ways to place the sign bits on NEON

For one 32-weight step, P is the 32-bit presence word and S holds the next 32 bits of the sign stream, loaded from the bit cursor with one unaligned 64-bit load and a shift. The cursor moves forward by popcount(P).

1. **Rank table plus TBL (`bitcos_neon`).** Expand P and S into byte masks (broadcast, TBL, CMTST). The rank of lane i is the number of present lanes before it. Per presence byte that is a lookup in a 2 KB table, plus the byte's offset: a prefix of per-byte popcounts done with one SWAR popcount and one multiply. Then a two-register TBL picks sign byte rank[i] for lane i. Masking with the presence mask and OR-ing in 1 gives int8 +1, -1 or 0. This is a vector version of `pdep`.
2. **Gather the activations (`bitcos_neon_gather`).** Turn the problem around. For presence byte b, slot k holds the activation at the k-th present position (a 2 KB position table plus a two-register TBL over the 32 activations). Its sign is then bit excl[b] + k of the stream, which needs only an offset plus a constant, with no rank table. Empty slots use index 0x80 or more, which TBL turns into 0, so no presence mask is needed. This version uses the fewest instructions of the three.
3. **Software `pdep` table (`bitcos_neon_pdeplut`).** A 64 KB table maps (presence byte, sign byte) to the deposited byte. Four scalar lookups per step, each shifting the remaining sign bits by that byte's popcount, then the same mask expansion. The lookups form a serial chain, and it was the slowest.

All three finish with the SDOT instruction the 2-bit and five-trit kernels use, so the comparison isolates the unpacking cost.

## Why these formats and blocks

- **One fp16 scale per 256 weights for every ternary format.** This matches llama.cpp's TQ1_0 and TQ2_0. BitNet itself uses one scale per tensor, which would lower every format's cost by the same 0.0625 bits.
- **Row-major BITCOS with a uint32 offset per row.** The paper stores 32-row bitmap words column-interleaved, so a GPU or wide CPU kernel can load several output columns at once. A decode matvec on four CPU threads splits by rows, and each thread walks its own rows' sign streams with a cursor, as the paper describes. The row offset costs 32/cols bits per weight (0.0125 at 2560) and is counted.
- **8 guard bytes per matrix.** These let the 64-bit sign load at the end of the last row stay inside the buffer. Rows are contiguous, so a load that runs past one row reads harmless bytes of the next.
- **int8 activations with block sums.** Activations are int8 per 256 values, as in llama.cpp's Q8_K. For the 2-bit and five-trit codes (0, 1, 2) the kernel computes sum(q x) - sum(x) with a precomputed block sum, which saves the subtraction of 1. This gives the baselines their best case.

## Timing method

- Each `ternbench gemv` job builds one random matrix and encodes it in every format. Within each round, every kernel, thread count and cache state takes a turn (the order rotates each round), and the job reports the median of 25 calls after 5 warm-ups.
- "From DRAM" cycles through as many copies of a format as fill 64 MB. That is more than the M3's caches, so each call streams its weights from memory, the way decode does.
- Speed ratios are computed between kernels in the same round, seconds apart. The interval is a 95% bootstrap over rounds and runs. Two runs (a, b) used different random matrices.
- The bandwidth roof is a NEON read loop over 256 MB. It reads at 1, 4 and 8 threads, and the best value is used as the roof.
- Instruction counts come from non-inlined probes around the exact block functions (`src/cpp/probe.cpp`). Only the BITCOS kernels keep their 8-step loop. Its body is counted 8 times. A probe adds a call and, for BITCOS, a store of the cursor, which is about 2 instructions per 32 weights.

## Alternatives not built

- **Xe2-style tables.** The paper's GPU kernel looks up 4 presence bits plus 4 sign bits in a 256-entry table that gives four codes. On NEON this becomes scalar lookups, like the software `pdep` version, which was the slowest.
- **T-MAC-style activation tables.** Precompute partial sums per small group of activations, then look them up by weight pattern. With compacted signs the lookup key needs the scattered sign pattern, which brings back the same scatter.
- **Decode signs per block in a byte-aligned stream.** Rounding each block's signs to a byte costs 3.5 bits per 256 weights on average (0.014 bits per weight). That would let a block's sign bytes be loaded once. It removes a few scalar instructions per step, not the vector scatter.

## What would change the answer

A core that decodes BITCOS at memory speed. On this M3 one core reaches only a fraction of the read bandwidth with BITCOS, and about 26 cores would be needed to saturate it (see the roofline table). An ARM core with SVE2 BDEP, or a chip with much less bandwidth per core, could flip the result. The paper's x86 platform has `pdep` in hardware, and the Colab notebook times exactly that case.

## What I would do next

- Run the Colab notebook to check the paper's AVX2 claim on a real x86 CPU.
- Try an ARM server core with SVE2 BitPerm (for example Neoverse V2) where BDEP exists.
- Measure end-to-end decode with BITCOS used only for the layers where its bytes win, and five-trit elsewhere.
