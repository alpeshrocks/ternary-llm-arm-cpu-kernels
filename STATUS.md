# Status

Builder state for this repository. Read this first after a restart.

## Done
- Folder created, `git init -b main` (no commits, no remote).
- Paper read (arXiv 2609.16338 abstract and HTML). No code release found.
- C++ formats (tq2, tq1, bitcos, q4_0), scalar + NEON + AVX2 kernels, unit tests (`make build build-x86`).
  NEON and AVX2 (Rosetta 2) kernels pass `ternbench verify` bit for bit.
- Python harness: native.py, suites.py (resumable timing suites), accounting.py, weights.py,
  ternarize.py, stats.py, report.py, roofline.py, cli.py.

- Results on disk: accounting, verify (native + Rosetta x86), instruction counts, bandwidth,
  sweep run a (21 jobs), Qwen density (584 rows), Qwen exports in build/qwen.
- Tests (48), README, DESIGN, LICENSE, CI, Colab notebook + generator + notebooks/README.md.

## Running
- nothing

## Heavy budget used (timing only, from build-queue/state/log.tsv)
- about 1.5 minutes of 40: smoke 1 s, bandwidth+sweep-a 44 s, scalar+sweep-b+qwen 47 s
  (ternarize 11 s, not timing).

## Finished
- All suites complete (`uv run ternkern status` shows 0 missing), `make results` regenerated,
  `make check` passes (48 pytest, 138,344 C++ checks), demo transcript in docs/demo.txt.
- Open: Colab notebook (CPU runtime, about 10 to 15 minutes) not yet run; its tables say "not yet run".
