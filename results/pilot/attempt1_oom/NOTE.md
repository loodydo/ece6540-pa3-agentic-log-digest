# Pilot, first concurrent attempt (Dec 1, 01:14 to 01:20): stopped, not used

The 2B, 4B and 9B servers were started together, each with `-c 16384 -np 1` and llama-server's
default host-memory prompt cache (`--cache-ram`, 8192 MiB per server).

What happened
- 01:17:16 the 2B server stopped with `CUDA error: out of memory` (in `ggml_cuda_kernel_launch`,
  ggml-cuda/common.cuh:1888). The 4B server stopped within the same half minute.
- The GPU was not full: 7.7 of 16.3 GB in use one minute earlier.
- Host memory was: 0.1 GB of 15.4 GB RAM free and 1.4 GB of commit free two minutes later. The 9B
  server alone held 12.8 GB of private memory. Its log shows the prompt cache full
  ("making room for prompt cache entry, removing oldest entry (size = 255 MiB)"): every window is a
  new prompt, so each server kept filling its 8 GiB cache.
- The 9B run was stopped by hand at 01:20:31 to free the memory.

Fix: `--cache-ram 0` in scripts/start-bonsai2-{2b,4b,9b}.cmd. Every pilot request already sends
`cache_prompt: false`, so the cache was never read.

What is in this folder: the records of that attempt, kept as they were written.
- 2b: variant C (13 windows) complete; suite pass: 28 windows answered, 32 CRASH (server gone).
- 4b: grammar probe (first four requests); variant C: 3 windows answered, 9 ERROR (server gone).
- 9b: variant C (13 windows) and the suite pass (60 windows) complete, on a healthy server.
None of these records is used in the pilot tables. All runs were repeated with the fixed scripts.
