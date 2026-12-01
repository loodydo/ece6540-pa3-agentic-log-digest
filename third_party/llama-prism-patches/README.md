# The llama-server our runs used

You do not need this folder to run the system. `python scripts/grade.py run` downloads the public
PrismML release `prism-b10743-adfffbe`, and that release runs it. This folder only records the
exact server behind our own numbers.

Our runs used a local build of PrismML's llama.cpp (https://github.com/PrismML-Eng/llama.cpp):
the release `prism-b10743-adfffbe`, the seven commits that follow it on PrismML's `prism` branch,
and five local commits. Its `/props` endpoint reports build `b10755-a5a14eeb`, which is the build
named in `data/canary_27b_pq2_0_gpu.json` and in every run record.

| # | Commit | Where it is | What it does |
|---|---|---|---|
| 0 | `adfffbe41b2cabcd51fff326ab045662265062bb` | PrismML, tag `prism-b10743-adfffbe` | the public release |
| 1 | `84445367fbaf79c00ff64bc93a0689cdb3eee54d` | PrismML, branch `prism` | SYCL kernel work (#288) |
| 2 | `79971a480be61252ef12fb51d08666de754f3c81` | PrismML, branch `prism` | Metal kernel work (#287) |
| 3 | `87268f775d74cf8f7ffc6c22a95684aa55995533` | PrismML, branch `prism` | SYCL: PTQ1_0 and PQ2_0 prompt batches (#278) |
| 4 | `5244ceade1f1b63e0ba785ac6dcf5c36e01195f0` | PrismML, branch `prism` | CUDA: 27B with a long context on 12 GB cards (#221) |
| 5 | `445fa82098e77b6da927e0251d8636001ac12c2c` | PrismML, branch `prism` | Metal kernel work (#292) |
| 6 | `3285e757a623251eec6e04b8a4e6d89efca089f0` | PrismML, branch `prism` | speculative decoding: beam selection (#284) |
| 7 | `88c4bc60b9c9578f134385be9535e853f2db9b9f` | PrismML, branch `prism` | CUDA: a bounds fix in a matrix-vector kernel (#258) |
| 8 | `33cf989f6c74606553d19b1c521ba3f269293bba` | `0001-*.patch` | CUDA: an FP16 matrix-vector path for older (Pascal-class) GPUs, and an opt-in profiler. Speed only. |
| 9 | `891c9e0434d9405ba93f4ed1b50331aea415d948` | `0002-*.patch` | the same kernel with another memory layout. Speed only. |
| 10 | `dab4d1ed8cc0a0255dfb7cc2977f61fc4a0254cf` | `0003-*.patch` | CUDA graphs on Pascal GPUs, kept per batch shape. Speed only. |
| 11 | `406cf41cf172b664a7f6281b38526642557cebe9` | `0004-*.patch` | loads a model file whose speculative-decoding (MTP) head has a reduced vocabulary |
| 12 | `a5a14eeb161596fa3007dbfe957cc94e433ce693` | `0005-*.patch` | ignores stored weights of MTP layers that are not loaded |

The seven PrismML commits are public and are not copied here. The five patches are the local
commits, exported with `git format-patch 88c4bc60..a5a14eeb`. Their code is unchanged: applied
in order on `88c4bc60` they give exactly the tree of `a5a14eeb`. A few lines of their commit
messages were removed, so `git am` gives commit ids other than those in the table.

What matters for the results:

- None of the five local commits is needed to run the system on the public file. Three are speed
  paths for older GPUs. Two concern a speculative-decoding head inside a model file.
- Our model file was `Ternary-Bonsai-2-27B-PQ2_0-MTP-dv64k.gguf`: the public PQ2_0 weights with
  such a head stored beside them. Our Part 3 runs start the server without speculative decoding
  (no `--spec-type` flag; the command line is in every run record), so that head is not used.
  The public file `Ternary-Bonsai-2-27B-PQ2_0.gguf` has the same main weights and no head.
- The per-request thinking budget (`thinking_budget_tokens`), which the system's token budget
  needs, is already in the release `prism-b10743-adfffbe`.
- Our built server is not in this repository: its folder is 823 MB (one CUDA library alone is
  638 MB), and it was compiled with native CPU code (`GGML_NATIVE=ON`,
  `CMAKE_CUDA_ARCHITECTURES` 60 or 70), so it is not a portable binary.

## Rebuilding that server (optional; we have not done this on a second machine)

Needs git, CMake, a C++ compiler and the CUDA toolkit.

    git clone https://github.com/PrismML-Eng/llama.cpp tools/llama-prism-src
    cd tools/llama-prism-src
    git checkout 88c4bc60b9c9578f134385be9535e853f2db9b9f
    git am ../../third_party/llama-prism-patches/000*.patch
    cmake -B build -DGGML_CUDA=ON -DLLAMA_BUILD_NUMBER=10755
    cmake --build build --config Release -j --target llama-server
    cd ../..
    python scripts/grade.py run --server-bin tools/llama-prism-src/build/bin/Release/llama-server.exe

On Linux the binary is `build/bin/llama-server`.
