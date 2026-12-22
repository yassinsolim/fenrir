# Fenrir

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-informational)
![Platforms](https://img.shields.io/badge/platforms-Android%20ARM64%20%7C%20macOS%20%7C%20Linux-lightgrey)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

Fenrir is a small LLM inference engine for Qualcomm Snapdragon handhelds and phones. It runs
Llama, SmolLM2 and Qwen2.5 GGUF files on the **Adreno GPU through OpenCL** and falls back to
an **ARM64 NEON `sdot` CPU backend** that doubles as the numerical reference.

- **Zero dependencies.** Plain C++20, POSIX and CMake. OpenCL is loaded at run time with
  `dlopen("/vendor/lib64/libOpenCL.so")`, so building needs no OpenCL SDK and no vendor library.
- **Adreno-first weights.** Q4_0 (and every other supported type) is repacked at load into a
  block-major, row-minor layout so a 64-lane wave issues fully coalesced 128-bit reads.
  Weights are sharded below `CL_DEVICE_MAX_MEM_ALLOC_SIZE` (1 GiB on Adreno 740).
- **Real GGUFs.** GGUF v2/v3, zero-copy `mmap`, `llama` and `qwen2` architectures, tensor types
  `Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q6_K F16 F32` (the mix real "Q4_0" files contain: a Q6_K embedding,
  a few Q4_1 tensors, ...), SentencePiece and byte-level BPE tokenizers that match llama.cpp's
  reference vectors.
- **Three binaries.** `fenrir-run` (CLI), `fenrir-bench` (roofline, pp/tg, parity and perplexity
  gates) and `fenrir-serve` (OpenAI-compatible HTTP + SSE with load-on-demand and idle unload).
- **Fail-closed memory.** Before allocating, Fenrir compares weights + KV cache against
  `MemAvailable` (minus 1 GiB) and refuses with a suggested `--ctx` instead of taking the
  device down.

## Hardware matrix

| SoC | Devices | GPU | CPU baseline | Status |
| --- | --- | --- | --- | --- |
| Snapdragon 8 Gen 2 (QCS8550) | AYN Thor Max | Adreno 740, OpenCL 3.0, fp16, 1 GiB max alloc | X3 + A715 + A510, `dotprod` | Primary target |
| Snapdragon 865 | Retroid Pocket Flip 2 | Adreno 650 | A77, `dotprod` + `fp16`, no `i8mm` | Supported; not yet measured |
| Snapdragon 8 Gen 3 | - | Adreno 750 | X4 + A720 | Expected to work; not tested |
| Snapdragon 8 Elite | - | Adreno 830 | Oryon | Expected to work; not tested |

The Android build targets `-march=armv8.2-a+dotprod+fp16` so one binary runs on all of them.
Devices without `cl_khr_fp16` run the same kernels in fp32.

## Quick start

Requirements: CMake 3.22+, Ninja, a C++20 compiler; for Android, NDK r27
(`sdkmanager "ndk;27.1.12297006"`) and `adb`.

### Host (CPU backend, tests)

```sh
cmake --preset host-release
cmake --build --preset host-release
ctest --test-dir build-host --output-on-failure
./build-host/fenrir-run -m model.gguf -p "The capital of France is" -n 32 --temp 0
```

### Android ARM64

```sh
scripts/build-android.sh                       # cmake --preset android-arm64 && build
scripts/deploy-adb.sh --test                   # push binaries, run the tests on the device
scripts/deploy-adb.sh -m Llama-3.2-3B-Instruct-Q4_0.gguf --serve
```

`cmake/android-ndk.cmake` finds the NDK through `ANDROID_NDK`, `ANDROID_NDK_HOME`,
`ANDROID_HOME` or the usual SDK directories. Presets: `android-arm64`, `host-debug`,
`host-release`.

## Tools

```text
fenrir-run   -m model.gguf -p "prompt" -n 64 --temp 0 --backend opencl|cpu --ctx 4096
fenrir-bench                         # CPU and Adreno bandwidth + Q4_0 GEMV roofline with FP64 parity
fenrir-bench -m model.gguf           # pp / tg tokens per second and effective GB/s, all backends
fenrir-bench -m model.gguf --parity  # OpenCL vs CPU logit gate (exit status 0 = pass)
fenrir-bench -m model.gguf --perplexity text.txt -c 512 --chunks 8
fenrir-serve -m model.gguf --port 8080 --sleep-idle-seconds 300
```

`--ctx` defaults to 4096; `--ctx 0` means the trained context capped at 4096. A 131,072-token
Llama 3.2 context would need ~15 GB of KV cache, so Fenrir never allocates it implicitly.

### Parity gate

`--parity` teacher-forces the CPU's greedy tokens through both backends and compares the logits
at every prompt position (GEMM path) and decode step (GEMV path). It prints each position and
then judges explicit gates, all adjustable:

| Gate | Default | Option |
| --- | --- | --- |
| worst cosine similarity | >= 0.995 | `--min-cos` |
| worst max abs logit difference | <= 2.0 | `--max-abs` |
| top-1 agreement | >= 85 % | `--min-agree` |
| top-1 disagreement with a CPU top-2 gap >= tie margin | none | `--tie-margin` (1.0) |

### Perplexity

`--perplexity FILE` follows `llama-perplexity`: the text is tokenized once, split into
`-c`-token chunks, each chunk starts from an empty cache with its first token set to BOS, and
only the second half of each chunk is scored. Use the same GGUF, text, `-c` and `--chunks` as
`llama-perplexity` to compare the two engines.

## OpenAI-compatible server and OMP

`fenrir-serve` speaks HTTP/1.1 with SSE and no third-party code:

| Endpoint | Method | Notes |
| --- | --- | --- |
| `/health` | GET | `{"status":"ok","loaded":bool,...}` |
| `/v1/models` | GET | model id, `context_length`, load status |
| `/v1/chat/completions` | POST | `stream`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `max_tokens` / `max_completion_tokens`, `stream_options.include_usage`; string or `[{type:"text"}]` content |
| `/models/unload` | POST | free the model now |

The model loads on the first chat request and unloads after `--sleep-idle-seconds` of
inactivity. Prompt prefixes shared with the previous request are reused from the KV cache, and
a client that disconnects mid-stream cancels generation.

To use a phone or handheld as an OMP backend:

```sh
scripts/deploy-adb.sh -m Llama-3.2-3B-Instruct-Q4_0.gguf --serve   # includes adb forward tcp:8080 tcp:8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":16}'
```

Then point an OpenAI-compatible provider at `http://127.0.0.1:8080/v1`; the `model` field is
optional.

## Measured on AYN Thor Max (Snapdragon 8 Gen 2 / Adreno 740, Android 13)

| Model (Q4_0) | Backend | Prefill | Decode | Effective BW | Parity / Perplexity |
| --- | --- | ---: | ---: | ---: | --- |
| `SmolLM2-135M-Instruct` | **ARM64 NEON `sdot`** (`-t 4`) | **367.25 tok/s** (`pp256`) | **236.14 tok/s** (`tg128`) | `21.24 GB/s` | PPL `8.7661` (CPU) vs `llama.cpp` `8.7667` |
| `SmolLM2-135M-Instruct` | **Adreno 740 OpenCL** | `77.32 tok/s` (`pp256`) | `65.32 tok/s` (`tg128`) | `6.24 GB/s` | PPL **`8.7652`** vs `llama.cpp` `8.7918`; parity PASS (`78/80`, worst cos `0.9951`) |
| `Llama-3.2-3B-Instruct` | **ARM64 NEON `sdot`** (`-t 4`) | **19.34 tok/s** (`pp64`) | **12.68 tok/s** (`tg32`) | `24.27 GB/s` | Reference backend |
| `Llama-3.2-3B-Instruct` | **Adreno 740 OpenCL** | `2.21 tok/s` (`pp64`) | `12.59 tok/s` (`tg32`) | `24.84 GB/s` | Parity PASS (**`80/81`** agree, worst cos **`0.9993`**, `0` non-tie mismatches) |

All 20 on-device unit & FP64 kernel parity tests (`test_gguf_tokenizer` 12/12, `test_parity` 8/8 across `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q6_K`, `F16`, `F32`) pass on Adreno 740, and the fail-closed memory guard cleanly refuses `--ctx 131072` on `Llama-3.2-3B-Instruct` with a suggested `--ctx` instead of OOMing.

*Note:* On `Llama-3.2-3B-Instruct`, the Adreno OpenCL prefill GEMM (`pp64`) is currently unoptimized (`2.21 tok/s`) compared to the ARM64 NEON `sdot` backend (`19.34 tok/s`); use `--backend cpu` (ARM64 NEON) for fastest prompt processing until tiled/local-memory OpenCL GEMM is added.
## Layout

```text
src/common   CPU topology, thread pool, fp16, logging, memory budget
src/model    GGUF loader, quant formats, tokenizer, model description
src/cpu      NEON sdot kernels and the CPU backend (the numerical reference)
src/opencl   dlopen loader, context, repacking, OpenCL C kernels, GPU backend
src/engine   Backend interface, sampler, chat templates, generation loop
src/server   JSON and HTTP/SSE
tools        fenrir-run, fenrir-bench, fenrir-serve
tests        GGUF/tokenizer/quant tests and FP64 parity tests
```

See [docs/architecture.md](docs/architecture.md) for the design and [CONTRIBUTING.md](CONTRIBUTING.md)
for how to work on it.

## License

[MIT](LICENSE) (c) 2026 Yassin Soliman.
