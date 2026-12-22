# Fenrir

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-informational)
![Platforms](https://img.shields.io/badge/platforms-Android%20ARM64%20%7C%20macOS%20%7C%20Linux-lightgrey)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

Fenrir is a small LLM inference engine for Qualcomm Snapdragon handhelds and phones. It runs
Llama, SmolLM2 and Qwen2.5 GGUF files on the **Adreno GPU through OpenCL** and falls back to
an **ARM64 NEON `sdot` CPU backend** that doubles as the numerical reference. The CPU backend
also runs **Muse Glimmer 1.5** (30B, sub-4-bit K-quant / IQ GGUFs) memory-mapped on a 16 GB
handheld.

- **Zero dependencies.** Plain C++20, POSIX and CMake. OpenCL is loaded at run time with
  `dlopen("/vendor/lib64/libOpenCL.so")`, so building needs no OpenCL SDK and no vendor library.
- **Adreno-first weights.** Q4_0 (and every other supported type) is repacked at load into a
  block-major, row-minor layout so a 64-lane wave issues fully coalesced 128-bit reads.
  Weights are sharded below `CL_DEVICE_MAX_MEM_ALLOC_SIZE` (1 GiB on Adreno 740).
- **Real GGUFs.** GGUF v2/v3, zero-copy `mmap`, `llama`, `qwen2` and `muse-glimmer`
  architectures, tensor types `Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q4_K Q5_K Q6_K IQ3_XXS IQ3_S IQ2_S F16 F32`
  (bit-exact with ggml's decoders, NEON and portable dot products), SentencePiece and byte-level
  BPE tokenizers (including the GPT-4o / `inkling2` pre-tokenizer) that match llama.cpp.
- **Three binaries.** `fenrir-run` (one-shot CLI and an interactive terminal chat),
  `fenrir-bench` (roofline, pp/tg, parity and perplexity gates) and `fenrir-serve`
  (OpenAI-compatible HTTP + SSE with load-on-demand, idle unload and a built-in offline chat UI).
- **Standalone on the device.** `scripts/install-termux.sh` builds and installs everything inside
  Termux, so a handheld runs Fenrir with no computer attached.
- **Fail-closed memory.** Before allocating, Fenrir compares weights + KV cache against
  `MemAvailable` (minus 1 GiB) and refuses with a suggested `--ctx` instead of taking the
  device down. CPU weights stay in the GGUF mapping, so only their working set has to fit; layers
  that do not fit the page cache stream from storage.
- **Agent-ready server.** `fenrir-serve` speaks OpenAI tools (`tools`, `tool_choice`, native
  `tool_calls`), `reasoning_content` and `reasoning_effort`, streamed or not, for OMP and Pi.
- **35B MoE on 16 GB.** `.basalt` packs of Qwen4-35B-A3B (40 layers of Gated DeltaNet and
  query-sparse attention, 256 experts, top-8) run on the CPU with the 2.4 GiB of dense weights
  resident and the sub-4-bit STQ-PAIR1 experts streamed from UFS through a bounded LRU cache.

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

### Termux on the device (standalone)

Inside [Termux](https://termux.dev) on the handheld itself:

```sh
pkg install git
git clone https://github.com/yassinsolim/fenrir && cd fenrir
scripts/install-termux.sh          # pkg install clang cmake ninja, native build, install to $PREFIX/bin
fenrir-run -m ~/models/Llama-3.2-3B-Instruct-Q4_0.gguf --chat
```

To skip the on-device build, copy binaries made by `scripts/build-android.sh` to the device and
install them with `scripts/install-termux.sh --binary-dir DIR` (they are copied into `$PREFIX`, so
a directory on `/sdcard` works even though shared storage is mounted `noexec`). Other options:
`--prefix`, `--build-dir`, `--jobs`, `--no-deps`.

The installer puts small launchers for `fenrir-run`, `fenrir-bench` and `fenrir-serve` on
`$PREFIX/bin` that add `/vendor/lib64` to `LD_LIBRARY_PATH`, so the Adreno OpenCL driver can load
its own libraries from Termux; the binaries live in `$PREFIX/libexec/fenrir`. Termux's libc++ is
shared-only, so for the static libc++ link the installer uses `ndk-multilib` when needed. Run
`termux-wake-lock` before a long `fenrir-serve` session so Android does not suspend it.

## Tools

```text
fenrir-run   -m model.gguf --chat                # interactive chat (also: no -p, or -I)
fenrir-run   -m model.gguf -p "prompt" -n 64 --temp 0 --backend opencl|cpu --ctx 4096
fenrir-bench                         # CPU and Adreno bandwidth + Q4_0 GEMV roofline with FP64 parity
fenrir-bench -m model.gguf           # pp / tg tokens per second and effective GB/s, all backends
fenrir-bench -m model.gguf --parity  # OpenCL vs CPU logit gate (exit status 0 = pass)
fenrir-bench -m model.gguf --perplexity text.txt -c 512 --chunks 8
fenrir-serve -m model.gguf --port 8080 --sleep-idle-seconds 300
fenrir-run   -m model.basalt --chat --expert-cache-mb 4096   # Qwen4-35B-A3B .basalt pack
fenrir-run   -m Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf --chat --reasoning-effort low
```

`--ctx` defaults to 4096; `--ctx 0` means the trained context capped at 4096. A 131,072-token
Llama 3.2 context would need ~15 GB of KV cache, so Fenrir never allocates it implicitly.

### Qwen4-35B-A3B `.basalt` packs

Every tool accepts a `.basalt` pack (detected by its `BASALTMF` magic) in place of a GGUF file.
The pack runs on the CPU engine in `src/basalt`:

- The `dense`, `dense_i8`, `hc_fp8` and `head_i8` sections (~2.4 GiB) load into RAM after the
  memory check; the Q8_0 token embedding and the 11.5 GiB IQ4_NL per-layer n-gram table stay on
  storage and are read row by row (16 n-gram rows per token, read while layer 0 runs).
- Routed experts (~1.0-1.3 MB STQ-PAIR1 blobs, 1.5-4.0 bits per weight) are read with unbuffered
  `pread()` into a fixed slab of LRU slots. `--expert-cache-mb N` sets the slab; without it the
  slab is `MemAvailable` minus the resident bytes minus 1.5 GiB, clamped to [256 MiB, all experts].
  `/stats` in the chat, `fenrir-bench -m model.basalt` and the run summary report the hit rate and
  the MiB streamed.
- The recurrent state (Gated DeltaNet and the n-gram conv history) cannot be rewound: a prompt
  that leaves the previous one replays the shared prefix from position 0, so repeated, edited
  and cleared conversations give the same tokens as a fresh process.
- STQ-PAIR1, Hadamard, INT8 (`sdot`), FP8 E4M3 and BF16 kernels have NEON and portable
  versions checked against FP64 and each other in `test_stq`; the Adreno OpenCL STQ-PAIR1
  kernels (`stq_fwht128_f32`, `gemv_stq_pair1_f32`) are checked against FP64 in `test_parity`.

### Muse Glimmer 1.5 (`muse-glimmer` GGUF)

`Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` (13 GB: `Q4_K` embedding, output and attention, `Q5_K`,
`IQ3_XXS` attention gates, `IQ3_S` and `IQ2_S` feed-forward) runs on the CPU backend; with
`--backend opencl` (the Android default) Fenrir logs why and falls back to the CPU.

- **Forward pass** (as llama.cpp's `muse-glimmer` graph): RMS-normalized embeddings, per-head
  Q/K RMSNorm, RoPE on the 39 sliding-window layers only (`[T,T,T,F] x 13`, window 2048), a
  sigmoid gate on the attention output (`sigmoid(attn_gate @ x) * attn`), RMSNorm (eps `1e-8`)
  after attention and after the SwiGLU FFN, and logits scaled by `logit_scale` then capped with
  `20 * tanh(x / 20)`. Sliding-window layers keep a ring of `2048 + batch` positions instead of
  the full context, so their KV cache stays small at any `--ctx`.
- **Memory on a 16 GB handheld.** Weights are never copied: they are read from the GGUF mapping
  (no `MAP_POPULATE`). The memory check counts the KV cache, scratch and a 1 GiB weight working
  set against `MemAvailable`, so the 13 GB file loads with ~12 GB available while an oversized
  `--ctx` is still refused. When the weights exceed what is left for the page cache, the first
  layers stay cached and the rest stream from storage every token: each is prefetched
  (`MADV_WILLNEED`) one layer ahead and dropped (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`) once
  computed, so the cache never thrashes and the OOM killer is never involved.
- **Chat format.** The GGUF's template (`<|start|>role<|message|>...<|eot|>`, `to=self`
  reasoning, `to=commentary`, `to=user`, `to=<tool>` with `<atem:function_calls>`, `Reasoning
  strength: 8|32|256|512` for `low|medium|high|xhigh`) is rendered byte for byte without a Jinja
  engine; generation stops at `<|eot|>` / `<|end_of_text|>` and continues across `<|eom|>`.

Checked against llama.cpp on the same file: identical tokenization, bit-identical dequantization
of every tensor type, and final logits with cosine `0.9994` (same top-1). On an Apple M5 host
(4 CPU threads) it prefills and decodes at about 2.5 tok/s and answers "The capital of France
is" with "Paris".

### Interactive chat

`fenrir-run -m model.gguf --chat` (or any `fenrir-run` without `-p`/`-f`, or with `-I`) opens a
terminal chat that works in Termux and over `adb shell -t`. With `-p`, `fenrir-run` stays the
one-shot generator it always was; `-I -p TEXT` starts the chat with `TEXT` as the first message.

- A header with the model summary, backend, context length, chat template, sampling settings and,
  for models with a reasoning control, the reasoning effort.
- Replies stream token by token, followed by a status line: prefill and decode tokens per second,
  prompt tokens reused from the KV cache, a KV cache bar (`[###---------] 1342/4096`) and the
  elapsed time. Ctrl+C stops a reply; the conversation keeps its KV cache between turns.
- Reasoning (Muse Glimmer `to=self` messages, Qwen `<think>` blocks) streams dimmed before the
  answer; earlier replies keep it in `/save` files but leave it out of the next prompt. With
  `--chat -p`, the answer goes to stdout and the reasoning to stderr.
- When the conversation outgrows the context, the oldest messages are dropped to make room, or
  `/compact` replaces them with a summary.
- End a line with `\` to continue the message on the next line.

| Command | Effect |
| --- | --- |
| `/help` | list the commands |
| `/clear` | forget the conversation and reset the KV cache |
| `/system [TEXT\|-]` | show, set or (with `-`) remove the system prompt |
| `/reasoning [LEVEL]` | show or set the reasoning effort (`low`, `medium`, `high`, `xhigh`; also `--reasoning-effort`) |
| `/temp [T]` | show or set the temperature (0 = greedy) |
| `/max-tokens [N]` | show or set the reply limit (default 1024, or `-n`; 0 = until the context is full, the default for reasoning models) |
| `/compact` | replace the conversation with a summary the model writes (at low reasoning effort) |
| `/save PATH` | write the conversation, with reasoning, as OpenAI-style JSON messages |
| `/load PATH` | continue a conversation from a `/save` file or a bare messages array |
| `/stats` | session prefill/decode throughput, effective bandwidth, KV cache, backend memory, template and reasoning settings |
| `/quit` | exit (also `/exit`, Ctrl+D, or Ctrl+C twice at the prompt) |

Color turns off with `--no-color`, a non-empty `NO_COLOR`, `TERM=dumb`, or when stdout is not a
terminal; piped input is echoed so scripted transcripts stay readable.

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
| `/` | GET | built-in chat UI (one self-contained HTML page) |
| `/health` | GET | `{"status":"ok","loaded":bool,...}` |
| `/v1/models` | GET | model id, `context_length`, load status |
| `/v1/chat/completions` | POST | `stream`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `max_tokens` / `max_completion_tokens`, `stream_options.include_usage`; string or `[{type:"text"}]` content; `tools`, `tool_choice`, `reasoning_effort` (or `reasoning.effort`); `tool` messages and assistant `tool_calls` / `reasoning_content` in the history |
| `/models/load` | POST | load the model now instead of on the first chat request |
| `/models/unload` | POST | free the model now |

The model loads on the first chat request (or `POST /models/load`) and unloads after
`--sleep-idle-seconds` of inactivity. Prompt prefixes shared with the previous request are
reused from the KV cache, and a client that disconnects cancels the request, even mid-prefill.

**Tools and reasoning.** Tool definitions are rendered in each model family's own format
(Muse Glimmer `<atem:function_calls>`, Qwen2.5 / ChatML `<tool_call>` JSON, Qwen 3.5
`<tool_call><function=...>`), and the reply is parsed as it streams:

- reasoning (`to=self` messages, `<think>` blocks) goes to `message.reasoning_content` /
  `delta.reasoning_content`, never into `content`;
- tool calls become OpenAI `tool_calls` (`call_...` ids, JSON `arguments` typed by the tool's
  schema), sent as one streamed delta per call, with `finish_reason: "tool_calls"`;
- `tool_choice: "none"` hides the tools, a `{"type": "function", ...}` choice offers only that one;
  `"required"` is rejected with a 400 (generation cannot be forced to emit a call);
- `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) sets Muse Glimmer's reasoning strength;
  `--reasoning-effort` sets the default for requests without one.

To use a phone or handheld as an OMP backend:

```sh
scripts/deploy-adb.sh -m Llama-3.2-3B-Instruct-Q4_0.gguf --serve   # includes adb forward tcp:8080 tcp:8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":16}'
```

Then point an OpenAI-compatible provider at `http://127.0.0.1:8080/v1`; the `model` field is
optional.

### Built-in web UI

`fenrir-serve -m model.gguf` serves a chat page at `http://127.0.0.1:8080/`. It is one HTML page
compiled into the binary (inline CSS and JavaScript, no CDNs, fonts or images), so it works fully
offline in any browser on the device: dark, touch-sized, and laid out for the AYN Thor's 6" top
and 3.92" bottom AMOLED screens as well as desktop browsers.

- Streaming replies over SSE with Markdown rendering (headings, lists, tables, quotes, links) and
  code blocks with a Copy button; a Stop button cancels generation on the server.
- A status pill with the model id, backend, context length and loaded/unloaded state, and a
  **Load / Unload** button (`POST /models/load`, `POST /models/unload`) that warms the model up
  ahead of the first message or frees its memory immediately.
- Per-reply badges with prefill and decode tokens per second, generated and cached tokens and the
  elapsed time, taken from the server's `timings`.
- A settings drawer for the system prompt, temperature, top-p and max tokens, plus Clear chat.
  Settings and the conversation are kept in the browser's local storage.

Open it from a computer with `adb forward tcp:8080 tcp:8080` (which `scripts/deploy-adb.sh
--serve` sets up). To reach it from another device on the network, start the server with
`--host 0.0.0.0`; there is no authentication, so only do that on a network you trust.

### Pairing with Sledge

[Sledge](https://github.com/yassinsolim/sledge), the on-device game optimization agent, talks to
`http://127.0.0.1:8080/v1/chat/completions` by default, the same port `fenrir-serve` listens on.
Run both in Termux, one per session:

```sh
fenrir-serve -m ~/models/Qwen2.5-3B-Instruct-Q4_0.gguf --port 8080   # session 1
sledge chat                                                           # session 2
```

Sledge's dashboard (`sledge serve`, port 8787) can sit on the Thor's bottom screen while Fenrir's
chat UI or the game uses the top one. Fenrir loads the model on Sledge's first request and unloads
it after `--sleep-idle-seconds`, so the memory goes back to the game when the agent is idle.

## Measured on AYN Thor Max (Snapdragon 8 Gen 2 / Adreno 740, Android 13)

| Model (Q4_0) | Backend | Prefill | Decode | Effective BW | Parity / Perplexity |
| --- | --- | ---: | ---: | ---: | --- |
| `SmolLM2-135M-Instruct` | **ARM64 NEON `sdot`** (`-t 4`) | **367.25 tok/s** (`pp256`) | **236.14 tok/s** (`tg128`) | `21.24 GB/s` | PPL `8.7661` (CPU) vs `llama.cpp` `8.7667` |
| `SmolLM2-135M-Instruct` | **Adreno 740 OpenCL** | **565–604 tok/s** (42-tok chat) | `65.32 tok/s` (`tg128`) | `6.24 GB/s` | PPL **`8.7652`** vs `llama.cpp` `8.7918`; parity PASS (`78/80`, worst cos `0.9951`) |
| `Llama-3.2-3B-Instruct` | **ARM64 NEON `sdot`** (`-t 4`) | `19.34 tok/s` (`pp64`) | **12.68 tok/s** (`tg32`) | `24.27 GB/s` | Reference backend |
| `Llama-3.2-3B-Instruct` | **Adreno 740 OpenCL** | **33.02 tok/s** (`pp256`) / `32.74` (`pp64`) | `12.48 tok/s` (`tg64`) | `24.62 GB/s` | Parity PASS (**`81/81`**, `100.0%`, worst cos **`0.9994`**, `0` mismatches) |
| `Qwen4-35B-A3B-STQ-2.750bpw` (`.basalt`, 25.6 GiB) | **ARM64 NEON + LRU UFS Stream** (`-t 4`, `2.3 GiB` resident + auto `9.0 GiB` LRU cache) | **6.80 tok/s** (`pp32`) | **3.16–3.30 tok/s** (`tg32`) | `8.74 GB/s` (`95.5%` cache hit, `15.2 MiB/tok` UFS) | `1.12 s` load, zero swap/OOM |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS` (30B dense, 12.2 GiB) | **ARM64 NEON `sdot` + UFS Layer Stream** (`-t 4`, `47/52` cached + `5` streamed) | **0.78 tok/s** (`pp32`, matches `llama.cpp`) | `0.47 tok/s` (`tg16`) | `5.78 GB/s` | `0.40 s` load, `cos 0.9999996` vs FP64 (SWA + QK-norm + gate + softcap) |

All **55** on-device unit & FP64 kernel parity tests (`test_gguf_tokenizer` 17/17, `test_parity` 14/14 including `Q4_K`/`Q5_K`/`IQ3_XXS`/`IQ3_S`/`IQ2_S`, synthetic `muse-glimmer`, and Adreno 740 OpenCL `STQ-PAIR1`, `test_stq` 18/18, and `test_chat` 6/6) pass on the AYN Thor Max.
Roofline (`fenrir-bench` on AYN Thor Max): raw read `47.5 GB/s`, `Q4_0` GEMV `28.0 GB/s` (CPU) / `23.0 GB/s` (Adreno), tiled `Q4_0` GEMM **`197.5 GFLOP/s`** (Adreno, `cos=1.000000`), `STQ-PAIR1` GEMV (`512×2048` r40) `7.27 Gweights/s` (`0.144 ms`, `cos=1.000000`, NEON).
## Layout

```text
src/common   CPU topology, thread pool, fp16, logging, memory budget
src/model    GGUF loader, quant formats, tokenizer, model description
src/cpu      NEON sdot kernels and the CPU backend (the numerical reference)
src/opencl   dlopen loader, context, repacking, OpenCL C kernels, GPU backend
src/basalt   .basalt reader, STQ-PAIR1 kernels, expert cache, Qwen4-35B-A3B engine
src/engine   Backend interface, sampler, chat templates, generation loop
src/server   JSON, HTTP/SSE, OpenAI request parsing and the embedded chat UI
tools        fenrir-run, fenrir-bench, fenrir-serve
tests        GGUF/tokenizer/quant tests, FP64 parity tests, chat template/parser tests,
             STQ/expert-cache/engine tests
```

See [docs/architecture.md](docs/architecture.md) for the design and [CONTRIBUTING.md](CONTRIBUTING.md)
for how to work on it.

## License

[MIT](LICENSE) (c) 2026 Yassin Soliman.
