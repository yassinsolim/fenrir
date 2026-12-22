# Contributing to Fenrir

Fenrir stays small, boring and dependency-free. Prefer the simplest code that is correct and
fast on the target hardware; delete code instead of keeping it "just in case".

## Build and test

```sh
cmake --preset host-release && cmake --build --preset host-release
ctest --test-dir build-host --output-on-failure
scripts/build-android.sh          # needs NDK r27
scripts/deploy-adb.sh --test      # runs both test binaries on a connected device
```

Both test binaries also cross-compile for Android: `test_parity` is the numerical check of
the Adreno kernels and should be run on the device whenever a kernel or the OpenCL backend
changes. To also check tokenizers against llama.cpp's reference vectors, set
`FENRIR_LLAMA_CPP_VOCAB_DIR` to the `models` directory of a llama.cpp checkout.

## Rules

- C++20, no third-party code, no OpenCL SDK or vendor library at build time.
- Do not raise the Android baseline: keep `-march=armv8.2-a+dotprod+fp16` (Snapdragon 865
  has no `i8mm`). Anything newer needs its own target attribute and a run-time check.
- OpenCL kernels must build for OpenCL 1.2 without `cl_khr_fp16` (fp32 path) as well as with it.
- A kernel or layout change needs a matching case in `tests/test_parity.cpp` against the FP64
  reference. Quantized formats must repack bit-exactly (`tests/test_gguf_tokenizer.cpp`).
- Numerical changes to a backend must keep `fenrir-bench -m MODEL --parity` passing.
- New allocations of model-sized memory go through the memory budget (`src/common/memory.hpp`).
- Keep headers and comments factual; explain why, not what.

## Style

Four-space indent, 120 columns, `snake_case` functions and `PascalCase` types, trailing
underscore for private members. Build with `-DFENRIR_WERROR=ON` before sending changes.

## Pull requests

Describe what changed and how you verified it (tests run, device and model for performance
claims). Performance numbers need the device, model, quantization and the command used.
