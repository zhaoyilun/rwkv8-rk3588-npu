# rwkv8-rk3588-npu

[中文文档](README_CN.md)

A standalone **RWKV-8 ("Heron" DeepEmbed)** CPU + 3-Core NPU heterogeneous inference engine for **RK3588**, achieving **51.8–53.7 tokens/s** (`17.2–18.4 ms/token`) with **376 MB RSS** and **0.10 ms/token** DeepEmbed lookup.

> Targets [`BlinkDL/rwkv-8-pile`](https://huggingface.co/BlinkDL/rwkv-8-pile) (`rwkv-8-pile-rc00-20250508.pth`, 12 layers, `d_model=768`, `head_size=64`, `vocab=50,304`).

---

## Highlights & Measured Performance

Measured on an RK3588 OpenHarmony board (Linux 6.6.86, `librknnrt.so.2.4.1b0`, NPU 1000 MHz, DMC 1968–2400 MHz under load, 10-token prompt + 100-token decode):

| Optimization Stage | Latency / token | Decode Speed | Key Change |
|---|---:|---:|---|
| M3 Baseline | 175.19 ms | 5.71 tok/s | 3-core NPU W8A8 + dense O(N³) WKV7 |
| Step 1: WKV7 Rank-1 | 86.27 ms | 11.59 tok/s | Associative O(N²) rank-1 in-place WKV7 + NEON (`88.97 → 1.39 ms`) |
| Step 2: CPU Streaming | 46.4 ms | 20.8 tok/s | Row-major streaming LoRA matvec + zero per-step alloc (`29.1 → 5.0 ms`) |
| Step 3: NPU Dispatch | 22.4 ms | 41.9 tok/s | Futex thread pool + per-slot pre-bound ctx + concurrent `R/K/V` (`35.1 → 14.9 ms`) |
| **Step 4: Async Overlap** | **17.9 ms** | **51.8 tok/s** *(peak 53.7)* | **Zero-error async `R/K/V` NPU + CPU LoRA overlap (hides ~3.9 ms)** |

**Total speedup: 9.1×** (`5.71 → 51.8 tok/s`, peak `53.68 tok/s`).

> 🎥 **Demos** — real runs screen-captured on the board's own 1200×1920 OpenHarmony display:
> - **Sampled 320-token chat demo** (~47.7 tok/s live on screen, non-repeating): [`docs/media/rwkv8_chat320_sampled_demo.mp4`](docs/media/rwkv8_chat320_sampled_demo.mp4)
> - **300-token benchmark capture** (~50.8 tok/s live on screen): [`docs/media/rwkv8_rk3588_demo.mp4`](docs/media/rwkv8_rk3588_demo.mp4) (22 s; below the clean 53.2 tok/s benchmark because screen capture runs on the same cores)

### Mixed-Precision Quantization Breakdown (`.r8rk` Pack: ~1.15 GB)
The model is quantized for RK3588's NPU hardware:
- **Dense Linear Layers (`123.6 MB`, W8A8)**: `R, K, V, O, FFN_K, FFN_V, Head` are quantized to **per-channel symmetric INT8** weights with **per-tensor symmetric INT8** activations, running `RKNN_INT8_MM_INT8_TO_INT32` on the 3-core NPU.
- **DeepEmbed Table (`927 MB`, FP16 `mmap`)**: `ffn.enn.weight` (`463.6M` params) is kept in **FP16** and transposed to `[vocab_size, n_layer, n_embd]` so each token reads one contiguous **18 KB** slice per step (`0.10 ms/token`, `376 MB` RSS).
- **Small Weights & State (`21.2 MB`, FP32)**: LayerNorm, GroupNorm, LoRA (`w1/w2, a1/a2, v1/v2, g1/g2`), and WKV7 `[12, 64, 64]` recurrence state remain **FP32**.

### Numerical Verification
- 10-step prefill logits vs PyTorch FP32/Fake-W8A8 golden: **`cosine = 1.0`** (`max_abs = 1.14e-05`)
- 41-step autoregressive logits: **`cosine = 0.9999676`** (`0` Top-1 mismatches)
- 32-token greedy continuation: **`32/32` exact match** with M0/M2 reference (`0` NaN/Inf)
- 320-token greedy continuation on the same W8A8 pack: **`320/320` bit-identical** between RK3588 NPU and host exact-int32 CPU simulation
- 730/730 per-call integer & float crosschecks: **`0` mismatches**

---

## Key RK3588 Engineering Insights

1. **DeepEmbed `[vocab, layer, 768]` `mmap` Layout**: Transposing the 12 per-layer `[50304, 768]` tables into `[50304, 12, 768]` eliminates cross-table TLB/page-fault thrashing (`0.10 ms/token`).
2. **RK3588 `rknn_matmul` Pitfalls**:
   - Use `RKNN_INT8_MM_INT8_TO_INT32` with `RKNN_MM_LAYOUT_NATIVE` (`(N_sub/32, K/32, 32, 32)`).
   - `RKNN_QUANT_TYPE_PER_CHANNEL_SYM` outputs zeros on `2.4.1b0` MatMul; use `PER_LAYER_SYM` raw `int32` accumulation and apply per-channel float scales on CPU.
   - Single-context `RKNN_NPU_CORE_0_1_2` falls back to 1 core on MatMul; use **3 independent `rknn_matmul_ctx`** pinned to `CORE_0 / CORE_1 / CORE_2` with a persistent futex thread pool.
   - Pre-bind one context per weight slot at init to eliminate `set_io_mem` overhead (~5.2 ms/token saved).
   - Dispatch `R`, `K`, and `V` (`768×768` each) concurrently onto `CORE_0`, `CORE_1`, `CORE_2` in a single barrier.
3. **Zero-Error CPU/NPU Overlap**: Submit `R/K/V` to the 3-core NPU asynchronously (`begin()`), compute independent CPU LoRA branches (`w, a, g, v_gate`) on the main thread, then `end()` before `kk` normalization and WKV7.

---

## Quickstart

### 1. Download Weights (Pre-packed or Export Yourself)

- **Option A (Fastest): Download pre-packed `rwkv8_rk3588.r8rk` (~1.15 GB)** from [GitHub Release `v0.1.0`](https://github.com/zhaoyilun/rwkv8-rk3588-npu/releases/tag/v0.1.0) or [Hugging Face (`zhaokeqi/rwkv8-rk3588-r8rk`)](https://huggingface.co/zhaokeqi/rwkv8-rk3588-r8rk):
  ```bash
  mkdir -p ~/.cache/rwkv8
  # Option A1: Hugging Face CLI
  pip install huggingface_hub
  huggingface-cli download zhaokeqi/rwkv8-rk3588-r8rk rwkv8_rk3588.r8rk SHA256SUMS --local-dir .
  sha256sum -c SHA256SUMS
  # Option A2: GitHub Release v0.1.0 (download rwkv8_rk3588.r8rk and SHA256SUMS, then run sha256sum -c SHA256SUMS)
  # Also place 20B_tokenizer.json in ~/.cache/rwkv8/ (from BlinkDL/RWKV-LM RWKV-v4neo/20B_tokenizer.json)
  ```

- **Option B: Export `.r8rk` yourself from PyTorch `.pth`**:
  ```bash
  pip install torch numpy tokenizers huggingface_hub
  mkdir -p ~/.cache/rwkv8
  huggingface-cli download BlinkDL/rwkv-8-pile rwkv-8-pile-rc00-20250508.pth --local-dir ~/.cache/rwkv8
  # Also place 20B_tokenizer.json in ~/.cache/rwkv8/ (from BlinkDL/RWKV-LM RWKV-v4neo/20B_tokenizer.json)

  python3 export/export_rwkv8.py \
    --pth ~/.cache/rwkv8/rwkv-8-pile-rc00-20250508.pth \
    --out rwkv8_rk3588.r8rk
  ```

### 2. Build

- **Native Linux RK3588 (Ubuntu / Debian / Armbian)**:
  ```bash
  # Ensure rknn_matmul_api.h and librknnrt.so are in /usr/include & /usr/lib (or set RKNN_INC / RKNN_LIB)
  ./build.sh linux-rk3588
  ```
- **Host CPU Simulation (x86_64 / ARM64, no NPU SDK needed)**:
  ```bash
  ./build.sh host
  ```
- **OpenHarmony RK3588 Cross-Compile**:
  ```bash
  CROSS_CXX=/path/to/aarch64-linux-musl-g++ \
  RKNN_SDK_DIR=/path/to/rknpu2_headers_and_libs \
  ./build.sh ohos-cross
  ```

### 3. Run Inference
> The Python wrappers (`scripts/run_local.py` and `scripts/run_ohos_hdc.py`) default to natural sampling (`--temperature 0.8 --top-p 0.9 --rep-penalty 1.15`; pass `--greedy` for deterministic greedy decoding). The underlying C++ binary defaults to `--temperature 0` (greedy) for deterministic verification and supports `--temperature`, `--top-p`, `--top-k`, `--rep-penalty`, and `--seed`.

- **On Linux RK3588**:
  ```bash
  python3 scripts/run_local.py "The Eiffel tower is in the city of" \
    --pack rwkv8_rk3588.r8rk \
    --tokenizer ~/.cache/rwkv8/20B_tokenizer.json \
    --tokens 32
  ```
- **On Host (CPU sim)**:
  ```bash
  python3 scripts/run_local.py "The Eiffel tower is in the city of" \
    --binary ./build/rwkv8_host --backend sim \
    --pack rwkv8_rk3588.r8rk \
    --tokenizer ~/.cache/rwkv8/20B_tokenizer.json \
    --tokens 32
  ```
- **On OpenHarmony RK3588 (via `hdc`)**:
  ```bash
  HDC=/path/to/hdc HDC_TARGET=<serial> RWKV8_TOKENIZER=~/.cache/rwkv8/20B_tokenizer.json \
  python3 scripts/run_ohos_hdc.py "The Eiffel tower is in the city of" --tokens 32
  ```

---

## Scope & Limitations
- Currently targets the early preview English Pile checkpoint `rwkv-8-pile-rc00-20250508.pth` (`vocab=50,304`).
- The C++ binary defaults to deterministic greedy decoding (`--temperature 0`) for regression checks and exposes `--temperature`, `--top-p`, `--top-k`, `--rep-penalty`, and `--seed` (enabled by default in the Python runner scripts to avoid greedy repetition on base models).
- Ready to adapt to official RWKV-8 World checkpoints once released.

## License
Apache License 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
