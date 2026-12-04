# rwkv8-rk3588-npu

[English README](README.md)

面向 **RK3588** 的独立 **RWKV-8 ("Heron" DeepEmbed)** CPU + 三核 NPU 异构推理引擎：板端实测 **51.8–53.7 tokens/s**（`17.2–18.4 ms/token`），常驻内存仅 **376 MB**，DeepEmbed 查表仅 **0.10 ms/token**。

> 当前适配 [`BlinkDL/rwkv-8-pile`](https://huggingface.co/BlinkDL/rwkv-8-pile) 中的 `rwkv-8-pile-rc00-20250508.pth`（12 层，`d_model=768`，`head_size=64`，`vocab=50,304`）。

---

## 核心成绩与演进

在 RK3588 OpenHarmony 开发板（Linux 6.6.86，`librknnrt.so.2.4.1b0`，NPU 1000 MHz，DMC 跑中 1968–2400 MHz，10-token prompt + 100-token decode）上实测：

| 阶段 | 单 token 耗时 | 解码速度 | 关键改动 |
|---|---:|---:|---|
| 初始 M3 基线 | 175.19 ms | 5.71 tok/s | 三核 NPU W8A8 + 稠密 O(N³) WKV7 |
| 第 1 步：WKV7 秩 1 化 | 86.27 ms | 11.59 tok/s | 结合律 O(N²) 秩 1 原地融合 + NEON（`88.97 → 1.39 ms`） |
| 第 2 步：CPU 流式访存 | 46.4 ms | 20.8 tok/s | 行主序流式 LoRA matvec + 消除每步分配（`29.1 → 5.0 ms`） |
| 第 3 步：NPU 调度重构 | 22.4 ms | 41.9 tok/s | futex 线程池 + 每槽预绑 ctx + `R/K/V` 三核并行（`35.1 → 14.9 ms`） |
| **第 4 步：异步重叠** | **17.9 ms** | **51.8 tok/s** *(峰值 53.7)* | **零误差 `R/K/V` NPU 与 CPU LoRA 重叠（藏起 ~3.9 ms）** |

**总提速 9.1 倍**（`5.71 → 51.8 tok/s`，峰值 `53.68 tok/s`）。

> 🎥 **演示** —— 直接在板子自己的 1200×1920 OpenHarmony 屏幕上录制的真实运行视频：
> - **320-token 采样对话演示**（屏幕实测约 47.7 tok/s，自然流畅不复读）：[`docs/media/rwkv8_chat320_sampled_demo.mp4`](docs/media/rwkv8_chat320_sampled_demo.mp4)
> - **300-token 测速录屏**（屏幕实测约 50.8 tok/s）：[`docs/media/rwkv8_rk3588_demo.mp4`](docs/media/rwkv8_rk3588_demo.mp4)（22 秒；录屏本身占用同批核心，因此低于干净基准的 53.2 tok/s）

### 混合精度量化拆解（`.r8rk` 打包文件约 `1.15 GB`）
模型**已针对 RK3588 NPU 做过混合精度量化**：
- **稠密线性层（`123.6 MB`，W8A8）**：`R, K, V, O, FFN_K, FFN_V, Head` 采用 **per-channel 对称 INT8 权重 + per-tensor 对称 INT8 激活**，走 3 核 NPU `RKNN_INT8_MM_INT8_TO_INT32`。
- **DeepEmbed 稀疏表（`927 MB`，FP16 `mmap`）**：`ffn.enn.weight`（`463.6M` 参数）保留 **FP16**，离线重排为 `[vocab_size, n_layer, n_embd]`，每 token 仅顺序读取 **18 KB**（`0.10 ms/token`，`VmRSS 376 MB`）。
- **小权重与递推状态（`21.2 MB`，FP32）**：LayerNorm、GroupNorm、LoRA（`w1/w2, a1/a2, v1/v2, g1/g2`）及 WKV7 `[12, 64, 64]` 状态保留 **FP32**。

### 数值回归验证
- 10 步 prefill logits 对比 PyTorch 黄金基准：**`cosine = 1.0`**（`max_abs = 1.14e-05`）
- 41 步自回归 logits：**`cosine = 0.9999676`**（`0` Top-1 失配）
- 32-token 贪婪生成：**`32/32` 完全一致**（`0` NaN/Inf）
- 同 W8A8 打包文件 320-token 贪婪长序列：板端 NPU 与宿主机精确 `int32` CPU 模拟 **`320/320` 逐字完全一致**
- 730 次逐调用整数/浮点交叉校验：**`0` 失配**

---

## RK3588 关键工程经验

1. **DeepEmbed `[vocab, layer, 768]` `mmap` 布局**：将 12 张 `[50304, 768]` 表转置为 `[50304, 12, 768]`，避免跨表随机跳读引起的 TLB/缺页抖动（`0.10 ms/token`）。
2. **RK3588 NPU MatMul 避坑**：
   - 使用 `RKNN_INT8_MM_INT8_TO_INT32` 配合 `RKNN_MM_LAYOUT_NATIVE`（`(N_sub/32, K/32, 32, 32)`）。
   - `2.4.1b0` 上 `PER_CHANNEL_SYM` 会输出全零，需改用 `PER_LAYER_SYM` 拿原始 `int32` 累加并在 CPU 乘回 per-channel 尺度。
   - 单上下文传 `RKNN_NPU_CORE_0_1_2` 会回退单核；必须创建 **3 个独立 `rknn_matmul_ctx`** 分别绑定 `CORE_0/1/2` 配合常驻 futex 线程池。
   - 初始化时为每个权重槽预绑上下文，消除解码期 `set_io_mem` 开销（省约 `5.2 ms/token`）；将 `R/K/V`（各 `768×768`）合并为单次 3 核并行派发。
3. **零误差 CPU/NPU 异步重叠**：主线程异步 `begin()` 提交 `R/K/V` 后，立即在 CPU 计算无依赖的 LoRA 分支（`w, a, g, v_gate`），再 `end()` 等待围栏并继续 WKV7。

---

## 快速开始

### 1. 获取模型权重（直接下载或自行导出）

- **方式 A（最快）：直接下载预打包的 `rwkv8_rk3588.r8rk`（约 1.15 GB）**，支持 [GitHub Release `v0.1.0`](https://github.com/zhaoyilun/rwkv8-rk3588-npu/releases/tag/v0.1.0) 或 [Hugging Face (`zhaokeqi/rwkv8-rk3588-r8rk`)](https://huggingface.co/zhaokeqi/rwkv8-rk3588-r8rk)：
  ```bash
  mkdir -p ~/.cache/rwkv8
  # 方式 A1：通过 Hugging Face 下载并校验
  pip install huggingface_hub
  huggingface-cli download zhaokeqi/rwkv8-rk3588-r8rk rwkv8_rk3588.r8rk SHA256SUMS --local-dir .
  sha256sum -c SHA256SUMS
  # 方式 A2：从 GitHub Release v0.1.0 下载 rwkv8_rk3588.r8rk 与 SHA256SUMS 后执行 sha256sum -c SHA256SUMS
  # 将 20B_tokenizer.json 放到 ~/.cache/rwkv8/（来自 BlinkDL/RWKV-LM RWKV-v4neo/20B_tokenizer.json）
  ```

- **方式 B：从 PyTorch `.pth` 自行导出 `.r8rk`**：
  ```bash
  pip install torch numpy tokenizers huggingface_hub
  mkdir -p ~/.cache/rwkv8
  huggingface-cli download BlinkDL/rwkv-8-pile rwkv-8-pile-rc00-20250508.pth --local-dir ~/.cache/rwkv8
  # 将 20B_tokenizer.json 放到 ~/.cache/rwkv8/（来自 BlinkDL/RWKV-LM RWKV-v4neo/20B_tokenizer.json）

  python3 export/export_rwkv8.py \
    --pth ~/.cache/rwkv8/rwkv-8-pile-rc00-20250508.pth \
    --out rwkv8_rk3588.r8rk
  ```

### 2. 编译
- **标准 Linux RK3588（Ubuntu / Debian / Armbian）**：
  ```bash
  ./build.sh linux-rk3588
  ```
- **宿主机 CPU 模拟（无需 NPU SDK）**：
  ```bash
  ./build.sh host
  ```
- **OpenHarmony RK3588 交叉编译**：
  ```bash
  CROSS_CXX=/path/to/aarch64-linux-musl-g++ \
  RKNN_SDK_DIR=/path/to/rknpu2_headers_and_libs \
  ./build.sh ohos-cross
  ```

### 3. 运行推理
> 文本封装脚本（`scripts/run_local.py` 与 `scripts/run_ohos_hdc.py`）默认开启自然采样（`--temperature 0.8 --top-p 0.9 --rep-penalty 1.15`；加 `--greedy` 可切回确定性贪心）。底层 C++ 二进制默认 `--temperature 0`（贪心，用于数值回归测试），并支持 `--temperature`、`--top-p`、`--top-k`、`--rep-penalty` 与 `--seed`。

```bash
# Linux RK3588
python3 scripts/run_local.py "The Eiffel tower is in the city of" \
  --pack rwkv8_rk3588.r8rk \
  --tokenizer ~/.cache/rwkv8/20B_tokenizer.json \
  --tokens 32

# OpenHarmony RK3588 (via hdc)
HDC=/path/to/hdc HDC_TARGET=<serial> RWKV8_TOKENIZER=~/.cache/rwkv8/20B_tokenizer.json \
python3 scripts/run_ohos_hdc.py "The Eiffel tower is in the city of" --tokens 32
```

## 开源协议
Apache License 2.0，详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
