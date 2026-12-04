# Community Submission Drafts (RWKV Community)

> **Status（2026-12-04）：**
> - **Discord `#showcase` — 待凭据（未发）。** 手上没有 Discord bot token / webhook，通道确定后再发。
> - **`RWKV-Vibe/Awesome-RWKV` PR — 已提交**（仓库名已核实存在，列表是表格格式，不是 bullet list）。
> - **`BlinkDL/RWKV-LM` — 走 Discussion，暂不动。**
> - **中文技术投稿 — 待发（用户自投）。**

- **Repo:** https://github.com/zhaoyilun/rwkv8-rk3588-npu
- **Demo recording** (on-device, RK3588 OpenHarmony screen capture, 22 s, 368 KB):
  - repo file: [`docs/media/rwkv8_rk3588_demo.mp4`](docs/media/rwkv8_rk3588_demo.mp4)
  - direct download: https://raw.githubusercontent.com/zhaoyilun/rwkv8-rk3588-npu/main/docs/media/rwkv8_rk3588_demo.mp4
- **Numbers source:** `experiments/rwkv8_rk3588/m3_npu/results/final_step4_acceptance.md` — three consecutive 100-token board runs: `51.76 / 50.28 / 53.68 tok/s` (`17.87 / 18.41 / 17.18 ms`), `VmRSS 375.6–376.1 MB`.

---

## 1. RWKV Official Discord — `#showcase` (English, copy-paste)

**First message (headline + body):**

```
RWKV-8 ("Heron" DeepEmbed) on RK3588, on the 3-core NPU: 51.8-53.7 tok/s, 376 MB RSS, 0.10 ms/token DeepEmbed lookup

Hi everyone! I built a standalone C++17 + RKNPU2 inference engine for RWKV-8 ("Heron")
on an RK3588 board (rwkv-8-pile-rc00-20250508.pth, 12L / 768d / 50K vocab), because
llama.cpp and rknn-llm don't have RWKV-8 support yet.

GitHub: https://github.com/zhaoyilun/rwkv8-rk3588-npu

Highlights (real board measurements, librknnrt 2.4.1b0, NPU 1000 MHz):
• Decode speed: 51.8-53.7 tok/s (17.2-18.4 ms/token), up from 5.71 tok/s — 9.1x speedup
• Memory: 376 MB VmRSS (123.6 MB W8A8 dense on the 3 NPU cores + 927 MB FP16 DeepEmbed mmap + 21.2 MB FP32 LoRA/state)
• DeepEmbed lookup: 0.10 ms/token (transposed [vocab, n_layer, 768] layout, one contiguous 18 KB slice per token)
• Numerics: 10-step prefill cosine = 1.0, 41-step cosine = 0.9999676, 32/32 exact greedy match vs the PyTorch reference

What actually made it fast on RK3588:
1. WKV7 rank-1 associative fusion (88.97 -> 1.39 ms): replaced the dense 64x64x64 matmul with an O(N^2) rank-1 update + NEON.
2. rknn_matmul tricks (35.1 -> 14.9 ms): INT8xINT8->INT32 with NATIVE layout, and 3 separate contexts pinned to CORE_0/1/2 (a single CORE_0_1_2 context silently falls back to 1 core for MatMul), per-slot pre-bound contexts, concurrent R/K/V dispatch.
3. Zero-error CPU/NPU overlap (~3.9 ms hidden): begin() submits R/K/V asynchronously, the main thread runs the independent w/a/g/v_gate LoRA branches, then end() fences before kk-normalisation and WKV7.

Feedback and PRs very welcome — especially runs on other Linux RK3588 boards (Orange Pi 5 / Rock 5B)
and help adapting it to the RWKV-8 World checkpoints when they land.
```

**Second message (attach the video here):**

```
Attached: real 300-token run on the board (22 s, captured on the device's own 1200x1920
OpenHarmony display). The tok/s shown on screen (~50.8) is lower than the clean benchmark
(53.2) because the screen capture runs on the same cores.
```

---

## 2. GitHub Pull Requests

### 2a. `RWKV-Vibe/Awesome-RWKV` — add one list entry

Where: the RK3588 / edge-device section (or "Inference Engines · C/C++").

```markdown
- [rwkv8-rk3588-npu](https://github.com/zhaoyilun/rwkv8-rk3588-npu) - Standalone C++17 + 3-core RKNPU2 inference engine for RWKV-8 ("Heron" DeepEmbed) on Rockchip RK3588 (51.8-53.7 tok/s, 376 MB RSS, 0.10 ms/token DeepEmbed lookup).
```

PR title: `Add rwkv8-rk3588-npu (RWKV-8 3-core NPU engine for RK3588)`

PR body:

```markdown
Adds `rwkv8-rk3588-npu`: a standalone CPU + 3-core NPU inference engine for RWKV-8
("Heron" DeepEmbed) on Rockchip RK3588.

- Runs `rwkv-8-pile-rc00-20250508` at **51.8-53.7 tok/s** (`17.2-18.4 ms/token`) with **376 MB VmRSS**
  measured over three consecutive 100-token board runs (`librknnrt 2.4.1b0`, NPU 1000 MHz).
- W8A8 (`RKNN_INT8_MM_INT8_TO_INT32`, `NATIVE` layout) on three independent NPU contexts + FP16 `mmap`
  `[vocab, layer, dim]` DeepEmbed (`0.10 ms/token`) + O(N^2) NEON WKV7 + async CPU/NPU overlap.
- Numerically verified against a PyTorch reference: `cosine = 1.0` over 10 prefill steps,
  `0.9999676` over 41 steps, `32/32` exact greedy match, no NaN/Inf.
- Apache-2.0. Model weights and the tokenizer are not bundled; RKNPU2 runtime is not redistributed.
```

### 2b. `BlinkDL/RWKV-LM` — community/ports reference

Where: a `Community Ports` / `Ports and Implementations` style section if the repo keeps one (if not, this is better as a Discussion than a PR — do not force a code PR that only edits the README).

PR title: `Add community port: RWKV-8 (Heron DeepEmbed) on Rockchip RK3588 NPU`

PR body:

```markdown
Adds a community implementation link for RWKV-8 ("Heron" DeepEmbed) running on Rockchip RK3588
edge SoCs, in case it is useful to others porting the RC00 checkpoint to NPUs:

https://github.com/zhaoyilun/rwkv8-rk3588-npu

- Targets `rwkv-8-pile-rc00-20250508` (12L, d_model 768, head_size 64, vocab 50,304).
- 51.8-53.7 tok/s decode on RK3588 with a 3-core NPU W8A8 path, 376 MB VmRSS; the 927 MB
  DeepEmbed table stays FP16 in an mmap'd `[vocab, n_layer, dim]` layout (0.10 ms/token).
- Verified against a PyTorch FP32 / fake-W8A8 reference: cosine 1.0 on 10 prefill steps,
  0.9999676 over 41 steps, 32/32 greedy match.
- Apache-2.0; no weights or Rockchip runtime redistributed.
```

---

## 3. 中文技术投稿全文（知乎 / RWKV 中文社区 / 公众号，可直接发）

**标题：** 从 5.71 到 53.68 tok/s：手写 RK3588 三核 NPU 引擎跑通 RWKV-8 DeepEmbed，已开源

**正文：**

RWKV-8（"Heron"）出来后，我在一块 RK3588 开发板上从零写了一个独立的 C++17 + RKNPU2 推理引擎，现在开源了：

**https://github.com/zhaoyilun/rwkv8-rk3588-npu**

板端实测（librknnrt 2.4.1b0，NPU 1000 MHz，连续三次 100-token 解码）：

| 项目 | 结果 |
|---|---|
| 解码速度 | **51.76 / 50.28 / 53.68 tok/s**（17.87 / 18.41 / 17.18 ms/token） |
| 常驻内存 | **375.6–376.1 MB** VmRSS |
| DeepEmbed 查表 | **0.10 ms/token** |
| 数值 | 10 步 prefill cosine = 1.0；41 步 = 0.9999676；32/32 贪婪一致；无 NaN/Inf |

> 为什么 RWKV-8 天生适合 RK3588：8 GB 内存够大、LPDDR 带宽却只有 ~25 GB/s。RWKV-8 的 DeepEmbed 把 927 MB 的知识表放在 mmap 里，每个 token 只顺序读连续的 18 KB；配上线性 RNN 状态，正好避开带宽墙。

**四刀硬核优化（每刀都有实测）：**

1. **WKV7 秩 1 结合律**：把 dense 的 64×64×64 matmul 换成 O(N²) 的秩 1 原地更新 + NEON，`88.97 → 1.39 ms`。
2. **流式 matvec 拆带宽墙**：行主序流式 LoRA、逐步零分配，`29.1 → 5.0 ms`。
3. **RK3588 NPU 的四个坑**：`rknn_matmul` 要用 `INT8×INT8→INT32` + `NATIVE` 布局；`PER_CHANNEL_SYM` 在 2.4.1b0 的 MatMul 上直接吐零，得用 `PER_LAYER_SYM` 拿 int32 在 CPU 上乘每通道 scale；单 ctx 的 `CORE_0_1_2` 会悄悄退化成单核，必须三个独立 ctx 分别绑 `CORE_0/1/2`；权重槽的 ctx 要在初始化时预绑，省掉每步 `set_io_mem`。合起来 `35.1 → 14.9 ms`。
4. **CPU/NPU 零误差异步重叠**：把 R/K/V 拆成 `begin()`（量化+提交，立刻返回）和 `end()`（fence+反量化），中间主线程算互不依赖的 w/a/g/v_gate 四支 LoRA，藏掉约 3.9 ms。算术顺序没变，logits 与上一版逐位一致。

最终：`175.19 → 17.87 ms/token`，**9.1 倍**。

**开源与后续：** 仓库里没有放权重和 Rockchip 运行时（按许可证要求，使用者自行获取），代码 Apache-2.0。下一步想适配官方的 RWKV-8 World 权重，以及想要更多 Linux RK3588 板子（Orange Pi 5 / Rock 5B）的实测数据 —— 欢迎提 issue / PR。

（含一段板端实拍的 22 秒演示：https://raw.githubusercontent.com/zhaoyilun/rwkv8-rk3588-npu/main/docs/media/rwkv8_rk3588_demo.mp4 ）
