# Community Submission Drafts (RWKV Community)

## 1. RWKV Official Discord (`#showcase`) — English Post

> **Title / Headline:**
> **First RWKV-8 ("Heron" DeepEmbed) 3-Core NPU Engine on RK3588: 51.8–53.7 tok/s, 376 MB RSS, 0.10 ms DeepEmbed lookup**

Hi everyone! Sharing a standalone C++17 + RKNPU2 inference engine built from scratch for **RWKV-8 ("Heron")** on **RK3588** (`rwkv-8-pile-rc00-20250508.pth`, 12L / 768D / 50K vocab), since neither `llama.cpp` nor `rknn-llm` supports RWKV-8 yet.

**[Attach 10-second terminal GIF here]**
**GitHub:** `<YOUR_GITHUB_REPO_URL>`

### Highlights (Real Board Measurements)
- **Decode speed:** **51.8–53.7 tok/s** (`17.2–18.4 ms/token`, up from `5.71 tok/s` — **9.1× speedup**)
- **Memory footprint:** **376 MB VmRSS** (`123.6 MB` W8A8 dense weights on 3-core NPU + `927 MB` FP16 DeepEmbed `mmap` + `21.2 MB` FP32 LoRA/state)
- **DeepEmbed lookup:** **0.10 ms/token** (transposed `[vocab, n_layer, 768]` layout so each token reads a single contiguous 18 KB slice)
- **Numerical verification:** 10-step prefill `cosine = 1.0`, 41-step `cosine = 0.9999676`, `32/32` exact greedy match vs PyTorch reference.

### Key RK3588 Optimizations
1. **WKV7 Rank-1 Associative Fusion (`88.97 → 1.39 ms`)**: Replaced dense 64×64×64 matmul with O(N²) rank-1 update + NEON.
2. **RK3588 NPU `rknn_matmul` Tricks (`35.1 → 14.9 ms`)**: `INT8×INT8→INT32` with `NATIVE` layout, 3 separate `ctx` pinned to `CORE_0/1/2` (avoiding single-ctx `CORE_0_1_2` fallback), pre-bound per-slot contexts, and concurrent `R/K/V` dispatch.
3. **Zero-Error Async Overlap (`~3.9 ms` hidden)**: Submit `R/K/V` to the 3-core NPU asynchronously while the CPU computes independent `w/a/g/v_gate` LoRA branches.

Feedback and PRs welcome — especially for testing on Linux RK3588 boards (Orange Pi 5 / Rock 5B) and preparing for upcoming RWKV-8 World checkpoints!

---

## 2. GitHub PRs (`RWKV-Vibe/Awesome-RWKV` & `BlinkDL/RWKV-LM`)

### One-line entry
```markdown
- [rwkv8-rk3588-npu](<YOUR_GITHUB_REPO_URL>) - Standalone C++17 + 3-core RKNPU2 inference engine for RWKV-8 ("Heron" DeepEmbed) on RK3588 (51–53 tok/s, 376 MB RSS, 0.10 ms DeepEmbed lookup).
```

### PR Description
```markdown
Add `rwkv8-rk3588-npu`: a standalone CPU + 3-core NPU inference engine for RWKV-8 ("Heron" DeepEmbed) on Rockchip RK3588.

- Runs `rwkv-8-pile-rc00-20250508` at **51.8–53.7 tok/s** (`17.2–18.4 ms/token`) with **376 MB VmRSS**.
- Uses W8A8 (`RKNN_INT8_MM_INT8_TO_INT32`) on 3 NPU cores + FP16 `mmap` `[vocab, layer, dim]` DeepEmbed (`0.10 ms/token`) + O(N²) NEON WKV7 + async CPU/NPU overlap.
- Numerically verified against PyTorch reference (`cosine = 0.9999676` over 41 steps, `32/32` greedy match).
```

---

## 3. 中文社区投稿框架（RWKV 中文公众号 / 知乎 / B站）

- **标题建议**：《从 5.7 到 53.7 tok/s！手写 RK3588 三核 NPU 引擎跑通 RWKV-8 DeepEmbed（附开源）》
- **结构建议**：
  1. **为什么 RWKV-8 天生适合 RK3588**：8 GB 内存大、LPDDR 带宽窄（~25 GB/s），而 RWKV-8 的 DeepEmbed（`927 MB` 知识表放 `mmap`，每 token 只读 `18 KB`）+ 线性 RNN 状态正好对症下药。
  2. **真机实测演进表**（贴 5.71 → 11.59 → 20.8 → 41.9 → 51.8–53.7 tok/s 表格 + 10 秒终端实跑视频/GIF）。
  3. **四刀硬核优化复盘**：WKV7 秩 1 结合律（64×提速）、流式 matvec 带宽墙诊断、RK3588 NPU 四大坑（`NATIVE` 布局 / 3 独立 ctx / `PER_CHANNEL_SYM` 陷阱 / `R/K/V` 三核并发）、CPU/NPU 零误差异步重叠。
  4. **开源地址 & 后续计划**：附上 GitHub 链接，欢迎 Linux RK3588 玩家实测与等待 RWKV-8 World 权重适配。
