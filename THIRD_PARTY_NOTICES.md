# Third-Party Notices

1. **BlinkDL/RWKV-LM & RWKV-8 ("Heron")**
   - Source: https://github.com/BlinkDL/RWKV-LM and https://huggingface.co/BlinkDL/rwkv-8-pile
   - License: Apache License 2.0
   - Reference forward math (`rwkv_v8_rc00_demo.py`) and model checkpoints are created by BlinkDL / RWKV community. Model weights and `20B_tokenizer.json` are not bundled in this repository and must be downloaded separately by the user.

2. **Rockchip RKNPU2 SDK Headers & Runtime**
   - Source: https://github.com/airockchip/rknn-toolkit2 / https://github.com/airockchip/rknn_model_zoo
   - Headers (`rknn_api.h`, `rknn_matmul_api.h`) and proprietary runtime libraries (`librknnrt.so`, `libc++_shared.so`) are **not** redistributed in this repository. Users must obtain them from Rockchip's official `rknpu2` SDK or their target RK3588 system image.
