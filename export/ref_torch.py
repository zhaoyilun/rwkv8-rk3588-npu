#!/usr/bin/env python3
"""CPU-only PyTorch reference for RWKV-8 Pile rc00."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

PROMPT = "The Eiffel tower is in the city of"
N_LAYER, N_EMBD, N_HEAD, HEAD_SIZE, VOCAB_SIZE = 12, 768, 12, 64, 50304


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(path: Path, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (TypeError, RuntimeError):
        state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError("checkpoint did not contain a state-dict mapping")

    result: dict[str, torch.Tensor] = {}
    transpose_fragments = ("key.weight", "value.weight", "receptance.weight", "output.weight", "head.weight")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if any(fragment in key for fragment in transpose_fragments):
            tensor = tensor.t()
        tensor = tensor.squeeze().to(device="cpu", dtype=dtype).contiguous()
        if key.endswith("att.r_k"):
            tensor = tensor.flatten()
        result[key] = tensor

    required = ("emb.weight", "ln_out.weight", "ln_out.bias", "head.weight")
    missing = [key for key in required if key not in result]
    if missing:
        raise KeyError(f"checkpoint missing required tensors: {missing}")
    if tuple(result["emb.weight"].shape) != (VOCAB_SIZE, N_EMBD):
        raise ValueError(f"unexpected embedding shape {tuple(result['emb.weight'].shape)}")
    result["emb.weight"] = F.layer_norm(
        result["emb.weight"], (N_EMBD,), weight=result["blocks.0.ln0.weight"],
        bias=result["blocks.0.ln0.bias"]
    ).contiguous()
    return result


def initial_state(dtype: torch.dtype) -> list[torch.Tensor]:
    state: list[torch.Tensor] = []
    for _ in range(N_LAYER):
        state.extend([
            torch.zeros(N_EMBD, dtype=dtype),
            torch.zeros((N_HEAD, HEAD_SIZE, HEAD_SIZE), dtype=torch.float32),
            torch.zeros(N_EMBD, dtype=dtype),
        ])
    return state


@torch.inference_mode()
def forward_one(
    weights: dict[str, torch.Tensor], token_id: int, state: list[torch.Tensor], capture: bool = False
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor] | None]:
    x = weights["emb.weight"][token_id]
    v_first = torch.empty_like(x)
    hidden = [] if capture else None

    for layer in range(N_LAYER):
        prefix = f"blocks.{layer}."
        att, ffn = prefix + "att.", prefix + "ffn."
        block_input = x
        xx = F.layer_norm(x, (N_EMBD,), weight=weights[prefix + "ln1.weight"], bias=weights[prefix + "ln1.bias"])
        att_input = xx
        shift = state[layer * 3] - xx
        xr, xw, xk = xx + shift * weights[att + "x_r"], xx + shift * weights[att + "x_w"], xx + shift * weights[att + "x_k"]
        xv, xa, xg = xx + shift * weights[att + "x_v"], xx + shift * weights[att + "x_a"], xx + shift * weights[att + "x_g"]

        r = xr @ weights[att + "receptance.weight"]
        w = torch.tanh(xw @ weights[att + "w1"]) @ weights[att + "w2"]
        k = xk @ weights[att + "key.weight"]
        v = xv @ weights[att + "value.weight"]
        a = torch.sigmoid(weights[att + "a0"] + (xa @ weights[att + "a1"]) @ weights[att + "a2"])
        g = torch.sigmoid(xg @ weights[att + "g1"]) @ weights[att + "g2"]

        kk = F.normalize((k * weights[att + "k_k"]).view(N_HEAD, HEAD_SIZE), p=2.0, dim=-1).view(N_EMBD)
        k = k * (1 + (a - 1) * weights[att + "k_a"])
        if layer == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(
                weights[att + "v0"] + (xv @ weights[att + "v1"]) @ weights[att + "v2"]
            )
        decay = torch.exp(-0.606531 * torch.sigmoid((weights[att + "w0"] + w).float()))
        state_matrix = state[layer * 3 + 1]
        vk = v.view(N_HEAD, HEAD_SIZE, 1) @ k.view(N_HEAD, 1, HEAD_SIZE)
        ab = (-kk).view(N_HEAD, HEAD_SIZE, 1) @ (kk * a).view(N_HEAD, 1, HEAD_SIZE)
        state_matrix = state_matrix * decay.view(N_HEAD, 1, HEAD_SIZE) + state_matrix @ ab.float() + vk.float()
        state[layer * 3 + 1] = state_matrix
        xx = state_matrix.to(dtype=x.dtype).bmm(r.view(N_HEAD, HEAD_SIZE, 1)).view(N_EMBD)
        xx = F.group_norm(xx.view(1, N_EMBD), N_HEAD, weight=weights[att + "ln_x.weight"],
                          bias=weights[att + "ln_x.bias"], eps=64e-5).view(N_EMBD)
        xx = xx + ((r * k * weights[att + "r_k"]).view(N_HEAD, HEAD_SIZE).sum(-1, keepdim=True) *
                    v.view(N_HEAD, HEAD_SIZE)).view(N_EMBD)
        x = block_input + (xx * g) @ weights[att + "output.weight"]
        state[layer * 3] = att_input

        xx = F.layer_norm(x, (N_EMBD,), weight=weights[prefix + "ln2.weight"], bias=weights[prefix + "ln2.bias"])
        ffn_input = xx
        ffn_key = xx + (state[layer * 3 + 2] - xx) * weights[ffn + "x_k"]
        activation = torch.relu(ffn_key @ weights[ffn + "key.weight"]) ** 2
        ffn_out = (activation @ weights[ffn + "value.weight"]) * weights[ffn + "enn.weight"][token_id]
        x = x + ffn_out
        state[layer * 3 + 2] = ffn_input
        if capture:
            hidden.append(x.detach().clone())

    logits = F.layer_norm(x, (N_EMBD,), weight=weights["ln_out.weight"], bias=weights["ln_out.bias"]) @ weights["head.weight"]
    return logits, state, hidden


def run(dtype_name: str, args: argparse.Namespace) -> None:
    dtype = torch.float16 if dtype_name == "fp16" else torch.float32
    print(f"[{dtype_name}] loading checkpoint", flush=True)
    started = time.perf_counter()
    weights = load_model(args.model, dtype)
    print(f"[{dtype_name}] loaded in {time.perf_counter()-started:.1f}s", flush=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompt_ids = tokenizer.encode(PROMPT).ids
    if not prompt_ids:
        raise ValueError("tokenizer returned an empty prompt")

    state = initial_state(dtype)
    logits = None
    prompt_hidden = None
    for i, token_id in enumerate(prompt_ids):
        logits, state, prompt_hidden = forward_one(weights, token_id, state, capture=(i == len(prompt_ids) - 1))
    assert logits is not None and prompt_hidden is not None
    top = torch.topk(logits.float(), 10)
    top_ids, top_values = top.indices.tolist(), top.values.tolist()
    top_tokens = [tokenizer.decode([int(token_id)]) for token_id in top_ids]

    decode_state = [tensor.clone() for tensor in state]
    generated: list[int] = []
    decode_logits = logits
    for step in range(32):
        next_id = int(torch.argmax(decode_logits.float()).item())
        generated.append(next_id)
        if step != 31:
            decode_logits, decode_state, _ = forward_one(weights, next_id, decode_state)
        print(f"[{dtype_name}] greedy {step + 1}/32 token={next_id}", flush=True)

    result = {
        "model": args.model.name, "model_sha256": sha256_file(args.model),
        "tokenizer": args.tokenizer.name, "tokenizer_sha256": sha256_file(args.tokenizer),
        "prompt": PROMPT, "prompt_token_ids": prompt_ids, "dtype": dtype_name,
        "torch_version": torch.__version__, "torch_threads": torch.get_num_threads(),
        "hf_repository_revision": "78311ff93e337869d2d29e3cd6ef89b57649fa17",
        "top10": [
            {"token_id": int(token_id), "token": token, "logit": float(value)}
            for token_id, token, value in zip(top_ids, top_tokens, top_values)
        ],
        "greedy_32_token_ids": generated,
        "greedy_32_text": tokenizer.decode(generated),
        "layer_hidden_shape": [N_LAYER, N_EMBD],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    json_path, npz_path = args.output / f"golden_{dtype_name}.json", args.output / f"golden_{dtype_name}.npz"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(
        npz_path,
        layer_hidden=np.stack([tensor.float().cpu().numpy() for tensor in prompt_hidden]),
        first_step_logits=logits.float().cpu().numpy(),
        prompt_token_ids=np.asarray(prompt_ids, dtype=np.int32),
        greedy_32_token_ids=np.asarray(generated, dtype=np.int32),
    )
    print(f"[{dtype_name}] wrote {json_path} and {npz_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    cache = Path.home() / ".cache/rwkv8"
    parser.add_argument("--model", type=Path, default=cache / "rwkv-8-pile-rc00-20250508.pth")
    parser.add_argument("--tokenizer", type=Path, default=cache / "20B_tokenizer.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "golden")
    parser.add_argument("--dtype", choices=("fp16", "fp32", "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in (args.model, args.tokenizer):
        if not path.is_file():
            raise FileNotFoundError(path)
    for dtype_name in (("fp16", "fp32") if args.dtype == "both" else (args.dtype,)):
        run(dtype_name, args)


if __name__ == "__main__":
    main()
