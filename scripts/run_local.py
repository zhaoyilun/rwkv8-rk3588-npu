#!/usr/bin/env python3
"""Local text-prompt runner for Linux RK3588 (NPU) or Host (CPU sim)."""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a plain-text prompt locally on RK3588 Linux (rknn) or Host (sim)."
    )
    p.add_argument("prompt", help="Plain-text prompt to continue")
    p.add_argument(
        "--pack",
        default=os.environ.get("RWKV8_PACK", "rwkv8_rk3588.r8rk"),
        help="Path to .r8rk pack (or set RWKV8_PACK)",
    )
    p.add_argument(
        "--tokenizer",
        default=os.environ.get("RWKV8_TOKENIZER", "20B_tokenizer.json"),
        help="Path to 20B_tokenizer.json (or set RWKV8_TOKENIZER)",
    )
    p.add_argument(
        "--binary",
        default=os.environ.get("RWKV8_BIN", "./build/rwkv8_rk3588"),
        help="Path to compiled rwkv8 binary (default: ./build/rwkv8_rk3588)",
    )
    p.add_argument(
        "--tokens",
        type=int,
        default=32,
        help="Number of new tokens to generate (default: 32)",
    )
    p.add_argument(
        "--backend",
        choices=("rknn", "sim"),
        default="rknn",
        help="Inference backend: rknn (RK3588 NPU) or sim (CPU)",
    )
    p.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (default: 0.8; <=0 for greedy)")
    p.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p (default: 0.9)")
    p.add_argument("--top-k", type=int, default=0, help="Top-k filter (default: 0 = off)")
    p.add_argument("--rep-penalty", type=float, default=1.15, help="Repetition penalty (default: 1.15)")
    p.add_argument("--seed", type=int, default=0, help="Sampler RNG seed, 0 = random (default: 0)")
    p.add_argument("--greedy", action="store_true", help="Force deterministic greedy decoding (overrides sampling args)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if Tokenizer is None:
        print("error: 'tokenizers' package is required (pip install tokenizers)", file=sys.stderr)
        return 2
    if args.tokens <= 0:
        print("error: --tokens must be > 0", file=sys.stderr)
        return 2
    for label, path in [("binary", args.binary), ("pack", args.pack), ("tokenizer", args.tokenizer)]:
        if not Path(path).is_file():
            print(f"error: {label} not found: {path}", file=sys.stderr)
            return 2

    tok = Tokenizer.from_file(args.tokenizer)
    prompt_ids = tok.encode(args.prompt).ids
    if not prompt_ids:
        print("error: tokenizer produced empty prompt ids", file=sys.stderr)
        return 2
    ids_arg = ",".join(str(x) for x in prompt_ids)

    if args.greedy or (args.temperature <= 0.0 and args.rep_penalty == 1.0):
        sampling_args = ["--temperature", "0", "--top-p", "1.0", "--top-k", "0", "--rep-penalty", "1.0"]
    else:
        sampling_args = [
            "--temperature", str(args.temperature),
            "--top-p", str(args.top_p),
            "--top-k", str(args.top_k),
            "--rep-penalty", str(args.rep_penalty),
            "--seed", str(args.seed),
        ]

    with tempfile.TemporaryDirectory(prefix="rwkv8_local_") as tmp:
        out_path = Path(tmp) / "tokens.i32"
        cmd = [
            args.binary,
            "--pack", args.pack,
            "--backend", args.backend,
            "--e2e",
            "--prompt-ids", ids_arg,
            "--greedy", str(args.tokens),
            *sampling_args,
            "--tokens-out", str(out_path),
            "--quiet",
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            return res.returncode
        raw = out_path.read_bytes()
        if len(raw) != 4 * args.tokens:
            print(f"error: expected {4 * args.tokens} token bytes, got {len(raw)}", file=sys.stderr)
            return 1
        out_ids = list(struct.unpack(f"<{args.tokens}i", raw))
        print(tok.decode(out_ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
