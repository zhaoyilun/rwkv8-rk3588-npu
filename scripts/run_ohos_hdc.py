#!/usr/bin/env python3
"""OpenHarmony RK3588 NPU runner via hdc (no hardcoded device IDs or paths).

Configuration via CLI flags or environment variables:
  HDC               Path to hdc / hdc.exe (default: "hdc")
  HDC_TARGET        Device serial / target ID (required if multiple targets)
  RWKV8_BOARD_BIN   Board path to compiled NPU binary
  RWKV8_BOARD_PACK  Board path to .r8rk pack
  RWKV8_BOARD_TMP   Board temp dir (default: "/data/local/tmp/rwkv8_rk3588")
  RWKV8_TOKENIZER   Local path to 20B_tokenizer.json
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

BOARD_TIMEOUT = 1800
RECV_TIMEOUT = 300
CLEANUP_TIMEOUT = 15


def fail(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def as_text(v) -> str:
    if v is None:
        return ""
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def run_cmd(cmd: list[str], timeout_s: int, what: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s + 30,
        )
    except FileNotFoundError as exc:
        fail(f"{what}: cannot execute {cmd[0]}: {exc}")
    except subprocess.TimeoutExpired:
        fail(f"{what} timed out after {timeout_s}s")


def hdc_run(args: argparse.Namespace, tail: list[str], timeout_s: int, what: str) -> subprocess.CompletedProcess:
    cmd = ["timeout", str(timeout_s), args.hdc]
    if args.target:
        cmd.extend(["-t", args.target])
    cmd.extend(tail)
    return run_cmd(cmd, timeout_s, what)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a plain-text prompt on OpenHarmony RK3588 via hdc.")
    p.add_argument("prompt", help="Plain-text prompt")
    p.add_argument("--tokens", type=int, default=32, help="Number of tokens to generate (default: 32)")
    p.add_argument("--hdc", default=os.environ.get("HDC", "hdc"), help="Path to hdc or hdc.exe (env: HDC)")
    p.add_argument("--target", default=os.environ.get("HDC_TARGET", ""), help="hdc target serial (env: HDC_TARGET)")
    p.add_argument(
        "--binary",
        default=os.environ.get("RWKV8_BOARD_BIN", "/data/local/tmp/rwkv8_rk3588/rwkv8_rk3588"),
        help="Board binary path (env: RWKV8_BOARD_BIN)",
    )
    p.add_argument(
        "--pack",
        default=os.environ.get("RWKV8_BOARD_PACK", "/data/local/tmp/rwkv8_rk3588/rwkv8_rk3588.r8rk"),
        help="Board .r8rk path (env: RWKV8_BOARD_PACK)",
    )
    p.add_argument(
        "--board-tmp",
        default=os.environ.get("RWKV8_BOARD_TMP", "/data/local/tmp/rwkv8_rk3588"),
        help="Board temp dir (env: RWKV8_BOARD_TMP)",
    )
    p.add_argument(
        "--tokenizer",
        default=os.environ.get("RWKV8_TOKENIZER", "20B_tokenizer.json"),
        help="Local 20B_tokenizer.json path (env: RWKV8_TOKENIZER)",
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
        fail("'tokenizers' package is required (pip install tokenizers)")
    if args.tokens <= 0:
        fail("--tokens must be > 0")
    if not Path(args.tokenizer).is_file():
        fail(f"tokenizer not found: {args.tokenizer}")
    if not args.binary.startswith("/") or not args.pack.startswith("/"):
        fail("--binary and --pack must be absolute board paths")

    is_exe = args.hdc.lower().endswith(".exe")
    wslpath = shutil.which("wslpath") if is_exe else None
    if is_exe and not wslpath:
        fail("hdc.exe requires wslpath in PATH under WSL2")

    tok = Tokenizer.from_file(args.tokenizer)
    prompt_ids = tok.encode(args.prompt).ids
    if not prompt_ids:
        fail("tokenizer produced empty prompt ids")
    ids_arg = ",".join(str(x) for x in prompt_ids)

    if args.greedy or (args.temperature <= 0.0 and args.rep_penalty == 1.0):
        sampling_args = ("--temperature", "0", "--top-p", "1.0", "--top-k", "0", "--rep-penalty", "1.0")
    else:
        sampling_args = (
            "--temperature", str(args.temperature),
            "--top-p", str(args.top_p),
            "--top-k", str(args.top_k),
            "--rep-penalty", str(args.rep_penalty),
            "--seed", str(args.seed),
        )

    remote_tokens = f"{args.board_tmp.rstrip('/')}/tokens_{uuid.uuid4().hex}.i32"
    remote_cmd = " ".join(
        shlex.quote(x)
        for x in (
            "timeout", str(BOARD_TIMEOUT),
            args.binary, "--pack", args.pack, "--backend", "rknn",
            "--e2e", "--prompt-ids", ids_arg,
            "--greedy", str(args.tokens),
            *sampling_args,
            "--tokens-out", remote_tokens, "--quiet",
        )
    )

    with tempfile.TemporaryDirectory(prefix="rwkv8_ohos_") as tmp:
        local_tokens = str(Path(tmp) / "tokens.i32")
        recv_dest = local_tokens
        if wslpath:
            conv = run_cmd([wslpath, "-w", local_tokens], 30, "wslpath")
            if conv.returncode != 0 or not conv.stdout.strip():
                fail("wslpath conversion failed")
            recv_dest = conv.stdout.strip()

        try:
            res = hdc_run(args, ["shell", remote_cmd], BOARD_TIMEOUT, "board inference")
            if res.returncode != 0:
                fail(f"board inference failed (rc={res.returncode}):\n{res.stderr.strip()}")
            recv = hdc_run(args, ["file", "recv", remote_tokens, recv_dest], RECV_TIMEOUT, "hdc file recv")
            if recv.returncode != 0:
                fail(f"hdc file recv failed (rc={recv.returncode}):\n{recv.stderr.strip()}")
            raw = Path(local_tokens).read_bytes()
        finally:
            hdc_run(args, ["shell", f"rm -f {shlex.quote(remote_tokens)}"], CLEANUP_TIMEOUT, "cleanup")

    if len(raw) != 4 * args.tokens:
        fail(f"expected {4 * args.tokens} bytes, got {len(raw)}")
    out_ids = list(struct.unpack(f"<{args.tokens}i", raw))
    print(tok.decode(out_ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
