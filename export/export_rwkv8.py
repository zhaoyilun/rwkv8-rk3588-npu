#!/usr/bin/env python3
"""M1 of the RWKV-8 / RK3588 plan: offline Fake-W8A8 exporter and verifier.

Scope (deliberately narrow)
---------------------------
This file is the *only* M1 deliverable.  It does **not** implement M2 (C++
engine) or M3 (RKNN runtime).  It

1. loads the M0 fp32 reference weights (reusing ``ref_torch.load_model``),
2. fuses ``blocks.0.ln0`` into ``emb.weight`` exactly like M0 does,
3. re-packs the 12 ``blocks.{i}.ffn.enn.weight`` tables into the contiguous
   fp16 DeepEmbed segment ``[vocab, n_layer, n_embd]``,
4. quantizes the large projection matrices to per-output-channel symmetric
   INT8 and pre-packs them into the RK3588 INT8 ``B`` NATIVE layout, split
   into 3 equal N slices (one per NPU core),
5. writes a self-describing ``.r8rk`` container (header + section table +
   JSON metadata + page aligned payload + per-section SHA-256),
6. re-opens the written file and runs a *CPU-only Python Fake-W8A8* forward
   for the fixed M0 prompt, then measures logits cosine / Top-1 / greedy
   32-token agreement against **both** M0 golden files and enforces the gate.

The forward used for the gate reads *only* from the freshly written
``.r8rk`` file, so a passing gate doubles as a round-trip load test.

Design assumptions that are NOT negotiable in this file
-------------------------------------------------------
* Weight layout seen by the quantizer is ``[K, N]`` (input-major), i.e. the
  same orientation M0 uses after ``ref_torch.load_model`` transposes
  ``*.weight``.  ``scale[n]`` belongs to output channel ``n``.
* Weight quant: ``scale[n] = max_k |W[k,n]| / 127``,
  ``q = clamp(rint(W / scale), -127, +127)`` (IEEE round-half-to-even,
  ``numpy.rint``).
* Activation quant (dynamic, per token): ``scale = max|x| / 127``,
  ``q = clamp(torch.round(x / scale), -127, +127)`` — ``torch.round`` is
  also round-half-to-even.  A future C++/NPU implementation must use
  ``nearbyintf``/``lrintf`` (the default FE_TONEAREST mode) to match the
  int32 products bit-for-bit.
* Accumulation is exact INT8 x INT8 -> INT32; dequantization is
  ``fp32(acc) * act_scale * weight_scale[n]``.
  ``K <= 3072`` and ``127 * 127 * 3072 = 49_545_216 < 2**31``, so INT32
  cannot overflow for any exported matrix.
* No calibration set is used and no calibration is claimed.  The only data
  ever seen is the fixed M0 prompt itself; activation scales are computed
  dynamically from the current token, exactly as the runtime will do.  Any
  statement about generalisation beyond this prompt is out of scope.
* emb is stored fp16 with ln0 pre-fused (so the runtime never runs ln0).
  DeepEmbed is one contiguous fp16 ``[vocab, n_layer, n_embd]`` segment,
  page aligned, so one token's 12 vectors are a single 18 KiB read.
* All "large" GEMMs (att R/K/V/O, ffn K_/V_, head) are INT8.  Everything
  else (LayerNorm, GroupNorm, LoRA, token-shift vectors, WKV7 state) is
  fp32, per the plan.

RK3588 INT8 B NATIVE layout — proof, not guess
---------------------------------------------
``third_party/rknn_matmul_api.h`` (librknnrt 2.4.1b0 header) specifies for
RK3588/3576 INT8 ``B``::

    native layout: (N / 32, K / 32, 32, 32)
    [K1N1 ... K32N1, K1N2 ... K32N2, ..., K1N32 ... K32N32,
     K33N1 ... K64N1, ...]

i.e. block order ``(n_blk, k_blk)`` with the *inner* order
``[n_sub][k_sub]`` (k contiguous).  In index form::

    offset = ((n_blk * (K/32) + k_blk) * 32 + n_sub) * 32 + k_sub
    value  = W[k_blk*32 + k_sub, n_blk*32 + n_sub]

The same header documents ``K > 8192`` T-segment splitting.  All exported
matrices have ``K in {768, 3072}``, so **no** T-splitting applies, and
``K``/``N_sub`` are multiples of 32 as the API requires.  The project's own
``npu_probe/bench_npu.cpp`` already exercised this ordering for the INT4
native layout on real RK3588 hardware (``max_abs_err == 0``); the INT8
ordering above is the explicit spec for our quant type.

File format (version 1, little-endian)
--------------------------------------
Header prefix, 192 bytes::

    off  type      field
    0    8s        magic = b"R8RK0001"
    8    u32       version = 1
    12   u32       header_bytes          (prefix + table + meta)
    16   u32       n_sections
    20   u32       flags                 (bit0: little-endian, bit1: B native)
    24   u32       vocab_size
    28   u32       n_layer
    32   u32       n_embd
    36   u32       n_head
    40   u32       head_size
    44   u32       ffn_hidden
    48   u32       n_cores = 3
    52   u32       weight_bits = 8
    56   u32       activation_bits = 8
    ...
    64   u64       payload_offset        (page aligned, absolute)
    72   u64       payload_bytes
    80   u64       file_bytes
    88   u64       table_offset = 192
    96   u64       meta_offset           (absolute)
    104  u32       meta_bytes
    108  u32       entry_bytes = 160
    112  u64       table_bytes
    120  32s       sha256(meta bytes)
    152  32s       sha256(section table bytes)
    184  20s       reserved (zero)

Section table entry, 160 bytes::

    0    56s       name (ASCII, NUL padded, unique)
    56   u32       dtype (0=fp32, 1=int8, 2=fp16)
    60   u32       rank (1..4)
    64   4u32      dims (unused trailing dims are 0)
    80   u64       data_offset    (relative to payload, page aligned)
    88   u64       nbytes
    96   u64       scale_offset   (relative to payload, page aligned)
    104  u64       scale_nbytes
    112  u32       quant (0=none, 1=per-output-channel symmetric int8)
    116  i32       core (-1 = whole tensor, 0/1/2 = N slice)
    120  u32       k_full (0 for non-quantized sections)
    124  u32       n_full (prod(dims) for non-quantized sections)
    128  32s       sha256(data bytes || scale bytes)

Quantized sections are named ``<base>.c{0,1,2}``; each holds the RK3588
INT8 NATIVE tile buffer for the contiguous column slice
``[c*N/3, (c+1)*N/3)`` and its ``N/3`` fp32 scales.  Writing three
independent sections means M3 can point one ``rknn_matmul_ctx`` (bound to
CORE_0/1/2) at each buffer without any runtime re-layout or slicing.

CLI
---
    export_rwkv8.py export  [--model ...] [--golden ...] [--out ...]
    export_rwkv8.py inspect <file.r8rk> [--sections] [--checksums] [--json]
    export_rwkv8.py verify  <file.r8rk> [--model ...] [--no-deep]
    export_rwkv8.py selftest [--seed N]

``selftest`` builds a tiny synthetic model with the same code paths (no
checkpoint touched), writes/reads a tiny ``.r8rk``, checks byte-exact
pack/unpack round trips, checksum/corruption detection and a Fake-W8A8
forward, and is safe to run on any machine.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FORMAT_MAGIC = b"R8RK0001"
FORMAT_VERSION = 1
N_CORES = 3
WEIGHT_BITS = 8
ACTIVATION_BITS = 8
SECTION_ALIGN = 4096  # page aligned: enables direct mmap of the DeepEmbed seg
HEADER_PREFIX_SIZE = 192
ENTRY_SIZE = 160
MAX_NAME_BYTES = 56

N_LAYER, N_EMBD, N_HEAD, HEAD_SIZE = 12, 768, 12, 64
VOCAB_SIZE = 50304
FFN_HIDDEN = 3072
PROMPT = "The Eiffel tower is in the city of"

DTYPE_CODE = {"fp32": 0, "int8": 1, "fp16": 2}
CODE_DTYPE = {v: k for k, v in DTYPE_CODE.items()}
DTYPE_ITEMSIZE = {"fp32": 4, "int8": 1, "fp16": 2}
NP_DTYPE = {"fp32": np.float32, "int8": np.int8, "fp16": np.float16}
TORCH_DTYPE = {"fp32": torch.float32, "int8": torch.int8, "fp16": torch.float16}

GATE_COSINE_MIN = 0.999
GATE_GREEDY_TOKENS = 32
FFN_EPS = 64e-5  # GroupNorm eps used by M0

_HEADER_STRUCT = struct.Struct(
    "<8s"          # magic
    "13I"          # version, header_bytes, n_sections, flags, vocab, n_layer,
                   # n_embd, n_head, head_size, ffn_hidden, n_cores, w_bits, a_bits
    "I"            # reserved (aligns payload_offset to byte 64)
    "5Q"           # payload_offset, payload_bytes, file_bytes, table_offset, meta_offset
    "2I"           # meta_bytes, entry_bytes
    "Q"            # table_bytes
    "32s"          # meta sha256
    "32s"          # table sha256
    "8s"           # reserved
)
_ENTRY_STRUCT = struct.Struct(
    "<56s"
    "II"
    "4I"
    "4Q"
    "IiII"
    "32s"
)
assert _HEADER_STRUCT.size == HEADER_PREFIX_SIZE, _HEADER_STRUCT.size
assert _ENTRY_STRUCT.size == ENTRY_SIZE, _ENTRY_STRUCT.size

# Section-name suffix -> reference state-dict suffix (see ref_torch.load_model).
_REST_TO_REF = {
    # per-layer fp32 ("small") tensors
    "ln1.w": "ln1.weight",
    "ln1.b": "ln1.bias",
    "ln2.w": "ln2.weight",
    "ln2.b": "ln2.bias",
    "att.ln_x.w": "att.ln_x.weight",
    "att.ln_x.b": "att.ln_x.bias",
    "att.x_r": "att.x_r",
    "att.x_w": "att.x_w",
    "att.x_k": "att.x_k",
    "att.x_v": "att.x_v",
    "att.x_a": "att.x_a",
    "att.x_g": "att.x_g",
    "att.w0": "att.w0",
    "att.a0": "att.a0",
    "att.v0": "att.v0",
    "att.w1": "att.w1",
    "att.w2": "att.w2",
    "att.a1": "att.a1",
    "att.a2": "att.a2",
    "att.v1": "att.v1",
    "att.v2": "att.v2",
    "att.g1": "att.g1",
    "att.g2": "att.g2",
    "att.k_k": "att.k_k",
    "att.k_a": "att.k_a",
    "att.r_k": "att.r_k",
    "ffn.x_k": "ffn.x_k",
    # per-layer INT8 bases
    "att.receptance.w": "att.receptance.weight",
    "att.key.w": "att.key.weight",
    "att.value.w": "att.value.weight",
    "att.output.w": "att.output.weight",
    "ffn.key.w": "ffn.key.weight",
    "ffn.value.w": "ffn.value.weight",
}

SMALL_SUFFIXES = [
    "ln1.w", "ln1.b", "ln2.w", "ln2.b",
    "att.ln_x.w", "att.ln_x.b",
    "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g",
    "att.w0", "att.a0", "att.v0",
    "att.w1", "att.w2", "att.a1", "att.a2", "att.v1", "att.v2",
    "att.g1", "att.g2",
    "att.k_k", "att.k_a", "att.r_k",
    "ffn.x_k",
]
QUANT_SUFFIXES = [
    "att.receptance.w", "att.key.w", "att.value.w", "att.output.w",
    "ffn.key.w", "ffn.value.w",
]
HEAD_BASE = "head.w"


class R8rkFormatError(RuntimeError):
    """Raised when a `.r8rk` file fails structural validation."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def _as_bytes(array: np.ndarray) -> memoryview:
    return memoryview(np.ascontiguousarray(array)).cast("B")


def sha256_arrays(*arrays: np.ndarray | None) -> bytes:
    digest = hashlib.sha256()
    for array in arrays:
        if array is not None and array.nbytes:
            digest.update(_as_bytes(array))
    return digest.digest()


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _floor_to_even_quant(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Symmetric INT8 quantization, IEEE round-half-to-even, clamp [-127, 127]."""
    q = np.rint(values / scale).clip(-127.0, 127.0)
    return q.astype(np.int8)


# ---------------------------------------------------------------------------
# Model dimensions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelDims:
    vocab_size: int = VOCAB_SIZE
    n_layer: int = N_LAYER
    n_embd: int = N_EMBD
    n_head: int = N_HEAD
    head_size: int = HEAD_SIZE
    ffn_hidden: int = FFN_HIDDEN

    def validate(self) -> None:
        if self.n_embd != self.n_head * self.head_size:
            raise ValueError(
                f"n_embd={self.n_embd} != n_head*head_size="
                f"{self.n_head * self.head_size}"
            )
        for name, value in (
            ("n_embd", self.n_embd),
            ("ffn_hidden", self.ffn_hidden),
            ("vocab_size", self.vocab_size),
        ):
            if value % 32 != 0:
                raise ValueError(f"{name}={value} must be a multiple of 32")
            if value % (N_CORES * 32) != 0:
                raise ValueError(
                    f"{name}={value} must be divisible by n_cores*32="
                    f"{N_CORES * 32} for the 3-core N split"
                )
        for name, value in (("n_embd", self.n_embd), ("ffn_hidden", self.ffn_hidden)):
            if value > 8192:
                # RK3588 splits B into T segments above K=8192; the exporter
                # does not implement that path.
                raise ValueError(f"K={value} > 8192 would need T-segment split")

    def as_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "n_layer": self.n_layer,
            "n_embd": self.n_embd,
            "n_head": self.n_head,
            "head_size": self.head_size,
            "ffn_hidden": self.ffn_hidden,
        }


# ---------------------------------------------------------------------------
# Section names
# ---------------------------------------------------------------------------

def layer_prefix(layer: int) -> str:
    return f"L{layer:02d}"


def small_section_names(dims: ModelDims) -> list[str]:
    names: list[str] = []
    for layer in range(dims.n_layer):
        names.extend(f"{layer_prefix(layer)}.{suffix}" for suffix in SMALL_SUFFIXES)
    return names


def quant_base_names(dims: ModelDims) -> list[str]:
    names: list[str] = []
    for layer in range(dims.n_layer):
        names.extend(f"{layer_prefix(layer)}.{suffix}" for suffix in QUANT_SUFFIXES)
    names.append(HEAD_BASE)
    return names


def required_section_names(dims: ModelDims) -> set[str]:
    names = {"emb.f16", "deepembed.f16", "ln_out.weight", "ln_out.bias"}
    names.update(small_section_names(dims))
    for base in quant_base_names(dims):
        names.update(f"{base}.c{core}" for core in range(N_CORES))
    return names


def section_ref_key(name: str) -> str:
    """Map an ``.r8rk`` section base name to the M0 state-dict key."""
    if name == HEAD_BASE:
        return "head.weight"
    if name in ("ln_out.weight", "ln_out.bias"):
        return name
    match = re.fullmatch(r"L(\d+)\.(.+)", name)
    if match is None:
        raise KeyError(f"unknown section name {name!r}")
    suffix = match.group(2)
    if suffix not in _REST_TO_REF:
        raise KeyError(f"unknown section suffix {suffix!r} in {name!r}")
    return f"blocks.{int(match.group(1))}.{_REST_TO_REF[suffix]}"


# ---------------------------------------------------------------------------
# Quantization + RK3588 INT8 B NATIVE layout
# ---------------------------------------------------------------------------

def quantize_sym_per_output_channel(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``weight`` is ``[K, N]`` fp32; return ``q int8 [K,N]`` and ``scale fp32 [N]``."""
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got {weight.shape}")
    w = np.ascontiguousarray(weight, dtype=np.float32)
    amax = np.max(np.abs(w), axis=0)  # per output channel (column)
    scale = (amax / 127.0).astype(np.float32)
    scale[scale == 0.0] = 1.0
    q = _floor_to_even_quant(w, scale[None, :])
    return q, scale


def pack_b_native_int8(q_kn: np.ndarray) -> np.ndarray:
    """Pack ``[K, N]`` INT8 into RK3588 ``(N/32, K/32, 32, 32)`` NATIVE order."""
    if q_kn.ndim != 2:
        raise ValueError(f"expected [K,N], got {q_kn.shape}")
    k, n = q_kn.shape
    if k % 32 or n % 32:
        raise ValueError(f"K={k}, N={n} must be multiples of 32")
    tiled = np.ascontiguousarray(q_kn, dtype=np.int8).reshape(k // 32, 32, n // 32, 32)
    # [kb, ks, nb, ns] -> [nb, kb, ns, ks]; k is the fastest-varying index.
    return np.ascontiguousarray(tiled.transpose(2, 0, 3, 1))


def unpack_b_native_int8(packed: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_b_native_int8`; returns ``[K, N]`` int8."""
    if packed.ndim != 4 or packed.shape[2] != 32 or packed.shape[3] != 32:
        raise ValueError(f"expected (N/32, K/32, 32, 32), got {packed.shape}")
    nb, kb, _, _ = packed.shape
    tiled = np.ascontiguousarray(packed, dtype=np.int8).transpose(1, 3, 0, 2)
    return np.ascontiguousarray(tiled).reshape(kb * 32, nb * 32)


def activation_scale(x: torch.Tensor) -> torch.Tensor:
    """Per-tensor symmetric INT8 scale for one token's activation row."""
    amax = x.detach().abs().max()
    if float(amax) == 0.0:
        return torch.ones((), dtype=torch.float32)
    return (amax / 127.0).to(torch.float32)


def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = activation_scale(x)
    q = torch.round(x.to(torch.float32) / scale).clamp(-127.0, 127.0)
    return q.to(torch.int32), scale


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

class Section:
    """One on-disk section plus its (optional) fp32 scale blob."""

    __slots__ = (
        "name", "dtype", "quant", "core", "k_full", "n_full",
        "data", "scales", "data_offset", "scale_offset", "checksum",
    )

    def __init__(
        self,
        name: str,
        dtype: str,
        data: np.ndarray,
        *,
        quant: int = 0,
        core: int = -1,
        k_full: int = 0,
        n_full: int = 0,
        scales: np.ndarray | None = None,
    ) -> None:
        if dtype not in DTYPE_CODE:
            raise ValueError(dtype)
        if len(name.encode("ascii")) > MAX_NAME_BYTES:
            raise ValueError(f"section name too long: {name!r}")
        self.name = name
        self.dtype = dtype
        self.data = np.ascontiguousarray(data)
        self.quant = quant
        self.core = core
        self.k_full = int(k_full)
        self.n_full = int(n_full)
        self.scales = None if scales is None else np.ascontiguousarray(scales, dtype=np.float32)
        self.data_offset = 0
        self.scale_offset = 0
        self.checksum = b""
        if self.quant:
            if self.scales is None:
                raise ValueError(f"{name}: quantized section needs scales")
        elif self.scales is not None:
            raise ValueError(f"{name}: non-quantized section must not have scales")
        expected = int(np.prod(self.data.shape, dtype=np.int64))
        if expected and self.data.nbytes != expected * DTYPE_ITEMSIZE[dtype]:
            raise AssertionError(f"{name}: dtype/shape mismatch")

    @property
    def dims(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.data.shape)

    @property
    def data_bytes(self) -> int:
        return int(self.data.nbytes)

    @property
    def scale_bytes(self) -> int:
        return 0 if self.scales is None else int(self.scales.nbytes)

    def entry_bytes(self) -> bytes:
        dims = list(self.dims) + [0] * (4 - len(self.dims))
        return _ENTRY_STRUCT.pack(
            self.name.encode("ascii").ljust(MAX_NAME_BYTES, b"\x00"),
            DTYPE_CODE[self.dtype],
            len(self.dims),
            *dims,
            self.data_offset,
            self.data_bytes,
            self.scale_offset if self.scales is not None else 0,
            self.scale_bytes,
            self.quant,
            self.core,
            self.k_full,
            self.n_full,
            self.checksum,
        )


def _layout_sections(sections: Sequence[Section]) -> int:
    cursor = 0
    for section in sections:
        cursor = align_up(cursor, SECTION_ALIGN)
        section.data_offset = cursor
        section.checksum = sha256_arrays(section.data, section.scales)
        cursor += section.data_bytes
        if section.scales is not None:
            cursor = align_up(cursor, SECTION_ALIGN)
            section.scale_offset = cursor
            cursor += section.scale_bytes
    return cursor


def _build_meta(dims: ModelDims, n_sections: int, extra: dict) -> dict:
    meta = {
        "format": "r8rk",
        "version": FORMAT_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "endianness": "little",
        "dims": dims.as_dict(),
        "n_cores": N_CORES,
        "core_split": (
            "N is split into 3 equal contiguous slices; core c owns columns "
            "[c*N/3, (c+1)*N/3). Sections are named <base>.c0/.c1/.c2 and are "
            "pre-packed for one rknn_matmul_ctx each (CORE_0/1/2)."
        ),
        "layout": {
            "B": (
                "RK3588 int8 NATIVE: (N/32, K/32, 32, 32); within each "
                "(n_blk, k_blk) tile the order is [n_sub][k_sub] with k "
                "fastest. offset = ((n_blk*(K/32)+k_blk)*32+n_sub)*32+k_sub."
            ),
            "A": "normal layout, int8 per-tensor symmetric, M=1, shape (K,)",
            "C": "normal layout, int32, shape (N,)",
            "K_segment_split": "not applicable: K in {768, 3072} <= 8192",
            "alignment_bytes": SECTION_ALIGN,
            "deepembed": (
                "single contiguous fp16 [vocab, n_layer, n_embd] segment, "
                "page aligned; one token's 12 vectors are one 18 KiB read"
            ),
        },
        "quantization": {
            "weights": (
                "per-output-channel symmetric int8; "
                "scale[n]=max_k|W[k,n]|/127; q=clamp(rint(W/scale),-127,127)"
            ),
            "activations": (
                "per-token per-tensor symmetric int8; "
                "scale=max|x|/127; q=clamp(round(x/scale),-127,127)"
            ),
            "rounding": (
                "IEEE round-half-to-even (numpy.rint / torch.round); "
                "C++ must use nearbyintf/lrintf with FE_TONEAREST"
            ),
            "accumulation": "INT8xINT8 -> INT32 exact (no overflow: K*127*127 < 2^31)",
            "dequant": "fp32(acc) * activation_scale * weight_scale[n]",
            "calibration": (
                "none: no calibration data was used; activation scales are "
                "computed dynamically per token from the fixed M0 prompt. "
                "No generalisation beyond that prompt is claimed."
            ),
            "weight_bits": WEIGHT_BITS,
            "activation_bits": ACTIVATION_BITS,
        },
        "dtypes": {
            "small_weights_ln_lora": "fp32",
            "emb": "fp16 with blocks.0.ln0 fused at export time",
            "deepembed": "fp16",
            "large_matrices": "int8 + fp32 per-output-channel scales",
        },
        "gate": {
            "cosine_min": GATE_COSINE_MIN,
            "top1": "must equal M0",
            "greedy_tokens": GATE_GREEDY_TOKENS,
            "greedy": "must equal M0 token ids",
            "reference": "M0 golden fp32 (fp16 golden also reported)",
        },
        "n_sections": n_sections,
    }
    meta.update(extra)
    return meta


def write_r8rk(
    path: Path,
    dims: ModelDims,
    sections: Sequence[Section],
    meta_extra: dict,
) -> dict:
    """Serialize ``sections`` to ``path``.  Returns a small summary dict."""
    dims.validate()
    payload_bytes = _layout_sections(sections)
    names = [section.name for section in sections]
    if len(set(names)) != len(names):
        raise ValueError("duplicate section names")
    table = b"".join(section.entry_bytes() for section in sections)
    meta = _build_meta(dims, len(sections), meta_extra)
    meta_bytes = json.dumps(meta, indent=1, ensure_ascii=True).encode("utf-8")

    table_offset = HEADER_PREFIX_SIZE
    meta_offset = table_offset + len(table)
    header_bytes = meta_offset + len(meta_bytes)
    payload_offset = align_up(header_bytes, SECTION_ALIGN)
    file_bytes = payload_offset + payload_bytes

    prefix = _HEADER_STRUCT.pack(
        FORMAT_MAGIC,
        FORMAT_VERSION,
        header_bytes,
        len(sections),
        0b11,  # little-endian + B native
        dims.vocab_size,
        dims.n_layer,
        dims.n_embd,
        dims.n_head,
        dims.head_size,
        dims.ffn_hidden,
        N_CORES,
        WEIGHT_BITS,
        ACTIVATION_BITS,
        0,  # reserved0
        payload_offset,
        payload_bytes,
        file_bytes,
        table_offset,
        meta_offset,
        len(meta_bytes),
        ENTRY_SIZE,
        len(table),
        hashlib.sha256(meta_bytes).digest(),
        hashlib.sha256(table).digest(),
        b"\x00" * 8,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(prefix)
        stream.write(table)
        stream.write(meta_bytes)
        if stream.tell() > payload_offset:
            raise AssertionError("header overlaps payload")
        stream.write(b"\x00" * (payload_offset - stream.tell()))
        for section in sections:
            target = payload_offset + section.data_offset
            if stream.tell() > target:
                raise AssertionError(f"overlap before {section.name}")
            stream.write(b"\x00" * (target - stream.tell()))
            stream.write(_as_bytes(section.data))
            if section.scales is not None:
                target = payload_offset + section.scale_offset
                if stream.tell() > target:
                    raise AssertionError(f"overlap before scales of {section.name}")
                stream.write(b"\x00" * (target - stream.tell()))
                stream.write(_as_bytes(section.scales))
        if stream.tell() > file_bytes:
            raise AssertionError("payload overran file_bytes")
        stream.write(b"\x00" * (file_bytes - stream.tell()))

    return {
        "path": str(path),
        "bytes": file_bytes,
        "payload_bytes": payload_bytes,
        "header_bytes": header_bytes,
        "n_sections": len(sections),
        "sections_sha_list": [section.checksum.hex()[:12] for section in sections],
    }


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

@dataclass
class Entry:
    name: str
    dtype: str
    dims: tuple[int, ...]
    data_offset: int
    nbytes: int
    scale_offset: int
    scale_nbytes: int
    quant: int
    core: int
    k_full: int
    n_full: int
    checksum: bytes

    @property
    def itemsize(self) -> int:
        return DTYPE_ITEMSIZE[self.dtype]

    @property
    def element_count(self) -> int:
        return int(np.prod(self.dims, dtype=np.int64))

    @property
    def n_sub(self) -> int:
        return 0 if not self.quant else self.dims[0] * 32

    @property
    def base_name(self) -> str:
        if self.quant:
            return re.sub(r"\.c[0-9]+$", "", self.name)
        return self.name


class R8rkReader:
    """Structural validator + random-access reader for `.r8rk` v1."""

    def __init__(self, path: Path | str, check_checksums: bool = True) -> None:
        self.path = Path(path)
        self._stream = self.path.open("rb")
        try:
            self._load(check_checksums)
        except Exception:
            self._stream.close()
            raise

    # -- loading/validation -------------------------------------------------

    def _load(self, check_checksums: bool) -> None:
        file_bytes = os.fstat(self._stream.fileno()).st_size
        prefix = self._stream.read(HEADER_PREFIX_SIZE)
        if len(prefix) != HEADER_PREFIX_SIZE:
            raise R8rkFormatError("file shorter than the header prefix")
        fields = _HEADER_STRUCT.unpack(prefix)
        (
            magic, version, header_bytes, n_sections, flags,
            vocab_size, n_layer, n_embd, n_head, head_size, ffn_hidden,
            n_cores, weight_bits, activation_bits, _reserved0,
            payload_offset, payload_bytes, declared_file_bytes,
            table_offset, meta_offset, meta_bytes, entry_bytes, table_bytes,
            meta_sha, table_sha, _reserved,
        ) = fields

        if magic != FORMAT_MAGIC:
            raise R8rkFormatError(f"bad magic {magic!r}")
        if version != FORMAT_VERSION:
            raise R8rkFormatError(f"unsupported version {version}")
        if n_cores != N_CORES:
            raise R8rkFormatError(f"n_cores={n_cores}, expected {N_CORES}")
        if weight_bits != WEIGHT_BITS or activation_bits != ACTIVATION_BITS:
            raise R8rkFormatError("unexpected quantization bit widths")
        if entry_bytes != ENTRY_SIZE:
            raise R8rkFormatError(f"entry_bytes={entry_bytes}, expected {ENTRY_SIZE}")
        if declared_file_bytes != file_bytes:
            raise R8rkFormatError(
                f"file_bytes={declared_file_bytes} but actual size is {file_bytes}"
            )
        if table_offset != HEADER_PREFIX_SIZE:
            raise R8rkFormatError(f"table_offset={table_offset}")
        if table_bytes != n_sections * ENTRY_SIZE:
            raise R8rkFormatError("table_bytes does not match n_sections")
        if table_offset + table_bytes != meta_offset:
            raise R8rkFormatError("meta_offset does not follow the section table")
        if header_bytes != meta_offset + meta_bytes:
            raise R8rkFormatError("header_bytes is inconsistent")
        if header_bytes > payload_offset:
            raise R8rkFormatError("header overlaps payload")
        if payload_offset % SECTION_ALIGN:
            raise R8rkFormatError("payload_offset is not page aligned")
        if payload_offset + payload_bytes != file_bytes:
            raise R8rkFormatError("payload_bytes does not reach EOF")
        if n_sections <= 0 or n_sections > 20000:
            raise R8rkFormatError(f"implausible n_sections={n_sections}")

        self.dims = ModelDims(
            vocab_size=vocab_size, n_layer=n_layer, n_embd=n_embd,
            n_head=n_head, head_size=head_size, ffn_hidden=ffn_hidden,
        )
        self.dims.validate()
        self.version = version
        self.flags = flags
        self.payload_offset = payload_offset
        self.payload_bytes = payload_bytes
        self.file_bytes = file_bytes
        self.header_bytes = header_bytes
        self.table_offset = table_offset
        self.meta_offset = meta_offset
        self.meta_bytes_count = meta_bytes
        self.meta_sha256 = meta_sha
        self.table_sha256 = table_sha

        self._stream.seek(table_offset)
        table = self._stream.read(n_sections * ENTRY_SIZE)
        if len(table) != n_sections * ENTRY_SIZE:
            raise R8rkFormatError("truncated section table")
        if hashlib.sha256(table).digest() != table_sha:
            raise R8rkFormatError("section table checksum mismatch")

        self._stream.seek(meta_offset)
        meta_raw = self._stream.read(meta_bytes)
        if len(meta_raw) != meta_bytes:
            raise R8rkFormatError("truncated metadata")
        if hashlib.sha256(meta_raw).digest() != meta_sha:
            raise R8rkFormatError("metadata checksum mismatch")
        try:
            self.meta = json.loads(meta_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise R8rkFormatError(f"metadata is not valid JSON: {exc}") from exc
        if self.meta.get("version") != version:
            raise R8rkFormatError("metadata version disagrees with header")
        if self.meta.get("dims") != self.dims.as_dict():
            raise R8rkFormatError("metadata dims disagree with header")

        self.entries: list[Entry] = []
        seen: set[str] = set()
        for index in range(n_sections):
            raw = table[index * ENTRY_SIZE:(index + 1) * ENTRY_SIZE]
            entry = self._parse_entry(raw)
            if entry.name in seen:
                raise R8rkFormatError(f"duplicate section name {entry.name!r}")
            seen.add(entry.name)
            self.entries.append(entry)
        self.by_name = {entry.name: entry for entry in self.entries}

        self._validate_layout()
        if check_checksums:
            self.verify_checksums()

    @staticmethod
    def _parse_entry(raw: bytes) -> Entry:
        (
            name_raw, dtype_code, rank, d0, d1, d2, d3,
            data_offset, nbytes, scale_offset, scale_nbytes,
            quant, core, k_full, n_full, checksum,
        ) = _ENTRY_STRUCT.unpack(raw)
        if dtype_code not in CODE_DTYPE:
            raise R8rkFormatError(f"unknown dtype code {dtype_code}")
        if not 1 <= rank <= 4:
            raise R8rkFormatError(f"bad rank {rank}")
        name_bytes = name_raw.split(b"\x00", 1)[0]
        try:
            name = name_bytes.decode("ascii")
        except UnicodeDecodeError as exc:
            raise R8rkFormatError(f"non-ASCII section name {name_bytes!r}") from exc
        if not name or not name.isprintable() or " " in name:
            raise R8rkFormatError(f"bad section name {name!r}")
        dims = tuple(int(x) for x in (d0, d1, d2, d3)[:rank])
        if any(x <= 0 for x in dims):
            raise R8rkFormatError(f"{name}: non-positive dimension")
        return Entry(
            name=name, dtype=CODE_DTYPE[dtype_code], dims=dims,
            data_offset=data_offset, nbytes=nbytes,
            scale_offset=scale_offset, scale_nbytes=scale_nbytes,
            quant=quant, core=core, k_full=k_full, n_full=n_full,
            checksum=checksum,
        )

    def _validate_layout(self) -> None:
        dims = self.dims
        spans: list[tuple[int, int, str]] = []
        for entry in self.entries:
            expected = entry.element_count * entry.itemsize
            if expected != entry.nbytes:
                raise R8rkFormatError(
                    f"{entry.name}: nbytes={entry.nbytes} != dims*itemsize={expected}"
                )
            if entry.data_offset % SECTION_ALIGN:
                raise R8rkFormatError(f"{entry.name}: data_offset not page aligned")
            if entry.data_offset + entry.nbytes > self.payload_bytes:
                raise R8rkFormatError(f"{entry.name}: data runs past payload")
            spans.append((entry.data_offset, entry.nbytes, entry.name))
            if entry.quant == 0:
                if entry.scale_nbytes or entry.scale_offset:
                    raise R8rkFormatError(f"{entry.name}: unexpected scale blob")
                if entry.core != -1:
                    raise R8rkFormatError(f"{entry.name}: core must be -1")
            elif entry.quant == 1:
                if entry.dtype != "int8":
                    raise R8rkFormatError(f"{entry.name}: quantized section is not int8")
                if entry.core not in (0, 1, 2) or entry.core < 0:
                    raise R8rkFormatError(f"{entry.name}: bad core {entry.core}")
                if len(entry.dims) != 4 or entry.dims[2] != 32 or entry.dims[3] != 32:
                    raise R8rkFormatError(
                        f"{entry.name}: expected (N/32,K/32,32,32), got {entry.dims}"
                    )
                n_sub = entry.dims[0] * 32
                k_full = entry.dims[1] * 32
                if entry.n_full != n_sub * N_CORES:
                    raise R8rkFormatError(
                        f"{entry.name}: n_full={entry.n_full} != n_sub*3={n_sub * 3}"
                    )
                if entry.k_full != k_full:
                    raise R8rkFormatError(
                        f"{entry.name}: k_full={entry.k_full} != {k_full}"
                    )
                if entry.scale_nbytes != n_sub * 4:
                    raise R8rkFormatError(
                        f"{entry.name}: scale bytes {entry.scale_nbytes} != {n_sub * 4}"
                    )
                if entry.scale_offset % SECTION_ALIGN:
                    raise R8rkFormatError(f"{entry.name}: scale_offset not page aligned")
                if entry.scale_offset + entry.scale_nbytes > self.payload_bytes:
                    raise R8rkFormatError(f"{entry.name}: scales run past payload")
                spans.append((entry.scale_offset, entry.scale_nbytes, entry.name + ":scales"))
            else:
                raise R8rkFormatError(f"{entry.name}: unknown quant code {entry.quant}")

            if entry.name == "emb.f16":
                if entry.dtype != "fp16" or entry.dims != (dims.vocab_size, dims.n_embd):
                    raise R8rkFormatError("emb.f16 has the wrong dtype/shape")
            if entry.name == "deepembed.f16":
                if entry.dtype != "fp16" or entry.dims != (
                    dims.vocab_size, dims.n_layer, dims.n_embd
                ):
                    raise R8rkFormatError("deepembed.f16 has the wrong dtype/shape")
            if entry.name.endswith(".att.r_k"):
                if entry.dtype != "fp32" or entry.element_count != dims.n_embd:
                    raise R8rkFormatError(f"{entry.name}: expected {dims.n_embd} fp32 values")

        spans.sort()
        for (start_a, size_a, name_a), (start_b, _, name_b) in zip(spans, spans[1:]):
            if start_a + size_a > start_b:
                raise R8rkFormatError(f"sections overlap: {name_a} / {name_b}")

        # Every quantized matrix must have exactly one section per core and the
        # per-core tiles must agree on K/N.
        groups: dict[str, list[Entry]] = {}
        for entry in self.entries:
            if entry.quant:
                groups.setdefault(entry.base_name, []).append(entry)
        for base, members in groups.items():
            cores = sorted(entry.core for entry in members)
            if cores != list(range(N_CORES)):
                raise R8rkFormatError(f"{base}: cores {cores} != 0,1,2")
            k_values = {entry.k_full for entry in members}
            n_values = {entry.n_full for entry in members}
            sub_values = {entry.n_sub for entry in members}
            if len(k_values) != 1 or len(n_values) != 1 or len(sub_values) != 1:
                raise R8rkFormatError(f"{base}: core slices disagree on K/N")
            if next(iter(sub_values)) * N_CORES != next(iter(n_values)):
                raise R8rkFormatError(f"{base}: N split is not exact")
        expected_groups = set(quant_base_names(dims))
        if set(groups) != expected_groups:
            missing = sorted(expected_groups - set(groups))
            extra = sorted(set(groups) - expected_groups)
            raise R8rkFormatError(f"quantized matrix set mismatch; missing={missing} extra={extra}")

        missing = required_section_names(dims) - set(self.by_name)
        if missing:
            raise R8rkFormatError(f"missing required sections: {sorted(missing)[:8]}")
        expected_ffn = dims.n_embd, dims.ffn_hidden
        ffn_key = self.by_name[f"{layer_prefix(0)}.ffn.key.w.c0"]
        if (ffn_key.k_full, ffn_key.n_full) != expected_ffn:
            raise R8rkFormatError("ffn.key.w K/N disagree with ffn_hidden")
        head = self.by_name[f"{HEAD_BASE}.c0"]
        if (head.k_full, head.n_full) != (dims.n_embd, dims.vocab_size):
            raise R8rkFormatError("head.w K/N disagree with vocab_size/n_embd")

    def _hash_region_into(self, digest, offset: int, size: int) -> None:
        self._stream.seek(self.payload_offset + offset)
        remaining = size
        while remaining:
            block = self._stream.read(min(remaining, 8 * 1024 * 1024))
            if not block:
                raise R8rkFormatError("unexpected EOF while hashing")
            digest.update(block)
            remaining -= len(block)

    def verify_checksums(self) -> None:
        for entry in self.entries:
            digest = hashlib.sha256()
            self._hash_region_into(digest, entry.data_offset, entry.nbytes)
            if entry.scale_nbytes:
                self._hash_region_into(digest, entry.scale_offset, entry.scale_nbytes)
            if digest.digest() != entry.checksum:
                raise R8rkFormatError(f"checksum mismatch for section {entry.name!r}")

    # -- reading ------------------------------------------------------------

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.close()

    def __enter__(self) -> "R8rkReader":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def entry(self, name: str) -> Entry:
        try:
            return self.by_name[name]
        except KeyError as exc:
            raise R8rkFormatError(f"missing section {name!r}") from exc

    def read_array(self, entry: Entry | str) -> np.ndarray:
        if isinstance(entry, str):
            entry = self.entry(entry)
        self._stream.seek(self.payload_offset + entry.data_offset)
        raw = self._stream.read(entry.nbytes)
        if len(raw) != entry.nbytes:
            raise R8rkFormatError(f"truncated data for {entry.name!r}")
        return np.frombuffer(raw, dtype=NP_DTYPE[entry.dtype]).reshape(entry.dims).copy()

    def read_scales(self, entry: Entry | str) -> np.ndarray:
        if isinstance(entry, str):
            entry = self.entry(entry)
        if not entry.scale_nbytes:
            raise R8rkFormatError(f"{entry.name!r} has no scales")
        self._stream.seek(self.payload_offset + entry.scale_offset)
        raw = self._stream.read(entry.scale_nbytes)
        if len(raw) != entry.scale_nbytes:
            raise R8rkFormatError(f"truncated scales for {entry.name!r}")
        return np.frombuffer(raw, dtype=np.float32).copy()

    def read_quant_matrix(self, base: str) -> tuple[np.ndarray, np.ndarray]:
        """Assemble the 3 pre-packed core slices back to ``[K,N]`` int8 + scales."""
        parts: list[np.ndarray] = []
        scales: list[np.ndarray] = []
        for core in range(N_CORES):
            entry = self.entry(f"{base}.c{core}")
            packed = self.read_array(entry)
            parts.append(unpack_b_native_int8(packed))
            scales.append(self.read_scales(entry))
        q = np.concatenate(parts, axis=1)
        scale = np.concatenate(scales)
        if q.shape[1] != entry.n_full or q.shape[0] != entry.k_full:
            raise R8rkFormatError(f"{base}: reassembled shape {q.shape} is wrong")
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise R8rkFormatError(f"{base}: invalid weight scales")
        return q, scale.astype(np.float32)

    def read_rows(self, name: str, ids: Iterable[int]) -> np.ndarray:
        """Read selected rows of a row-major 3-D table (emb / deepembed)."""
        entry = self.entry(name)
        if len(entry.dims) != 2 and len(entry.dims) != 3:
            raise R8rkFormatError(f"{name!r} is not a row table")
        row_shape = entry.dims[1:]
        row_bytes = int(np.prod(row_shape)) * entry.itemsize
        ids = [int(i) for i in ids]
        out = np.empty((len(ids),) + row_shape, dtype=NP_DTYPE[entry.dtype])
        for index, row_id in enumerate(ids):
            if not 0 <= row_id < entry.dims[0]:
                raise R8rkFormatError(f"{name}: row id {row_id} out of range")
            self._stream.seek(
                self.payload_offset + entry.data_offset + row_id * row_bytes
            )
            raw = self._stream.read(row_bytes)
            if len(raw) != row_bytes:
                raise R8rkFormatError(f"{name}: truncated row {row_id}")
            out[index] = np.frombuffer(raw, dtype=NP_DTYPE[entry.dtype]).reshape(row_shape)
        return out


# ---------------------------------------------------------------------------
# Providers + the single shared forward implementation
# ---------------------------------------------------------------------------

class Provider:
    """Everything ``forward_one`` needs, independent of storage backend."""

    dims: ModelDims

    def emb_row(self, token_id: int) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def small(self, name: str) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def linear(self, base: str, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def deep_row(self, token_id: int) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError


class DictProvider(Provider):
    """fp32 reference provider used by ``selftest`` (no quantization)."""

    def __init__(
        self,
        dims: ModelDims,
        small: dict[str, np.ndarray],
        emb: np.ndarray,
        deep: np.ndarray,
        activation_clip_alpha: float = 1.0,
    ) -> None:
        self.dims = dims
        self._small = {
            name: torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
            for name, value in small.items()
        }
        self._emb = torch.from_numpy(np.ascontiguousarray(emb, dtype=np.float32))
        self._deep = torch.from_numpy(np.ascontiguousarray(deep, dtype=np.float32))
        self.activation_clip_alpha = float(activation_clip_alpha)

    def emb_row(self, token_id: int) -> torch.Tensor:
        return self._emb[token_id]

    def small(self, name: str) -> torch.Tensor:
        return self._small[name]

    def linear(self, base: str, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.float32) @ self._small[base]

    def deep_row(self, token_id: int) -> torch.Tensor:
        return self._deep[token_id]


@dataclass
class QuantMatrix:
    q: torch.Tensor      # int32 [K, N]
    scale: torch.Tensor  # fp32 [N]


class FileProvider(Provider):
    """Backs the Fake-W8A8 gate with data read back from the `.r8rk` file.

    ``collect_stats`` records, per big matrix and per token, the pre-clip
    activation amax, the amax actually quantized, the fraction of INT8 codes
    equal to zero and the fraction saturated at |q| == 127.  The counters are
    read *after* ``qa`` has been produced and are never fed back into the
    matmul, so enabling them cannot change the Fake forward (asserted by the
    export neutrality re-check and by ``selftest``).
    """

    def __init__(
        self,
        reader: R8rkReader,
        activation_clip_alpha: float = 1.0,
        collect_stats: bool = True,
    ) -> None:
        self.reader = reader
        self.dims = reader.dims
        self.activation_clip_alpha = float(activation_clip_alpha)
        self.collect_stats = bool(collect_stats)
        # base -> list of (amax_pre_clip, amax_quantized, zero_frac, sat_frac)
        self._act_records: dict[str, list[tuple[float, float, float, float]]] = {}
        self._small: dict[str, torch.Tensor] = {}
        for name in small_section_names(self.dims):
            array = reader.read_array(name)
            self._small[name] = torch.from_numpy(array.astype(np.float32))
        self._head_small = {
            name: torch.from_numpy(reader.read_array(name).astype(np.float32))
            for name in ("ln_out.weight", "ln_out.bias")
        }
        self._quant: dict[str, QuantMatrix] = {}
        for base in quant_base_names(self.dims):
            q, scale = reader.read_quant_matrix(base)
            self._quant[base] = QuantMatrix(
                q=torch.from_numpy(q.astype(np.int32)),
                scale=torch.from_numpy(scale.copy()),
            )
        self.deepembed_vocab = reader.entry("deepembed.f16").dims[0]

    def emb_row(self, token_id: int) -> torch.Tensor:
        rows = self.reader.read_rows("emb.f16", [token_id])
        return torch.from_numpy(rows[0].astype(np.float32))

    def small(self, name: str) -> torch.Tensor:
        if name in self._small:
            return self._small[name]
        return self._head_small[name]

    def linear(self, base: str, x: torch.Tensor) -> torch.Tensor:
        matrix = self._quant[base]
        x32 = x.to(torch.float32)
        pre_clip_amax = float(x32.detach().abs().max())
        if self.activation_clip_alpha < 1.0 and pre_clip_amax > 0.0:
            limit = pre_clip_amax * self.activation_clip_alpha
            x32 = x32.clamp(-limit, limit)
        qa, scale = quantize_activation(x32)
        acc = torch.matmul(qa, matrix.q)  # exact INT32
        if self.collect_stats:
            used_amax = float(x32.detach().abs().max())
            zero_frac = float((qa == 0).to(torch.float32).mean())
            sat_frac = float((qa.abs() == 127).to(torch.float32).mean())
            self._act_records.setdefault(base, []).append(
                (pre_clip_amax, used_amax, zero_frac, sat_frac)
            )
        return acc.to(torch.float32) * scale * matrix.scale

    def deep_row(self, token_id: int) -> torch.Tensor:
        rows = self.reader.read_rows("deepembed.f16", [token_id])
        return torch.from_numpy(rows[0].astype(np.float32))

    def activation_stats(self) -> dict[str, dict]:
        return summarize_activation_stats(self._act_records)


def summarize_activation_stats(
    records: dict[str, list[tuple[float, float, float, float]]],
) -> dict[str, dict]:
    """Aggregate per-token activation observations into JSON-safe summaries."""
    per_matrix: dict[str, dict] = {}
    for base, rows in records.items():
        values = np.asarray(rows, dtype=np.float64)
        amax = values[:, 0]
        used = values[:, 1]
        zero = values[:, 2]
        sat = values[:, 3]
        per_matrix[base] = {
            "calls": int(len(rows)),
            "amax_min": float(np.min(amax)),
            "amax_median": float(np.median(amax)),
            "amax_p95": float(np.percentile(amax, 95)),
            "amax_max": float(np.max(amax)),
            "amax_quantized_max": float(np.max(used)),
            "zero_frac_mean": float(np.mean(zero)),
            "zero_frac_max": float(np.max(zero)),
            "sat_frac_mean": float(np.mean(sat)),
            "sat_frac_max": float(np.max(sat)),
        }
    return per_matrix


def ffn_value_stats(per_matrix: dict[str, dict], dims: ModelDims) -> list[dict]:
    rows: list[dict] = []
    for layer in range(dims.n_layer):
        base = f"{layer_prefix(layer)}.ffn.value.w"
        entry = dict(per_matrix.get(base, {}))
        entry["layer"] = layer
        entry["matrix"] = base
        rows.append(entry)
    return rows


def attention_g_gate(
    xg: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor
) -> torch.Tensor:
    """M0 verbatim: ``sigmoid(xg @ g1) @ g2`` — sigmoid BEFORE the g2 matmul.

    The initial M1 draft applied sigmoid to ``(xg @ g1) @ g2`` by mistake; the
    tiny self-test below pins this ordering down.
    """
    return torch.sigmoid(xg @ g1) @ g2


def initial_state(dims: ModelDims, dtype: torch.dtype = torch.float32) -> list[torch.Tensor]:
    state: list[torch.Tensor] = []
    for _ in range(dims.n_layer):
        state.extend([
            torch.zeros(dims.n_embd, dtype=dtype),
            torch.zeros((dims.n_head, dims.head_size, dims.head_size), dtype=torch.float32),
            torch.zeros(dims.n_embd, dtype=dtype),
        ])
    return state


@torch.inference_mode()
def forward_one(
    provider: Provider,
    token_id: int,
    state: list[torch.Tensor],
    capture: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor] | None]:
    """One RWKV-8 step, structurally identical to M0 ``ref_torch.forward_one``.

    Only the seven large projections and the two lookup tables are routed
    through the provider; every other operation is the M0 fp32 expression.
    """
    dims = provider.dims
    e, h, hs = dims.n_embd, dims.n_head, dims.head_size
    x = provider.emb_row(token_id)
    v_first = torch.empty_like(x)
    hidden: list[torch.Tensor] | None = [] if capture else None
    deep = provider.deep_row(token_id)

    for layer in range(dims.n_layer):
        p = layer_prefix(layer)
        att, ffn = p + ".att", p + ".ffn"
        block_input = x
        xx = F.layer_norm(x, (e,), weight=provider.small(p + ".ln1.w"),
                          bias=provider.small(p + ".ln1.b"))
        att_input = xx
        shift = state[layer * 3] - xx
        xr = xx + shift * provider.small(att + ".x_r")
        xw = xx + shift * provider.small(att + ".x_w")
        xk = xx + shift * provider.small(att + ".x_k")
        xv = xx + shift * provider.small(att + ".x_v")
        xa = xx + shift * provider.small(att + ".x_a")
        xg = xx + shift * provider.small(att + ".x_g")

        r = provider.linear(att + ".receptance.w", xr)
        w = torch.tanh(xw @ provider.small(att + ".w1")) @ provider.small(att + ".w2")
        k = provider.linear(att + ".key.w", xk)
        v = provider.linear(att + ".value.w", xv)
        a = torch.sigmoid(
            provider.small(att + ".a0")
            + (xa @ provider.small(att + ".a1")) @ provider.small(att + ".a2")
        )
        g = attention_g_gate(
            xg, provider.small(att + ".g1"), provider.small(att + ".g2")
        )

        kk = F.normalize(
            (k * provider.small(att + ".k_k")).view(h, hs), p=2.0, dim=-1
        ).view(e)
        k = k * (1 + (a - 1) * provider.small(att + ".k_a"))
        if layer == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(
                provider.small(att + ".v0")
                + (xv @ provider.small(att + ".v1")) @ provider.small(att + ".v2")
            )
        decay = torch.exp(
            -0.606531 * torch.sigmoid((provider.small(att + ".w0") + w).float())
        )
        state_matrix = state[layer * 3 + 1]
        vk = v.view(h, hs, 1) @ k.view(h, 1, hs)
        ab = (-kk).view(h, hs, 1) @ (kk * a).view(h, 1, hs)
        state_matrix = (
            state_matrix * decay.view(h, 1, hs)
            + state_matrix @ ab.float()
            + vk.float()
        )
        state[layer * 3 + 1] = state_matrix
        xx = state_matrix.to(dtype=x.dtype).bmm(r.view(h, hs, 1)).view(e)
        xx = F.group_norm(
            xx.view(1, e), h,
            weight=provider.small(att + ".ln_x.w"),
            bias=provider.small(att + ".ln_x.b"),
            eps=FFN_EPS,
        ).view(e)
        xx = xx + (
            (r * k * provider.small(att + ".r_k")).view(h, hs).sum(-1, keepdim=True)
            * v.view(h, hs)
        ).view(e)
        x = block_input + provider.linear(att + ".output.w", xx * g)
        state[layer * 3] = att_input

        xx = F.layer_norm(x, (e,), weight=provider.small(p + ".ln2.w"),
                          bias=provider.small(p + ".ln2.b"))
        ffn_input = xx
        ffn_key = xx + (state[layer * 3 + 2] - xx) * provider.small(ffn + ".x_k")
        activation = torch.relu(provider.linear(ffn + ".key.w", ffn_key)) ** 2
        ffn_out = provider.linear(ffn + ".value.w", activation) * deep[layer]
        x = x + ffn_out
        state[layer * 3 + 2] = ffn_input
        if hidden is not None:
            hidden.append(x.detach().clone())

    logits = provider.linear(
        HEAD_BASE,
        F.layer_norm(
            x, (e,),
            weight=provider.small("ln_out.weight"), bias=provider.small("ln_out.bias"),
        ),
    )
    return logits, state, hidden


def run_prompt_and_greedy(
    provider: Provider,
    prompt_ids: Sequence[int],
    n_greedy: int = GATE_GREEDY_TOKENS,
) -> tuple[np.ndarray, list[int]]:
    """Feed the prompt, return first-step logits and the greedy continuation."""
    if not prompt_ids:
        raise ValueError("empty prompt")
    dims = provider.dims
    state = initial_state(dims)
    logits = None
    for token_id in prompt_ids:
        logits, state, _ = forward_one(provider, int(token_id), state)
    assert logits is not None
    first_logits = logits.float().cpu().numpy()

    decode_state = [tensor.clone() for tensor in state]
    generated: list[int] = []
    decode_logits = logits
    for step in range(n_greedy):
        next_id = int(torch.argmax(decode_logits.float()).item())
        generated.append(next_id)
        if step != n_greedy - 1:
            decode_logits, decode_state, _ = forward_one(
                provider, next_id, decode_state
            )
    return first_logits, generated


# ---------------------------------------------------------------------------
# Golden files + metrics/gate
# ---------------------------------------------------------------------------

@dataclass
class Golden:
    dtype: str
    prompt_ids: list[int]
    logits: np.ndarray
    greedy_ids: list[int]
    top1: int
    path_json: Path
    path_npz: Path


def load_golden(directory: Path, dtype: str) -> Golden:
    json_path = directory / f"golden_{dtype}.json"
    npz_path = directory / f"golden_{dtype}.npz"
    if not json_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(
            f"M0 golden files missing: {json_path} / {npz_path}"
        )
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as arrays:
        logits = np.asarray(arrays["first_step_logits"], dtype=np.float64)
        greedy = [int(x) for x in np.asarray(arrays["greedy_32_token_ids"]).tolist()]
        prompt_ids = [int(x) for x in np.asarray(arrays["prompt_token_ids"]).tolist()]
    if len(prompt_ids) != len(meta["prompt_token_ids"]):
        raise ValueError(f"{json_path}: prompt id mismatch with npz")
    return Golden(
        dtype=dtype,
        prompt_ids=prompt_ids,
        logits=logits,
        greedy_ids=greedy,
        top1=int(np.argmax(logits)),
        path_json=json_path,
        path_npz=npz_path,
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    denominator = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a64, b64) / denominator)


def compare_against_golden(
    logits: np.ndarray, generated: Sequence[int], golden: Golden
) -> dict:
    logits64 = np.asarray(logits, dtype=np.float64)
    top10 = np.argsort(-logits64)[:10].tolist()
    golden_top10 = np.argsort(-golden.logits)[:10].tolist()
    return {
        "dtype": golden.dtype,
        "cosine": cosine_similarity(logits64, golden.logits),
        "max_abs_diff": float(np.max(np.abs(logits64 - golden.logits))),
        "mean_abs_diff": float(np.mean(np.abs(logits64 - golden.logits))),
        "top1_model": int(np.argmax(logits64)),
        "top1_golden": golden.top1,
        "top1_match": bool(int(np.argmax(logits64)) == golden.top1),
        "top10_overlap": len(set(top10) & set(golden_top10)),
        "greedy_model": [int(x) for x in generated],
        "greedy_golden": list(golden.greedy_ids),
        "greedy_match": bool(list(map(int, generated)) == list(golden.greedy_ids)),
        "greedy_prefix_match": _prefix_match(generated, golden.greedy_ids),
    }


def _prefix_match(a: Sequence[int], b: Sequence[int]) -> int:
    count = 0
    for left, right in zip(a, b):
        if int(left) != int(right):
            break
        count += 1
    return count


def evaluate_gate(metrics_fp32: dict, metrics_fp16: dict, cosine_min: float) -> dict:
    checks = {
        "cosine_vs_fp32": metrics_fp32["cosine"] >= cosine_min,
        "top1_vs_fp32": metrics_fp32["top1_match"],
        "greedy_vs_fp32": metrics_fp32["greedy_match"],
        "greedy_vs_fp16": metrics_fp16["greedy_match"],
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "cosine_min": cosine_min,
        "cosine_vs_fp32": metrics_fp32["cosine"],
        "cosine_vs_fp16": metrics_fp16["cosine"],
        "top1_vs_fp32": metrics_fp32["top1_model"],
    }


# ---------------------------------------------------------------------------
# Build sections from M0 weights
# ---------------------------------------------------------------------------

def build_sections(
    dims: ModelDims,
    lookup: Callable[[str], np.ndarray],
    emb_fp32: np.ndarray,
    deep_fp16: np.ndarray,
    activation_clip_alpha: float = 1.0,
) -> list[Section]:
    """Create every `.r8rk` section.  ``lookup`` is keyed by section base name."""
    dims.validate()
    if tuple(emb_fp32.shape) != (dims.vocab_size, dims.n_embd):
        raise ValueError(f"emb shape {emb_fp32.shape} is unexpected")
    if tuple(deep_fp16.shape) != (dims.vocab_size, dims.n_layer, dims.n_embd):
        raise ValueError(f"deepembed shape {deep_fp16.shape} is unexpected")
    if deep_fp16.dtype != np.float16:
        raise ValueError("deepembed must already be fp16")

    sections: list[Section] = []
    sections.append(Section(
        "emb.f16", "fp16", np.ascontiguousarray(emb_fp32, dtype=np.float16)
    ))
    sections.append(Section(
        "deepembed.f16", "fp16", deep_fp16
    ))
    for name in ("ln_out.weight", "ln_out.bias"):
        array = np.ascontiguousarray(lookup(name), dtype=np.float32)
        sections.append(Section(name, "fp32", array))

    for layer in range(dims.n_layer):
        p = layer_prefix(layer)
        for suffix in SMALL_SUFFIXES:
            array = np.ascontiguousarray(lookup(f"{p}.{suffix}"), dtype=np.float32)
            sections.append(Section(f"{p}.{suffix}", "fp32", array))

    for layer in range(dims.n_layer):
        p = layer_prefix(layer)
        for suffix in QUANT_SUFFIXES:
            base = f"{p}.{suffix}"
            weight = np.ascontiguousarray(lookup(base), dtype=np.float32)
            sections.extend(_quantized_sections(base, weight))

    head = np.ascontiguousarray(lookup(HEAD_BASE), dtype=np.float32)
    sections.extend(_quantized_sections(HEAD_BASE, head))
    return sections


def _quantized_sections(base: str, weight: np.ndarray) -> list[Section]:
    k, n = weight.shape
    if n % N_CORES or (n // N_CORES) % 32:
        raise ValueError(f"{base}: N={n} is not split-friendly for {N_CORES} cores")
    if k % 32:
        raise ValueError(f"{base}: K={k} is not 32-aligned")
    q, scale = quantize_sym_per_output_channel(weight)
    n_sub = n // N_CORES
    out: list[Section] = []
    for core in range(N_CORES):
        lo, hi = core * n_sub, (core + 1) * n_sub
        packed = pack_b_native_int8(q[:, lo:hi])
        out.append(Section(
            f"{base}.c{core}", "int8", packed,
            quant=1, core=core, k_full=k, n_full=n, scales=scale[lo:hi],
        ))
    return out


def make_m0_lookup(weights: dict[str, torch.Tensor]) -> Callable[[str], np.ndarray]:
    def lookup(name: str) -> np.ndarray:
        key = section_ref_key(name)
        if key not in weights:
            raise KeyError(f"checkpoint is missing {key!r} (for section {name!r})")
        tensor = weights[key]
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        return tensor.numpy()

    return lookup


# ---------------------------------------------------------------------------
# Export pipeline
# ---------------------------------------------------------------------------

def load_ref_module():
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import ref_torch  # noqa: WPS433 (local M0 module)
    return ref_torch


def export(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    golden_dir = Path(args.golden)
    golden_fp32 = load_golden(golden_dir, "fp32")
    golden_fp16 = load_golden(golden_dir, "fp16")
    if golden_fp32.prompt_ids != golden_fp16.prompt_ids:
        raise ValueError("M0 fp32/fp16 prompt token ids disagree")

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    out_path = Path(args.out)

    dims = ModelDims()
    dims.validate()
    for token_id in golden_fp32.prompt_ids:
        if not 0 <= token_id < dims.vocab_size:
            raise ValueError(f"prompt token {token_id} outside vocab")

    ref_torch = load_ref_module()
    started = time.perf_counter()
    print(f"[export] loading {model_path} as fp32 (M0 loader)", flush=True)
    weights = ref_torch.load_model(model_path, torch.float32)
    print(f"[export] loaded in {time.perf_counter() - started:.1f}s", flush=True)

    for key, expected in (
        ("emb.weight", (dims.vocab_size, dims.n_embd)),
        ("head.weight", (dims.n_embd, dims.vocab_size)),
        ("blocks.0.ffn.key.weight", (dims.n_embd, dims.ffn_hidden)),
    ):
        shape = tuple(weights[key].shape)
        if shape != expected:
            raise ValueError(f"{key}: shape {shape} != {expected}")

    # DeepEmbed: pop the 12 fp32 tables into one contiguous fp16 [V, L, E]
    # segment (layer-major inner), so a token's 12 vectors are adjacent.
    deep = np.empty((dims.vocab_size, dims.n_layer, dims.n_embd), dtype=np.float16)
    for layer in range(dims.n_layer):
        key = f"blocks.{layer}.ffn.enn.weight"
        table = weights.pop(key)
        deep[:, layer, :] = table.numpy().astype(np.float16)
        del table
    emb_fp32 = weights["emb.weight"].numpy()

    lookup = make_m0_lookup(weights)
    print("[export] quantizing large matrices and packing NATIVE tiles", flush=True)
    sections = build_sections(
        dims, lookup, emb_fp32, deep,
        activation_clip_alpha=float(args.act_clip_alpha),
    )
    del deep
    counts: dict[str, int] = {}
    for section in sections:
        counts[section.dtype] = counts.get(section.dtype, 0) + 1

    source = {
        "model": model_path.name,
        "model_sha256": sha256_file(model_path),
        "m0_golden": {
            "dir": str(golden_dir),
            "fp32_json_sha256": sha256_file(golden_fp32.path_json),
            "fp32_npz_sha256": sha256_file(golden_fp32.path_npz),
            "fp16_json_sha256": sha256_file(golden_fp16.path_json),
            "fp16_npz_sha256": sha256_file(golden_fp16.path_npz),
        },
        "prompt": PROMPT,
        "prompt_token_ids": golden_fp32.prompt_ids,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "hf_repository_revision": "78311ff93e337869d2d29e3cd6ef89b57649fa17",
    }
    meta_extra = {
        "source": source,
        "activation_clip_alpha": float(args.act_clip_alpha),
        "section_counts": counts,
        "emb_ln0_fused": True,
        "notes": [
            "M1 only: no C++ engine, no RKNN runtime, no on-device claim.",
            "R/K/V are exported as three separate 768x768 matrices; M0's "
            "xr/xk/xv differ, so a single fused 768->2304 GEMM would not be "
            "algebraically equivalent.",
            "Activation quantization is dynamic per token; no calibration "
            "data was used and no generalisation is claimed.",
        ],
    }
    print(f"[export] writing {out_path}", flush=True)
    written = write_r8rk(out_path, dims, sections, meta_extra)
    del sections, lookup, weights, emb_fp32
    gc.collect()

    file_sha = sha256_file(out_path)
    print(
        f"[export] wrote {written['bytes'] / 1e6:.1f} MB, "
        f"sections={written['n_sections']} ({counts}), sha256={file_sha}",
        flush=True,
    )

    print("[export] round-trip open + checksum verification", flush=True)
    reader = R8rkReader(out_path, check_checksums=True)
    verify_pack_roundtrip(reader)
    reader.close()

    report: dict = {
        "format": "r8rk", "version": FORMAT_VERSION, "file": str(out_path),
        "file_bytes": written["bytes"], "file_sha256": file_sha,
        "n_sections": written["n_sections"], "section_counts": counts,
        "source": source,
    }

    if args.skip_forward:
        print("[export] --skip-forward: gate not evaluated", flush=True)
        report["gate"] = {"evaluated": False}
    else:
        print("[export] Fake-W8A8 forward from the written file", flush=True)
        reader = R8rkReader(out_path, check_checksums=False)
        try:
            provider = FileProvider(
                reader, activation_clip_alpha=float(args.act_clip_alpha),
                collect_stats=True,
            )
            forward_started = time.perf_counter()
            logits, generated = run_prompt_and_greedy(provider, golden_fp32.prompt_ids)
            elapsed = time.perf_counter() - forward_started
            act_summary = provider.activation_stats()
            del provider
            gc.collect()

            neutrality: dict = {"checked": False}
            if not args.no_stats_recheck:
                # Observations must be read-only: repeat the identical forward
                # with statistics disabled and require bit-identical logits.
                provider_plain = FileProvider(
                    reader, activation_clip_alpha=float(args.act_clip_alpha),
                    collect_stats=False,
                )
                logits_plain, generated_plain = run_prompt_and_greedy(
                    provider_plain, golden_fp32.prompt_ids
                )
                del provider_plain
                gc.collect()
                neutrality = {
                    "checked": True,
                    "logits_bit_identical": bool(np.array_equal(logits, logits_plain)),
                    "greedy_identical": list(generated) == list(generated_plain),
                }
        finally:
            reader.close()
        metrics_fp32 = compare_against_golden(logits, generated, golden_fp32)
        metrics_fp16 = compare_against_golden(logits, generated, golden_fp16)
        gate = evaluate_gate(metrics_fp32, metrics_fp16, float(args.cos_threshold))
        report.update({
            "gate": gate,
            "metrics_fp32": metrics_fp32,
            "metrics_fp16": metrics_fp16,
            "forward_seconds": round(elapsed, 3),
            "activation_stats": {
                "definitions": {
                    "amax": "per-token max(|x|) of the activation entering the "
                            "W8A8 matmul, BEFORE any clipping",
                    "zero_frac": "fraction of INT8 activation codes equal to 0",
                    "sat_frac": "fraction of INT8 activation codes saturated at |q|=127",
                    "calls": "number of forward calls observed per matrix",
                },
                "per_matrix": act_summary,
                "ffn_value_per_layer": ffn_value_stats(act_summary, dims),
            },
            "stats_neutrality": neutrality,
        })
        _print_gate(metrics_fp32, metrics_fp16, gate, elapsed)
        _print_ffn_value_stats(act_summary, dims)
        if neutrality.get("checked"):
            ok = neutrality["logits_bit_identical"] and neutrality["greedy_identical"]
            print(
                f"  activation stats neutrality: logits_bit_identical="
                f"{neutrality['logits_bit_identical']} greedy_identical="
                f"{neutrality['greedy_identical']} {'PASS' if ok else 'FAIL'}"
            )
            if not ok:
                print("[export] STATS NEUTRALITY CHECK FAILED", flush=True)
                return 3
        if args.report:
            Path(args.report).write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"[export] report -> {args.report}", flush=True)
        if not gate["pass"]:
            print("[export] GATE FAILED", flush=True)
            return 2
    if args.report and args.skip_forward:
        Path(args.report).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print("[export] OK", flush=True)
    return 0


def _print_ffn_value_stats(per_matrix: dict[str, dict], dims: ModelDims) -> None:
    """Print the relu^2 -> ffn.value.w activation figures that risk the gate."""
    print("  relu^2 -> ffn.value.w activation stats (per token, INT8 per-tensor):")
    print("   layer  amax_med    amax_p95   amax_max   zero_frac  sat_frac")
    for entry in ffn_value_stats(per_matrix, dims):
        if not entry or "calls" not in entry:
            print(f"   {entry['layer']:>5}  (no observations)")
            continue
        print(
            f"   {entry['layer']:>5}  {entry['amax_median']:<11.5g} "
            f"{entry['amax_p95']:<10.5g} {entry['amax_max']:<10.5g} "
            f"{entry['zero_frac_mean']:<10.5f} {entry['sat_frac_mean']:.5f}"
        )


def _print_gate(metrics_fp32: dict, metrics_fp16: dict, gate: dict, seconds: float) -> None:
    for label, metrics in (("fp32", metrics_fp32), ("fp16", metrics_fp16)):
        print(
            f"  vs M0 {label}: cosine={metrics['cosine']:.9f} "
            f"max_abs={metrics['max_abs_diff']:.5f} "
            f"top1={metrics['top1_model']} (golden {metrics['top1_golden']}, "
            f"{'match' if metrics['top1_match'] else 'MISMATCH'}) "
            f"top10_overlap={metrics['top10_overlap']} "
            f"greedy_match={metrics['greedy_match']} "
            f"(prefix {metrics['greedy_prefix_match']}/32)"
        )
    status = "PASS" if gate["pass"] else "FAIL"
    print(
        f"  gate {status} (cosine>={gate['cosine_min']}, top1, greedy 32) "
        f"in {seconds:.1f}s"
    )


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------

def verify_pack_roundtrip(reader: R8rkReader) -> None:
    for base in quant_base_names(reader.dims):
        for core in range(N_CORES):
            entry = reader.entry(f"{base}.c{core}")
            packed = reader.read_array(entry)
            q = unpack_b_native_int8(packed)
            if q.shape != (entry.k_full, entry.n_sub):
                raise R8rkFormatError(f"{entry.name}: unpacked shape {q.shape}")
            repacked = pack_b_native_int8(q)
            if not np.array_equal(repacked, packed):
                raise R8rkFormatError(f"{entry.name}: NATIVE pack/unpack differs")


def _verify_against_model(reader: R8rkReader, model_path: Path, check_deep: bool) -> dict:
    """Re-derive every section from the checkpoint and compare bit-for-bit."""
    ref_torch = load_ref_module()
    print(f"[verify] reloading {model_path} as fp32", flush=True)
    weights = ref_torch.load_model(model_path, torch.float32)

    # Small fp32 sections must be byte-identical.
    for name in small_section_names(reader.dims):
        expected = weights[section_ref_key(name)].numpy()
        actual = reader.read_array(name)
        if not np.array_equal(actual, expected):
            raise R8rkFormatError(f"{name}: file values differ from the checkpoint")
    for name in ("ln_out.weight", "ln_out.bias"):
        if not np.array_equal(reader.read_array(name), weights[name].numpy()):
            raise R8rkFormatError(f"{name}: file values differ from the checkpoint")

    # emb is fp16 of the ln0-fused fp32 table (M0 loader already fused it).
    emb_expected = weights["emb.weight"].numpy().astype(np.float16)
    if not np.array_equal(reader.read_array("emb.f16"), emb_expected):
        raise R8rkFormatError("emb.f16 values differ from the checkpoint")

    # Quantized matrices: recompute q/scale/tiles and compare exactly.
    for base in quant_base_names(reader.dims):
        weight = weights[section_ref_key(base)].numpy()
        q, scale = quantize_sym_per_output_channel(weight)
        n_sub = q.shape[1] // N_CORES
        for core in range(N_CORES):
            entry = reader.entry(f"{base}.c{core}")
            packed = reader.read_array(entry)
            expected_tile = pack_b_native_int8(q[:, core * n_sub:(core + 1) * n_sub])
            if not np.array_equal(packed, expected_tile):
                raise R8rkFormatError(f"{entry.name}: int8 tile differs")
            if not np.array_equal(
                reader.read_scales(entry), scale[core * n_sub:(core + 1) * n_sub]
            ):
                raise R8rkFormatError(f"{entry.name}: scales differ")

    if check_deep:
        deep_expected = np.empty(
            (reader.dims.vocab_size, reader.dims.n_layer, reader.dims.n_embd),
            dtype=np.float16,
        )
        for layer in range(reader.dims.n_layer):
            key = f"blocks.{layer}.ffn.enn.weight"
            deep_expected[:, layer, :] = weights[key].numpy().astype(np.float16)
        if not np.array_equal(reader.read_array("deepembed.f16"), deep_expected):
            raise R8rkFormatError("deepembed.f16 values differ from the checkpoint")
        del deep_expected

    del weights
    gc.collect()
    return {"model_checked": True, "deepembed_checked": bool(check_deep)}


def verify(args: argparse.Namespace) -> int:
    path = Path(args.file)
    print(f"[verify] {path}", flush=True)
    reader = R8rkReader(path, check_checksums=True)
    try:
        verify_pack_roundtrip(reader)
        info = _verify_against_model(reader, Path(args.model), not args.no_deep) \
            if args.model else {"model_checked": False}
    finally:
        reader.close()
    print(
        f"[verify] PASS sections={len(reader.entries)} "
        f"payload={reader.payload_bytes / 1e6:.1f} MB "
        f"sha256={sha256_file(path)}"
    )
    for key, value in info.items():
        print(f"[verify] {key}={value}")
    return 0


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------

def _human_bytes(value: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{value} B"
        value /= 1024.0
    return f"{value:.1f} GiB"


def inspect(args: argparse.Namespace) -> int:
    path = Path(args.file)
    reader = R8rkReader(path, check_checksums=bool(args.checksums))
    try:
        dims = reader.dims
        groups: dict[str, list[Entry]] = {}
        for entry in reader.entries:
            key = entry.base_name if entry.quant else entry.name
            groups.setdefault(key, []).append(entry)
        totals: dict[str, int] = {}
        for entry in reader.entries:
            totals[entry.dtype] = totals.get(entry.dtype, 0) + entry.nbytes + entry.scale_nbytes
        summary = {
            "file": str(path),
            "file_bytes": reader.file_bytes,
            "file_sha256": sha256_file(path),
            "version": reader.version,
            "flags": reader.flags,
            "dims": dims.as_dict(),
            "n_cores": N_CORES,
            "n_sections": len(reader.entries),
            "n_logical_tensors": len(groups),
            "payload_offset": reader.payload_offset,
            "payload_bytes": reader.payload_bytes,
            "header_bytes": reader.header_bytes,
            "page_alignment": SECTION_ALIGN,
            "bytes_by_dtype": totals,
            "bytes_by_dtype_human": {k: _human_bytes(v) for k, v in totals.items()},
            "checksums_verified": bool(args.checksums),
            "meta": reader.meta,
        }
        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0
        print(f"file        : {path}")
        print(f"size        : {_human_bytes(reader.file_bytes)} ({reader.file_bytes} B)")
        print(f"sha256      : {summary['file_sha256']}")
        print(f"version     : {reader.version}   flags=0x{reader.flags:x}")
        print(f"dims        : {dims.as_dict()}")
        print(f"cores       : {N_CORES} (N split)   alignment={SECTION_ALIGN}")
        print(
            f"sections    : {len(reader.entries)} entries / {len(groups)} logical tensors"
        )
        print(f"payload     : {_human_bytes(reader.payload_bytes)}")
        for name in sorted(totals):
            print(f"  {name:<5}: {_human_bytes(totals[name])}")
        if args.sections:
            print("\nname                          dtype  dims                 "
                  "core  quant  bytes       scales")
            for entry in reader.entries:
                print(
                    f"{entry.name:<29} {entry.dtype:<6} {str(entry.dims):<20} "
                    f"{entry.core:>4}  {entry.quant:>5}  {entry.nbytes:>10}  "
                    f"{entry.scale_nbytes:>8}"
                )
        print("\nmeta.quantization:")
        print(json.dumps(reader.meta.get("quantization", {}), indent=2))
        print("meta.layout:")
        print(json.dumps(reader.meta.get("layout", {}), indent=2))
        print(f"\nchecksums verified: {bool(args.checksums)}")
        return 0
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# selftest (tiny synthetic model; never touches the checkpoint)
# ---------------------------------------------------------------------------

def _tiny_dims() -> ModelDims:
    # n_embd=96 -> 3 cores of 32 columns; ffn_hidden=192 -> 3 cores of 64;
    # vocab=96 -> 3 cores of 32.  All RK3588 alignment rules are exercised.
    return ModelDims(
        vocab_size=96, n_layer=2, n_embd=96, n_head=3, head_size=32, ffn_hidden=192
    )


def _tiny_weights(dims: ModelDims, seed: int) -> tuple[dict[str, np.ndarray],
                                                      np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    e, v, ffn = dims.n_embd, dims.vocab_size, dims.ffn_hidden
    small: dict[str, np.ndarray] = {}

    def normal(shape, scale=1.0):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    small["ln_out.weight"] = (1.0 + 0.05 * normal((e,))).astype(np.float32)
    small["ln_out.bias"] = (0.01 * normal((e,))).astype(np.float32)
    for layer in range(dims.n_layer):
        p = layer_prefix(layer)
        for suffix in ("ln1.w", "ln2.w", "att.ln_x.w"):
            small[f"{p}.{suffix}"] = (1.0 + 0.05 * normal((e,))).astype(np.float32)
        for suffix in ("ln1.b", "ln2.b", "att.ln_x.b"):
            small[f"{p}.{suffix}"] = (0.01 * normal((e,))).astype(np.float32)
        for suffix in ("att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g"):
            small[f"{p}.{suffix}"] = (0.1 * normal((e,))).astype(np.float32)
        for suffix in ("att.w0", "att.a0", "att.v0", "att.k_k", "att.k_a", "ffn.x_k"):
            small[f"{p}.{suffix}"] = (0.1 * normal((e,))).astype(np.float32)
        small[f"{p}.att.w1"] = normal((e, 8), 1 / np.sqrt(e))
        small[f"{p}.att.w2"] = normal((8, e), 1 / np.sqrt(8))
        small[f"{p}.att.a1"] = normal((e, 8), 1 / np.sqrt(e))
        small[f"{p}.att.a2"] = normal((8, e), 1 / np.sqrt(8))
        small[f"{p}.att.v1"] = normal((e, 4), 1 / np.sqrt(e))
        small[f"{p}.att.v2"] = normal((4, e), 1 / np.sqrt(4))
        small[f"{p}.att.g1"] = normal((e, 16), 1 / np.sqrt(e))
        small[f"{p}.att.g2"] = normal((16, e), 1 / np.sqrt(16))
        small[f"{p}.att.r_k"] = normal((dims.n_embd,), 0.5)
        for base in (
            "att.receptance.w", "att.key.w", "att.value.w", "att.output.w",
            "ffn.key.w", "ffn.value.w",
        ):
            n = ffn if base == "ffn.key.w" else e
            k = ffn if base == "ffn.value.w" else e
            small[f"{p}.{base}"] = normal((k, n), 1 / np.sqrt(k))
    small["head.w"] = normal((e, v), 1 / np.sqrt(e))
    emb = normal((v, e), 1.0)
    deep = normal((v, dims.n_layer, e), 0.5)
    return small, emb, deep


def _copy_with_corruption(source: Path, target: Path, offset: int) -> None:
    raw = bytearray(source.read_bytes())
    raw[offset] ^= 0xFF
    target.write_bytes(bytes(raw))


def selftest(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    torch.manual_seed(int(args.seed))
    dims = _tiny_dims()
    dims.validate()
    small, emb, deep = _tiny_weights(dims, int(args.seed))

    # 1. NATIVE layout pack/unpack is byte-exact on random shapes.
    rng = np.random.default_rng(int(args.seed) + 1)
    for k, n in ((32, 32), (96, 64), (192, 96), (768, 96)):
        q = rng.integers(-127, 128, size=(k, n), dtype=np.int8)
        packed = pack_b_native_int8(q)
        if packed.shape != (n // 32, k // 32, 32, 32):
            raise AssertionError(f"bad NATIVE shape {packed.shape}")
        if not np.array_equal(unpack_b_native_int8(packed), q):
            raise AssertionError("NATIVE pack/unpack is not lossless")
    print("[selftest] NATIVE pack/unpack lossless")

    # 2. Quantization error is bounded (sanity, not a quality claim).
    w = rng.standard_normal((192, 96)).astype(np.float32)
    q, scale = quantize_sym_per_output_channel(w)
    deq = q.astype(np.float32) * scale[None, :]
    rel = float(np.linalg.norm(w - deq) / np.linalg.norm(w))
    if rel > 0.01:
        raise AssertionError(f"per-channel quant relative error too large: {rel}")
    print(f"[selftest] per-channel int8 relative error {rel:.5f}")

    # 2b. Attention `g` ordering must match M0: sigmoid(xg @ g1) @ g2,
    # not sigmoid((xg @ g1) @ g2).  Uses the exact helper forward_one calls.
    e = dims.n_embd
    xg_t = torch.from_numpy(rng.standard_normal(e).astype(np.float32))
    g1_t = torch.from_numpy(rng.standard_normal((e, 16)).astype(np.float32))
    g2_t = torch.from_numpy(rng.standard_normal((16, e)).astype(np.float32))
    m0_g = torch.sigmoid(xg_t @ g1_t) @ g2_t
    got_g = attention_g_gate(xg_t, g1_t, g2_t)
    buggy_g = torch.sigmoid((xg_t @ g1_t) @ g2_t)
    if not torch.equal(got_g, m0_g):
        raise AssertionError("attention g ordering differs from M0")
    if float((got_g - buggy_g).abs().max()) <= 1e-6:
        raise AssertionError("g ordering test cannot distinguish the buggy order")
    print("[selftest] attention g ordering matches M0 sigmoid(xg@g1)@g2")

    # 3. Write a tiny .r8rk through the real writer.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        out = tmp_path / "tiny.r8rk"
        deep16 = np.ascontiguousarray(deep, dtype=np.float16)
        sections = build_sections(dims, small.__getitem__, emb, deep16)
        write_r8rk(out, dims, sections, {"source": {"model": "synthetic"}})
        print(f"[selftest] wrote {out.stat().st_size} bytes")

        # 4. Structural validation + checksums + round trip.
        reader = R8rkReader(out, check_checksums=True)
        try:
            verify_pack_roundtrip(reader)
            for base in quant_base_names(dims):
                q_all, s_all = reader.read_quant_matrix(base)
                w_ref = small[base]
                assert q_all.shape == w_ref.shape
                # Per-channel symmetric int8 guarantees |w - q*s| <= s/2.
                deq = q_all.astype(np.float64) * s_all[None, :].astype(np.float64)
                error = np.abs(deq - w_ref.astype(np.float64))
                limit = 0.5 * s_all.astype(np.float64)[None, :] + 1e-7
                if not np.all(error <= limit):
                    raise AssertionError(
                        f"{base}: dequant error {error.max()} exceeds {limit.max()}"
                    )
            assert reader.entry("deepembed.f16").data_offset % SECTION_ALIGN == 0
            assert reader.payload_offset % SECTION_ALIGN == 0
            # DeepEmbed rows are contiguous per token.
            assert reader.entry("deepembed.f16").dims == (
                dims.vocab_size, dims.n_layer, dims.n_embd
            )
            print("[selftest] header/table/meta/section checksums OK")
            print("[selftest] deepembed segment page aligned")
        finally:
            reader.close()

        # 5. Corruption anywhere in a section must be detected.
        reader = R8rkReader(out, check_checksums=False)
        try:
            target = reader.entry("deepembed.f16")
            corrupt_at = reader.payload_offset + target.data_offset + 100
        finally:
            reader.close()
        bad = tmp_path / "corrupt.r8rk"
        _copy_with_corruption(out, bad, corrupt_at)
        try:
            R8rkReader(bad, check_checksums=True)
        except R8rkFormatError as exc:
            print(f"[selftest] corruption detected: {exc}")
        else:
            raise AssertionError("corruption was not detected")

        # 6. Fake W8A8 forward on the tiny file vs the fp32 DictProvider.
        prompt = [7, 19, 3, 88, 42]
        ref_reader = R8rkReader(out, check_checksums=False)
        try:
            file_provider = FileProvider(ref_reader, collect_stats=True)
            ref_provider = DictProvider(dims, small, emb, deep)
            logits_file, gen_file = run_prompt_and_greedy(file_provider, prompt, 8)
            logits_ref, gen_ref = run_prompt_and_greedy(ref_provider, prompt, 8)
            act_summary = file_provider.activation_stats()
            del file_provider
            # Observations must be read-only: identical forward, stats off.
            plain_provider = FileProvider(ref_reader, collect_stats=False)
            logits_plain, gen_plain = run_prompt_and_greedy(plain_provider, prompt, 8)
            del plain_provider
        finally:
            ref_reader.close()
        ffn_rows = ffn_value_stats(act_summary, dims)
        assert len(ffn_rows) == dims.n_layer and all("calls" in row for row in ffn_rows)
        for row in ffn_rows:
            assert row["calls"] > 0
            assert row["amax_min"] <= row["amax_median"] <= row["amax_max"]
            assert 0.0 <= row["zero_frac_mean"] <= 1.0
            assert 0.0 <= row["sat_frac_mean"] <= 1.0
        if not np.array_equal(logits_file, logits_plain) or gen_file != gen_plain:
            raise AssertionError("activation statistics altered the Fake forward")
        print(
            f"[selftest] activation stats read-only: logits bit-identical, "
            f"greedy identical; ffn.value L00 amax_max={ffn_rows[0]['amax_max']:.4g} "
            f"zero_frac={ffn_rows[0]['zero_frac_mean']:.4f}"
        )
        cosine = cosine_similarity(logits_file, logits_ref)
        max_abs = float(np.max(np.abs(logits_file - logits_ref)))
        print(
            f"[selftest] tiny Fake-W8A8 vs fp32: cosine={cosine:.9f} "
            f"max_abs={max_abs:.5f} greedy={gen_file} ref={gen_ref}"
        )
        if cosine < GATE_COSINE_MIN:
            raise AssertionError(f"tiny cosine {cosine} below {GATE_COSINE_MIN}")
        if max_abs > 0.5:
            raise AssertionError(f"tiny max_abs_diff {max_abs} too large")

    print("[selftest] PASS")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RWKV-8 RK3588 M1: Fake-W8A8 .r8rk exporter / inspector / verifier"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    default_model = Path.home() / ".cache/rwkv8" / "rwkv-8-pile-rc00-20250508.pth"
    script_dir = Path(__file__).resolve().parent

    exp = sub.add_parser("export", help="quantize M0 weights and write a .r8rk")
    exp.add_argument("--model", type=Path, default=default_model)
    exp.add_argument("--golden", type=Path, default=script_dir / "golden")
    exp.add_argument("--out", type=Path, default=script_dir / "rwkv8_rk3588.r8rk")
    exp.add_argument("--report", type=Path, default=None,
                     help="optional JSON report path (not written by default)")
    exp.add_argument("--cos-threshold", type=float, default=GATE_COSINE_MIN)
    exp.add_argument("--act-clip-alpha", type=float, default=1.0,
                     help="1.0 = pure absmax/127 (default); <1 clips outliers")
    exp.add_argument("--skip-forward", action="store_true",
                     help="write+verify the file but do not evaluate the gate")
    exp.add_argument("--no-stats-recheck", action="store_true",
                     help="skip the second (statistics-off) forward used to prove "
                          "that activation observation does not alter the result")
    exp.set_defaults(func=export)

    ins = sub.add_parser("inspect", help="print header/table/metadata summary")
    ins.add_argument("file", type=Path)
    ins.add_argument("--sections", action="store_true", help="list every section")
    ins.add_argument("--checksums", action="store_true", help="hash the payload")
    ins.add_argument("--json", action="store_true")
    ins.set_defaults(func=inspect)

    ver = sub.add_parser("verify", help="validate structure, checksums, round trip")
    ver.add_argument("file", type=Path)
    ver.add_argument("--model", type=Path, default=None,
                     help="also re-derive every section from this checkpoint")
    ver.add_argument("--no-deep", action="store_true",
                     help="skip the 927 MB deepembed comparison with --model")
    ver.set_defaults(func=verify)

    sel = sub.add_parser("selftest", help="tiny synthetic end-to-end structural test")
    sel.add_argument("--seed", type=int, default=1234)
    sel.set_defaults(func=selftest)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except R8rkFormatError as exc:
        print(f"[error] malformed .r8rk: {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
