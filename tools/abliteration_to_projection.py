#!/usr/bin/env python3
"""Turn an abliterated Gemma 4 checkpoint into a runtime projection GGUF for
`gufo serve llm --projection-vector`.

Abliteration rewrites each residual writer as W' = (I - s v v^T) W: the
attention output projection (`self_attn.o_proj`) and the dense MLP's down
projection (`mlp.down_proj`). The runtime projection applies the same
operator to the writer's output, so Gufo serves the edit on the GGUF's own
weights. This script reads both writers of every layer from the base and
the edited checkpoint (Hugging Face SafeTensors, BF16/F16/F32), recovers v
as the top left singular vector of dW = W' - W and s as the least-squares
fit of dW = -s v (v^T W), and writes `projection.attn.N` and
`projection.ffn.N` as one column s*v each (`ne = [hidden, 1]`).

A writer whose dW is not that operator is refused: the residual
||dW + s v v^T W|| / ||dW|| must stay under --max-residual (BF16 rounding of
a true abliteration leaves about 0.02-0.03). Edits that are general low-rank
updates (Heretic's ARA, LoRA fine-tunes) fail here by design. Unchanged
writers are skipped. Routed experts are not writers here; a sample of each
layer's experts is compared and any change is reported as an error.

Checkpoints are either a local directory holding model.safetensors.index.json
or `hf:OWNER/NAME@REVISION`; remote tensors are read with HTTP range
requests (only the writers, about 1.2 GB per checkpoint for 26B-A4B).

    python3 -I tools/abliteration_to_projection.py \\
        hf:google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \\
        hf:huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated@bfa658000df7d734e0946595ab832abb7e34b1be \\
        gemma4-26b-abliteration.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

_PREFIX = "model.language_model.layers."
_WRITERS = (("self_attn.o_proj.weight", "attn"), ("mlp.down_proj.weight", "ffn"))
_GGUF_MAGIC = 0x46554747
_GGUF_VERSION = 3
_TYPE_STRING = 8
_GGML_F32 = 0
_ALIGN = 32


class Checkpoint:
    """SafeTensors shards of a local directory or a pinned Hub revision."""

    def __init__(self, spec: str):
        self.spec = spec
        if spec.startswith("hf:"):
            repo, _, rev = spec[3:].partition("@")
            if not rev:
                raise SystemExit(f"{spec}: pin a revision (hf:OWNER/NAME@SHA)")
            self.base = f"https://huggingface.co/{repo}/resolve/{rev}/"
            self.local = None
        else:
            self.local = Path(spec)
            self.base = None
        self.weight_map = json.loads(self._read("model.safetensors.index.json"))["weight_map"]
        self.headers: dict[str, tuple[dict, int]] = {}

    def _read(self, name: str, start: int | None = None, end: int | None = None) -> bytes:
        if self.local is not None:
            with open(self.local / name, "rb") as handle:
                if start is None:
                    return handle.read()
                handle.seek(start)
                return handle.read(end - start + 1)
        request = urllib.request.Request(self.base + name)
        if start is not None:
            request.add_header("Range", f"bytes={start}-{end}")
        token = os.environ.get("HF_TOKEN")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.read()

    def _header(self, shard: str) -> tuple[dict, int]:
        if shard not in self.headers:
            (length,) = struct.unpack("<Q", self._read(shard, 0, 7))
            self.headers[shard] = (json.loads(self._read(shard, 8, 7 + length)), 8 + length)
        return self.headers[shard]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def tensor(self, name: str, rows: int | None = None) -> np.ndarray:
        shard = self.weight_map[name]
        header, base = self._header(shard)
        info = header[name]
        start, end = info["data_offsets"]
        shape = list(info["shape"])
        item = {"BF16": 2, "F16": 2, "F32": 4}.get(info["dtype"])
        if item is None:
            raise SystemExit(f"{self.spec}: {name} has unsupported dtype {info['dtype']}")
        if rows is not None:
            end = start + rows * int(np.prod(shape[1:])) * item
            shape[0] = rows
        raw = self._read(shard, base + start, base + end - 1)
        if info["dtype"] == "BF16":
            array = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F16":
            array = np.frombuffer(raw, "<f2").astype(np.float32)
        else:
            array = np.frombuffer(raw, "<f4")
        return array.reshape(shape).astype(np.float64)


def fit(base: np.ndarray, edited: np.ndarray) -> dict:
    """dW = -s v (v^T W): v, s and how much of dW the operator leaves."""
    delta = edited - base
    norm = np.linalg.norm(delta)
    if norm == 0.0:
        return {"changed": False}
    values, vectors = np.linalg.eigh(delta @ delta.T)
    v = vectors[:, -1]
    energy = values[-1] / values.sum()
    vw = v @ base
    s = -float((v @ delta) @ vw / (vw @ vw))
    residual = float(np.linalg.norm(delta + s * np.outer(v, vw)) / norm)
    return {"changed": True, "v": v, "s": s, "residual": residual,
            "rank1_energy": float(energy), "relative": float(norm / np.linalg.norm(base))}


def write_gguf(path: Path, metadata: dict[str, str],
               tensors: list[tuple[str, np.ndarray]]) -> None:
    def string(value: str) -> bytes:
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    out = bytearray()
    out += struct.pack("<IIQQ", _GGUF_MAGIC, _GGUF_VERSION, len(tensors), len(metadata))
    for key, value in metadata.items():
        out += string(key) + struct.pack("<I", _TYPE_STRING) + string(value)
    offset = 0
    for name, array in tensors:
        out += string(name) + struct.pack("<I", array.ndim)
        for dim in reversed(array.shape):
            out += struct.pack("<Q", dim)
        out += struct.pack("<IQ", _GGML_F32, offset)
        offset += (array.nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
    out += b"\0" * (-len(out) % _ALIGN)
    for _, array in tensors:
        data = np.ascontiguousarray(array, dtype="<f4").tobytes()
        out += data + b"\0" * (-len(data) % _ALIGN)
    path.write_bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="stock checkpoint: DIR or hf:OWNER/NAME@SHA")
    parser.add_argument("edited", help="abliterated checkpoint: DIR or hf:OWNER/NAME@SHA")
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-residual", type=float, default=0.05,
                        help="refuse a writer whose edit the operator leaves more of "
                        "(default 0.05)")
    parser.add_argument("--report", type=Path, help="write per-writer fits as JSON")
    args = parser.parse_args()

    base, edited = Checkpoint(args.base), Checkpoint(args.edited)
    layers = sorted({int(name[len(_PREFIX):].split(".")[0])
                     for name in base.weight_map if name.startswith(_PREFIX)})
    tensors: list[tuple[str, np.ndarray]] = []
    report: dict[str, dict] = {}
    failures = []
    for layer in layers:
        for suffix, site in _WRITERS:
            name = f"{_PREFIX}{layer}.{suffix}"
            if not base.has(name):
                continue
            result = fit(base.tensor(name), edited.tensor(name))
            key = f"{site}.{layer}"
            if not result["changed"]:
                print(f"{key:9s} unchanged", file=sys.stderr)
                report[key] = {"changed": False}
                continue
            v = result.pop("v")
            report[key] = result
            print(f"{key:9s} s {result['s']:.6f} residual {result['residual']:.4f} "
                  f"rank-1 energy {result['rank1_energy']:.5f}", file=sys.stderr)
            if result["residual"] > args.max_residual or result["s"] <= 0.0:
                failures.append(key)
                continue
            tensors.append((f"projection.{site}.{layer}",
                            (result["s"] * v)[None, :].astype(np.float32)))
        experts = f"{_PREFIX}{layer}.experts.down_proj"
        if base.has(experts):
            change = float(np.abs(edited.tensor(experts, rows=2) -
                                  base.tensor(experts, rows=2)).max())
            report[f"experts.{layer}"] = {"sampled_max_abs_change": change}
            if change != 0.0:
                failures.append(f"experts.{layer}")
                print(f"experts.{layer} changed: routed experts are not writers here",
                      file=sys.stderr)
    if args.report:
        args.report.write_text(json.dumps(report, indent=1))
    if failures:
        raise SystemExit("not an abliteration of the residual writers: " + ", ".join(failures))
    if not tensors:
        raise SystemExit("the checkpoints do not differ in any writer")
    write_gguf(args.output, {
        "general.architecture": "projection",
        "projection.model_hint": "gemma4",
        "projection.site": "attn_output+ffn_down",
        "projection.source": f"{args.edited} against {args.base}",
    }, tensors)
    print(f"wrote {len(tensors)} writers to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
