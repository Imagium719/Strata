"""Resolve a local MiniMax GGUF without downloading or unpacking it."""
from __future__ import annotations

from pathlib import Path
import re

from strata_control.drafting import gguf_facts


_SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")


def _parts(file: Path) -> list[Path]:
    match = _SPLIT.fullmatch(file.name)
    if not match:
        return [file]
    stem, index, count = match.groups()
    if not 1 <= int(index) <= int(count) <= 1024:
        raise ValueError(f"Invalid GGUF split name {file.name}")
    return [file.with_name(f"{stem}-{i:05d}-of-{count}.gguf") for i in range(1, int(count)+1)]


def select(path: Path) -> list[Path]:
    """Accept any shard. A folder must identify just one MiniMax model."""
    if path.is_dir():
        candidates = []
        for f in path.glob("*.gguf"):
            m = _SPLIT.fullmatch(f.name)
            if f.is_file() and (not m or m[2] == "00001") and _matches(f):
                candidates.append(f)
        if len(candidates) > 1:
            raise ValueError("Multiple MiniMax models in this folder. Select a specific GGUF file")
        return _parts(candidates[0]) if candidates else []
    if path.suffix == ".gguf":
        parts = _parts(path)
        if parts[0].is_file() and _matches(parts[0]):
            return parts
    return []


def _matches(path: Path) -> bool:
    return (gguf_facts(path) or {}).get("arch") == "minimax-m2"


def header(file: Path):
    from tools.gguf_reader import GGUFFile

    class Header(GGUFFile):
        # Bound memory use for malformed lengths in local files that can
        # be hundreds of GB in size. Only parse the metadata and directory.
        def _read(self, fh, n):
            if self._pos + n > 128 << 20:
                raise ValueError("unexpectedly large GGUF header")
            return super()._read(fh, n)

        def _count(self, fh, count, min_bytes, what):
            if count > 1 << 20:
                raise ValueError(f"too many {what}")
            return super()._count(fh, count, min_bytes, what)

    return Header(file)


def inspect(parts: list[Path]) -> dict:
    """Check split metadata and fixed tensors. The CUDA planner checks every weight span."""
    sizes = 0
    types = {}
    meta = {}
    for i, part in enumerate(parts):
        if not part.is_file() or part.with_name(part.name + ".part").exists():
            raise ValueError(f"Missing or incomplete MiniMax shard {part.name}")
        gguf = header(part)
        values = gguf.metadata
        if i == 0:
            meta = values
        if (values.get("split.count", 1) != len(parts) or values.get("split.no", 0) != i
                or values.get("split.tensors.count") != meta.get("split.tensors.count")):
            raise ValueError(f"Inconsistent MiniMax split metadata in {part.name}")
        size = part.stat().st_size
        sizes += size
        for tensor in gguf.tensors:
            if tensor.name in types or gguf.data_start + tensor.offset >= size:
                raise ValueError(f"Duplicate or truncated tensor {tensor.name} in {part.name}")
            types[tensor.name] = tensor.type_id
    if (meta.get("general.architecture") != "minimax-m2" or meta.get("minimax-m2.block_count") != 62
            or meta.get("minimax-m2.embedding_length") != 3072
            or meta.get("minimax-m2.expert_count") != 256 or meta.get("minimax-m2.expert_used_count") != 8
            or meta.get("split.tensors.count", len(types)) != len(types)
            or types.get("token_embd.weight") != 8 or types.get("output.weight") != 14
            or any(types.get(f"blk.{i}.attn_{name}.weight") != 8
                   for i in range(62) for name in ("q", "k", "v", "output"))):
        raise ValueError("Expected MiniMax M2.7 with Q8_0 embeddings and attention, Q6_K output (UD-Q4_K_M)")
    if meta.get("tokenizer.ggml.pre") != "minimax-m2" or not meta.get("tokenizer.chat_template"):
        raise ValueError("Missing MiniMax tokenizer or chat template")
    stem = _SPLIT.fullmatch(parts[0].name)
    return {"model": parts[0].name, "name": stem[1] if stem else parts[0].stem, "file_bytes": sizes,
            "context": min(8192, int(meta.get("minimax-m2.context_length", 8192)))}
