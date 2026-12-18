"""MiniMax M2.7 data bundles for a locally built CUDA engine.

A remote source is an explicit HTTPS URL of a trusted model.json. The hashes
protect against partial or corrupt downloads. They do not authenticate a
publisher. No programs or libraries from a bundle are installed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from strata_control import netpolicy

FAMILY = "minimax-m2"
MODEL = "m2.7"
SMALL = {"tokenizer.json": 128 << 20, "chat_template.jinja": 2 << 20}
LICENSES = ("LICENSE-MiniMax", "LICENSE-Strata")


def is_url(path: str) -> bool:
    return "://" in path


def local_folder(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    return p.parent if p.name == "model.json" or p.suffix == ".m2rp" else p


def matches(path: str) -> bool:
    if not path or is_url(path):
        return False
    if path.endswith(".m2rp"):
        return True
    try:
        from strata_control.minimax_gguf import select
        root = local_folder(path)
        f = root / "model.json"
        if root.suffix == ".gguf" or (root.is_dir() and not f.exists()):
            return bool(select(root))
        if f.is_file() and f.stat().st_size <= 1 << 20:
            obj = json.loads(f.read_bytes())
            return isinstance(obj, dict) and str(obj.get("model", "")).endswith(".m2rp")
    except (OSError, ValueError, RuntimeError):
        pass
    return False


def _get(url: str, limit: int) -> bytes:
    # Only a managed install has a download directory. Local starts read
    # files directly and never ask for a manifest over the network.
    with netpolicy.open_url(netpolicy.urlopen, url) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("MiniMax assets need HTTPS")
        data = response.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError(f"Invalid size for {url.rsplit('/', 1)[-1]}")
    return data


def _put(file: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as temp:
        try:
            temp.write(data)
            temp.close()
            os.replace(temp.name, file)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def _hash(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Bundle:
    root: Path
    info: dict
    url: str | None = None

    shards: tuple[Path, ...] = ()

    @property
    def model_path(self) -> Path:
        return self.shards[0] if self.shards else self.root

    @property
    def assets(self) -> dict[str, int]:
        return {**SMALL, self.info["order"]: 16 << 20,
                **{key: 1 << 20 for key in LICENSES if key in self.info["sha256"]}}

    def ready(self) -> bool:
        if not self.url:
            return True
        try:
            if json.loads((self.root / "model.json").read_bytes()) != self.info:
                return False
            model = self.root / self.info["model"]
            if model.is_symlink() or model.stat().st_size != self.info["file_bytes"]:
                return False
            # Bind the expensive verification to this particular file.
            if (self.root / ".verified").read_text() != self._stamp(model):
                return False
            # Small fixtures and tiny models can change within one filesystem tick.
            if self.info["file_bytes"] <= 64 << 20 and _hash(model) != self.info["sha256"][model.name]:
                return False
            for name, limit in self.assets.items():
                file = self.root / name
                if file.is_symlink() or file.stat().st_size > limit or _hash(file) != self.info["sha256"][name]:
                    return False
            return True
        except (OSError, ValueError):
            return False

    def _stamp(self, model: Path) -> str:
        st = model.stat()
        return f"{self.info['sha256'][model.name]} {st.st_ino} {st.st_mtime_ns} {st.st_ctime_ns}"

    def install(self, setup, emit) -> None:
        if not self.url or self.ready():
            return
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.is_symlink() or any(p.is_symlink() for p in self.root.iterdir()):
            raise ValueError("Choose a MiniMax download directory without symbolic links")
        model = self.root / self.info["model"]
        pins = self.info["sha256"]
        for name, limit in self.assets.items():
            file = self.root / name
            if file.exists() and file.stat().st_size <= limit and _hash(file) == pins[name]:
                continue
            emit("model", f"Downloading {name}")
            data = _get(urllib.parse.urljoin(self.url, name), limit)
            if hashlib.sha256(data).hexdigest() != pins[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
            _put(file, data)
        size, pin = self.info["file_bytes"], pins[model.name]
        if model.exists() and model.stat().st_size == size and _hash(model) == pin:
            setup.mark(model, "sha256 " + pin)
        else:
            # Reuse setup's resumable downloader and SHA-256 verifier.
            emit("model", f"Downloading and verifying {model.name}")
            setup.unmark(model)
            setup.download(urllib.parse.urljoin(self.url, model.name), model, expect=(size, pin))
            if model.stat().st_size != size or (
                    setup.mark_text(model) != "sha256 " + pin and _hash(model) != pin):
                raise ValueError(f"SHA-256 mismatch for {model.name}")
        _put(self.root / ".verified", self._stamp(model).encode())
        _put(self.root / "model.json", json.dumps(self.info, indent=2).encode())


def read(path: str, data: Path | None = None) -> Bundle:
    if not path:
        raise ValueError("MiniMax M2.7 needs --model-path with a GGUF, a bundle folder or a trusted HTTPS model.json URL")
    remote = is_url(path)
    if remote:
        url = urllib.parse.urlsplit(path)
        if (url.scheme != "https" or not url.hostname or url.username is not None or url.query
                or url.fragment or not url.path.endswith("/model.json") or data is None):
            raise ValueError("Use an HTTPS URL ending in /model.json without credentials or query parameters")
        raw = _get(path, 1 << 20)
        root = Path(data).expanduser().resolve() / FAMILY / hashlib.sha256(raw).hexdigest()[:24]
    else:
        root = local_folder(path)
        if root.suffix == ".gguf" or (root.is_dir() and not (root / "model.json").exists()):
            from strata_control import minimax_gguf
            parts = minimax_gguf.select(root)
            if not parts:
                raise ValueError("Choose a MiniMax M2.7 GGUF or an RP bundle containing model.json")
            return Bundle(parts[0].parent, minimax_gguf.inspect(parts), shards=tuple(parts))
        if (root / "model.json").stat().st_size > 1 << 20:
            raise ValueError("Unexpectedly large MiniMax model.json")
        raw = (root / "model.json").read_bytes()
    info = json.loads(raw)
    if (not isinstance(info, dict)
            or not isinstance(info.get("name"), str) or not info["name"].strip()
            or not isinstance(info.get("file_bytes"), int) or info["file_bytes"] < 0
            or not isinstance(info.get("context"), int)
            or not isinstance(info.get("model"), str) or not info["model"].endswith(".m2rp")
            or not isinstance(info.get("order"), str)):
        raise ValueError("Expected a MiniMax M2.7 bundle manifest")
    result = Bundle(root, info, path if remote else None)
    if remote:
        pins = info.get("sha256")
        if not isinstance(pins, dict) or not info["order"].endswith(".order") or info["file_bytes"] <= 0:
            raise ValueError("Expected model.json with the model size, .order file and SHA-256 hashes")
        for name in (info["model"], *result.assets):
            if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,199}", name)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(pins.get(name, "")))):
                raise ValueError("Expected safe filenames and SHA-256 hashes for all MiniMax assets")
    elif path.endswith(".m2rp") and Path(path).resolve() != (root / info["model"]).resolve():
        raise ValueError("The selected .m2rp file does not match model.json")
    return result
