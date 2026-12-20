"""Register a local MiniMax M2 bundle in the source app without copying it."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

from strata_control import minimax_bundle as bundles


def inspect(path: str):
    """Check the data assets without running the engine or the bundle's code."""
    from strata_cli.launch import minimax, settings
    if not path or bundles.is_url(path) or not Path(path).is_absolute():
        raise ValueError("Choose a local MiniMax M2.7 GGUF, bundle folder or .m2rp file")
    pack = bundles.read(path)
    s = settings.LaunchSettings(family=bundles.FAMILY, model=bundles.MODEL, model_path=str(pack.model_path),
                                gpus=[0], context=pack.info["context"], kv="int8", thinking="on", parallel=1)
    minimax.config(s, pack)
    return pack, s


def identifier(root: Path) -> str:
    # Match the bundle reader even for a Windows short path or directory junction.
    return bundles.FAMILY + "-" + hashlib.sha256(os.fsencode(root.resolve())).hexdigest()[:12]


def preview(path: str) -> dict:
    pack, s = inspect(path)
    return {"model_dir": str(pack.root), "setup_path": str(pack.model_path),
            "file_kind": "gguf" if pack.shards else "m2rp", "file_count": len(pack.shards) or 5,
            "total_bytes": pack.info["file_bytes"], "context": s.context,
            "file_set_status": "plausible", "issues": [], "reads_pictures": False,
            "messages": [pack.info["name"]],
            "candidate_selection": {"family": s.family, "model": s.model, "family_title": "MiniMax M2.7"}}


def register(owner, path: str, *, confirm=False, gpu=None, gpus=None, context=None, kv=None, port=None):
    from strata_cli.launch import minimax, runner
    from strata_control import arg_layers, state_epoch

    pack, s = inspect(path)
    tag = identifier(pack.model_path)
    out = owner.root / f"strata-{tag}.json"
    if gpus == "all":
        gpus = None
    if gpus is None and gpu is not None:
        gpus = [gpu]
    if isinstance(gpus, str):
        gpus = gpus.split(",")
    if gpus is None:
        gpus = [g["index"] for g in owner.hardware().get("gpus", [])
                if g.get("usable", True) and g.get("vendor", "nvidia") == "nvidia"][:6] or [0]
    s.gpus = [int(x) for x in gpus]
    if kv not in (None, "int8", "k8v4", "q4_0", "fp16"):
        raise ValueError("MiniMax KV formats are int8, k8v4, q4_0 and fp16")
    s.kv = kv or "int8"
    s.context = int(context) if context is not None else s.context
    s.port = int(port) if port is not None else owner.default_port()
    cfg = minimax.config(s, pack)
    plan = {"title": pack.info["name"], "family": s.family, "model": s.model, "context": s.context, "vision": "no",
            "kv": s.kv, "gpus": s.gpus, "download_gb": 0, "own_files": True, "run_id": tag, "disk_short": None,
            "partly_downloaded": False, "model_dir": str(pack.root), "config": out.name}
    if not confirm:
        return {"summary": "Register the MiniMax M2.7 bundle in place.", "plan": plan, "preview": preview(path)}
    if not sys.platform.startswith(("linux", "win32")) or not Path(cfg["exe"]).is_file() or not os.access(cfg["exe"], os.X_OK):
        raise ValueError("Build the strata-minimax-m2 target in engine/build/m27 before adding the bundle")
    cfg.update(host="127.0.0.1", port=s.port, open_browser=False, custom=True, display_name=pack.info["name"],
               custom_bytes=pack.info["file_bytes"], base_family=s.family, base_model=s.model, config_version=1)
    if out.is_symlink():
        raise ValueError("Choose a regular file for the MiniMax configuration")
    if out.exists():
        old = owner.read_config(out)
        if old.get("arch") != s.family or old.get("tokenizer") != str(pack.model_path):
            raise ValueError("The name of this MiniMax configuration is already in use")
        runner.carry_settings(cfg, old, base=cfg)
        for key in ("api_key", "port", "host", "slot_save_path"):
            if key in old and not (key == "port" and port is not None):
                cfg[key] = old[key]
    arg_layers.stamp(cfg)
    state_epoch.stamp(cfg)
    runner.write_private(out, cfg)
    return {"summary": "MiniMax M2.7 is ready to load.", "plan": plan,
            "install": {"family": s.family, "model": s.model, "run_id": tag, "running": False, "exit_code": 0,
                        "result": "complete", "parts": []}}


def summary(cfg: dict) -> dict:
    return {"base_family": bundles.FAMILY, "base_model": bundles.MODEL, "custom": True,
            "display_name": cfg.get("display_name") or cfg.get("model_name"), "custom_bytes": cfg.get("custom_bytes", 0)}
