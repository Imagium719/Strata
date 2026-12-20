"""Adapt a MiniMax bundle to the normal launch / profile / runtime path."""
from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
import sys

from strata_cli import minimax_m2_cmd
from strata_control import minimax_bundle as bundles


class _Options(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"MiniMax M2.7: {message}")


def select(s, a) -> bool:
    """Recognize our directory format without changing the other model detectors."""
    family = a.family or s.family
    if family != bundles.FAMILY and (family or a.model or not bundles.matches(s.model_path)):
        return False
    if a.model and a.model.lower() not in ("m2.7", "minimax-m2.7"):
        raise ValueError("Use --family minimax-m2 --model-path with a MiniMax M2.7 bundle")
    if getattr(a, "custom_label", None):
        raise ValueError("Name the MiniMax launch with --save-preset")
    if getattr(a, "backend", None) not in (None, "auto", "default", "nvidia", "cuda"):
        raise ValueError("MiniMax M2.7 needs the Windows or Linux CUDA source build")
    s.family, s.model = bundles.FAMILY, bundles.MODEL
    s.custom_id = s.custom_label = None
    if not s.model_path:
        raise ValueError("MiniMax M2.7 needs --model-path with a GGUF, a bundle folder or a trusted HTTPS model.json URL")
    return True


def check(runner):
    from strata_cli.launch.runner import LaunchError
    s = runner.s
    try:
        data = None
        if bundles.is_url(s.model_path or ""):
            data = Path(s.data_dir) if s.data_dir else runner.catalog.data_dir()
        pack = bundles.read(s.model_path, data)
        if not pack.url:
            s.model_path = str(pack.model_path)
        s.context = pack.info["context"] if s.context is None else s.context
        s.parallel = 1 if s.parallel is None else s.parallel
        s.kv = s.kv or "int8"
        if s.kv not in ("int8", "fp16", "q4_0", "k8v4"):
            raise ValueError("MiniMax KV formats are int8, fp16, q4_0 and k8v4")
        if s.vision not in (None, "off"):
            raise ValueError("MiniMax M2.7 is text only. Use --vision off")
        if s.drafting not in (None, "auto", "off") or s.mtp == "on" or s.draft_vocab:
            raise ValueError("MiniMax M2.7 can draft from the prompt with --set suffix-draft=4")
        if s.drafting == "off" and "--suffix-draft" in s.extra:
            raise ValueError("Remove --drafting off to use suffix drafting")
        if (s.split_engine == "on"
                or s.resident_experts or s.pack_path or s.expert_vram or s.dfly_model
                or s.loop or s.ple or s.draft_tokens):
            raise ValueError("Use MiniMax options with --set. See strata minimax-m2 --help")
        if s.effort:
            if s.effort not in ("off", "high"):
                raise ValueError("MiniMax M2.7 supports --thinking on or off")
            s.thinking = "off" if s.effort == "off" else "on"
        s.vision = "off"
        s.thinking = s.thinking or "on"
        if not s.gpus and not s.gpu_roles:
            cards = runner.catalog.computer().usable_gpus
            s.gpus = [int(c["index"]) for c in cards if c.get("vendor", "nvidia") == "nvidia"][:6] or [0]
        cfg = config(s, pack, preview=True)
        s.engine_path = cfg["exe"]
        return pack
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise LaunchError(f"Cannot use this MiniMax bundle: {exc}", "", 2) from exc


def cards(s):
    if not s.gpu_roles:
        return s.gpus, {}
    main = [int(k) for k, role in s.gpu_roles.items() if role == "main"]
    helpers = sorted(int(k) for k, role in s.gpu_roles.items() if role == "helper")
    if len(main) != 1 or len(helpers) > 3:
        raise ValueError("MiniMax GPU roles need one main card and up to three helpers. Use --gpu for layer splitting")
    return main + helpers, {f"--expert-cache-device{i+1}": "auto" for i in range(len(helpers))}


def config(s, pack, *, preview=False):
    """Parse --set through the same typed options as the foreground command."""
    parser = _Options(add_help=False, allow_abbrev=False)
    minimax_m2_cmd.add_options(parser)
    devices, helpers = cards(s)
    argv = [f"--model-path={pack.model_path}", "--gpu=" + ",".join(map(str, devices)), f"--context={s.context}",
            f"--kv={'f16' if s.kv == 'fp16' else s.kv}", f"--port={s.port}", f"--thinking={s.thinking}",
            f"--parallel={s.parallel}"]
    if s.engine_path:
        argv.append(f"--exe={Path(s.engine_path).expanduser()}")
    options = {"--decode-graph": "on", **helpers, **s.extra}
    if s.expert_skip:
        if "--skip-tau" in options:
            raise ValueError("Use --expert-skip or --set skip-tau, not both")
        if s.expert_skip == "medium":
            options["--skip-tau"] = "0.05"
    if s.turbo_ssd:
        options["--turbo-ssd"] = "on"
    for flag, value in (("--tier", s.tier), ("--vram-mib", s.vram_budget), ("--ram-budget-mib", s.ram_budget)):
        if value is None:
            continue
        if flag in options:
            raise ValueError(f"Use only one setting for {flag}")
        if flag != "--tier" and not 0 < value <= 1024:
            raise ValueError("Choose at most 1024 GiB for each MiniMax memory budget")
        options[flag] = value if flag == "--tier" else str(int(value*1024))
    reserved = {"--model-path", "--gpu", "--context", "--kv", "--port", "--thinking", "--parallel",
                "--exe", "--plan", "--print-config", "--log"}
    env = {}
    for flag, value in options.items():
        if flag in ("STRATA_ROUTE_TAIL_SKIP", "STRATA_TAIL_SKIP_MAX_CACHED"):
            limit = 9 if flag == "STRATA_ROUTE_TAIL_SKIP" else 100
            if not str(value).isascii() or not str(value).isdigit() or not 0 <= int(value) <= limit:
                raise ValueError(f"{flag} expects an integer from 0 to {limit}")
            env[flag] = str(value)
            continue
        if flag == "STRATA_PCIE_MIN1":
            if str(value) not in ("0", "1"):
                raise ValueError("STRATA_PCIE_MIN1 expects 0 or 1")
            env[flag] = str(value)
            continue
        if flag in ("STRATA_PREFILL_PIPE_FLOOR", "STRATA_PREFILL_STREAM_MIN"):
            if not str(value).isdigit() or not 0 <= int(value) <= 1048576:
                raise ValueError(f"{flag} needs a nonnegative token count up to 1048576")
            env[flag] = str(value)
            continue
        if flag.startswith("STRATA_MM2_"):
            env[flag] = value
            continue
        if flag == "--cpu-coexec":
            if value == "off":
                continue
            flag, value = "--cpu-experts", "auto" if value == "on" else value
        if flag == "--idle-unload":
            continue
        if flag in reserved or not flag.startswith("--") or "=" in flag:
            raise ValueError(f"Cannot set {flag} as a MiniMax engine option")
        if flag in ("--gpu-sampler", "--decode-graph", "--fixed-expert-cache", "--remote-expert-opt",
                    "--vram-elastic", "--turbo-ssd", "--no-host-worker"):
            if value.lower() in ("off", "0", "false", "no"):
                continue
            if value.lower() not in ("on", "1", "true", "yes", ""):
                raise ValueError(f"{flag} takes on or off")
            argv.append(flag)
        else:
            argv.append(f"{flag}={value}")
    args = parser.parse_args(argv)
    cfg = minimax_m2_cmd.config(args, bundle=pack, preview=preview)
    cfg["env"].update(env)
    if "--idle-unload" in options:
        value = options["--idle-unload"]
        cfg["idle_unload_s"] = 0 if value == "off" else int(value)
        if cfg["idle_unload_s"] < 0:
            raise ValueError("idle-unload needs a nonnegative number of seconds")
    return cfg


def prepare(runner):
    from strata_cli.launch.runner import LaunchError
    s = runner.s
    exe = Path(s.engine_path)
    if not sys.platform.startswith(("linux", "win32")) or not exe.is_file() or not os.access(exe, os.X_OK):
        raise LaunchError(f"MiniMax M2.7 needs its Windows or Linux CUDA engine at {exe}.",
                          "Build the strata-minimax-m2 target or use --engine-path FILE.", 5)
    runner.emit("engine", "Using the locally built MiniMax CUDA engine.", 100)
    pack = runner.minimax_pack
    try:
        if pack.url and not pack.ready():
            if not runner.assume_yes and not (runner.confirm and runner.confirm(
                    "Download MiniMax M2.7?", download_plan(pack, s)["text"])):
                raise LaunchError("Download cancelled. Run with --yes to download this bundle.", "", 2)
            with contextlib.redirect_stdout(sys.stderr):
                pack.install(runner.catalog.strata.setup_module(), runner.emit)
        result = config(s, pack)
        runner.emit("model", "MiniMax bundle is ready.", 100)
        return result
    except (OSError, ValueError, TypeError, KeyError, SystemExit) as exc:
        raise LaunchError(f"Cannot prepare MiniMax M2.7: {exc}", "", 5) from exc


def download_plan(pack, s):
    gb = 0.0 if pack.ready() else pack.info["file_bytes"] / 1e9
    text = f"About {gb:.2f} GB plus tokenizer and metadata to {pack.root}" if gb else "Use the local MiniMax M2.7 model files."
    missing = not Path(s.engine_path).is_file()
    if missing:
        text += " Build strata-minimax-m2 from this fork before starting."
    return {"gb": gb, "parts": [{"name": pack.info["model"], "gb": gb}] if gb else [],
            "engine_missing": missing, "own_files": not pack.url, "text": text}


def plan(runner, stages):
    from strata_cli.launch import settings as S
    s, pack = runner.s, runner.minimax_pack
    cfg = config(s, pack, preview=True)
    model = {"title": pack.info["name"], "family": s.family, "model": s.model,
             "model_gb": pack.info["file_bytes"] / 1e9, "own_files": not pack.url, "folder": str(pack.root)}
    return {"profile": runner.profile, "settings": s.to_dict(with_key=False), "model": model,
            "flags": S.flags_text(s), "warnings": [], "steps": list(stages), "download": download_plan(pack, s),
            "drafting": "Prompt lookup" if "--suffix-draft" in cfg["args"] else "Off",
            "minimax_m2": {k: cfg[k] for k in ("exe", "gpu", "args", "env")}}
