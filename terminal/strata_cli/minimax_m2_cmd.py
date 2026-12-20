"""Source build launcher for the MiniMax M2.7 shape engine."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def _workers(value):
    return value if value == "auto" else int(value)


def add_parser(sp):
    p = sp.add_parser("minimax-m2", help="plan or serve a local MiniMax M2.7 GGUF or RP bundle (Windows or Linux CUDA)")
    add_options(p)


def add_options(p):
    p.add_argument("--model-path", type=Path, required=True, help="local GGUF shard or directory containing a GGUF or .m2rp bundle")
    p.add_argument("--exe", type=Path, help="path to strata-minimax-m2 built with CMake")
    p.add_argument("--gpu", default="0", help="GPU numbers in PCI order, e.g. 0,1")
    p.add_argument("--context", type=int, help="total context in tokens (default from bundle)")
    p.add_argument("--kv", choices=("f16", "q8_0", "int8", "q4_0", "k8v4"), default="q8_0",
                   help="KV cache format (default q8_0)")
    p.add_argument("--kv-resident", type=int, metavar="TOKENS",
                   help="VRAM budget for KV in equivalent tokens. Stream whole layers beyond it from RAM")
    p.add_argument("--prefill-batch", "--prefill", default=1024, metavar="N|auto[:N]",
                   help="1..8192 tokens per prompt chunk, or auto to borrow expert slots during prefill")
    p.add_argument("--peer-device", type=int, help="use the last GPU in --gpu as a peer (zero-based position)")
    p.add_argument("--peer-slots", type=int, default=0, help="peer expert limit, 0 to fill available space")
    p.add_argument("--peer-reserve-mib", type=int, default=600, help="free VRAM to keep per helper")
    p.add_argument("--peer-prefill-rows", type=int, default=-1, help="maximum peer prompt rows per layer, -1 for all")
    p.add_argument("--peer-adapt-swaps", type=int, default=-1, help="adaptive peer swaps per layer, 0 to disable")
    for index in range(1, 6):
        p.add_argument(f"--expert-cache-device{index}", type=_workers, metavar="N|auto",
                       help=f"use GPU at position {index} in --gpu for helper experts")
    p.add_argument("--expert-cache-remote-placement", choices=("stripe", "layer"), default="stripe")
    p.add_argument("--remote-expert-opt", action="store_true", help="reduce helper results before copying decode rows")
    p.add_argument("--tier", choices=("auto", "A", "B", "C"),
                   help="A requires VRAM, B allows RAM, C or auto can spill cold experts to disk")
    p.add_argument("--ram-budget-mib", type=int, help="RAM for host experts, model staging and streamed KV")
    p.add_argument("--host-expert-mib", type=int, help="pinned expert budget, read colder weights from the model files")
    p.add_argument("--skip-tau", type=float, help="drop decode experts below this routing fraction (changes answers)")
    p.add_argument("--turbo-ssd", action="store_true", help="tier C only, skip low-weight cold reads (changes answers)")
    p.add_argument("--turbo-ssd-threshold", type=float, help="fraction of router weight to cover, default 0.90")
    p.add_argument("--file-prefetch", type=int, metavar="K", help="use next-layer router lookahead for K experts")
    p.add_argument("--vram-elastic", action="store_true", help="release or restore expert VRAM between requests with /v1/vram")
    p.add_argument("--vram-segment-mib", type=int, help="elastic VRAM segment size (default 512 MiB)")
    p.add_argument("--vram-reserve-mib", type=int, help="extra free VRAM to keep per GPU at startup")
    p.add_argument("--vram-mib", type=int, help="optional per-card VRAM cap")
    p.add_argument("--gpu-sampler", action="store_true",
                   help="use Strata's CUDA sampling chain and Philox RNG (up to 64 top-k candidates)")
    p.add_argument("--decode-graph", action="store_true",
                   help="use CUDA graphs to run resident experts while the CPU handles misses")
    p.add_argument("--parallel", type=int, default=1, help="independent conversations sharing batched decode (1..8)")
    p.add_argument("--suffix-draft", type=int, help="draft from an earlier suffix of at least N tokens (3..32)")
    p.add_argument("--lookup-max-t", type=int, default=8, help="verification window including the input (2..8)")
    p.add_argument("--expert-profile", type=Path, help="start with a trusted Strata STRP expert ranking")
    p.add_argument("--expert-profile-save", type=Path, help="save and reuse this model's learned STRP ranking")
    p.add_argument("--expert-profile-save-every", type=float, metavar="MINUTES",
                   help="save between requests (default 10, 0 for clean exit only)")
    p.add_argument("--fixed-expert-cache", action="store_true",
                   help="keep the initial expert placement for comparisons across requests")
    p.add_argument("--adapt-async", type=int, choices=(0, 1), help="overlap expert swaps with later layers")
    p.add_argument("--adapt-every", type=int, metavar="N", help="update expert usage every N decode windows")
    p.add_argument("--adapt-swaps", type=int, metavar="N", help="cap swaps per update across all stages")
    p.add_argument("--adapt-decay", type=float, metavar="FACTOR", help="multiply usage after each update (0..1)")
    p.add_argument("--adapt-min-gain", type=float, help="minimum usage gain for an expert swap")
    p.add_argument("--cpu-experts", "--pool-workers", type=_workers, metavar="WORKERS|auto",
                   help="use Strata CPU workers for decode misses (off by default)")
    p.add_argument("--pool-cores", help="pin CPU workers in this order, e.g. 2-14:2")
    p.add_argument("--pool-affinity", choices=("all", "auto", "p-cores", "measure"))
    p.add_argument("--pool-tasks", type=int, help="CPU tasks per phase, 0 for automatic")
    p.add_argument("--host-core", choices=("first", "last", "sibling"))
    p.add_argument("--no-host-worker", action="store_true", help="keep the host out of the CPU row work")
    p.add_argument("--aux-cpus", help="spare CPUs for helper threads, off, auto or a list")
    p.add_argument("--pcie-frac", help="share of missed bytes for PCIe, 0..1 or auto per GPU")
    p.add_argument("--cpu-prefill", type=int, metavar="ROWS",
                   help="allow CPU experts with at most 1..8 prompt tokens per chunk")
    p.add_argument("--prefill-pipe", type=_workers, metavar="auto|COST",
                   help="choose a pipeline chunk from measured links, or specify cost in tokens")
    p.add_argument("--cpu-expert-pct", type=int, metavar="PERCENT",
                   help="cap CPU work at this percentage of missing expert bytes per layer (1..100)")
    p.add_argument("--cpu-expert-kib", type=int, metavar="MAX",
                   help="only compute missing experts up to this many KiB on CPU")
    p.add_argument("--conversation-cache-mib", type=int, default=0, help="RAM budget for inactive conversations")
    p.add_argument("--conversation-cache-slots", type=int, default=4)
    p.add_argument("--conversation-cache-min-tokens", type=int, default=0)
    p.add_argument("--conversation-cache-min-free-mib", type=int, default=2560)
    p.add_argument("--conversation-cache-rewind-keep", type=int, default=0)
    p.add_argument("--slot-save-path", type=Path, help="private directory for /slots/0 file save and restore")
    p.add_argument("--log", type=Path, help="append native engine output and placement counters to this file")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--thinking", choices=("on", "off"), default="on")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="run the GPU and RAM planner without loading the weights")
    mode.add_argument("--print-config", action="store_true", help="write Strata server JSON to stdout without starting")


def default_engine(directory: Path, name: str) -> Path:
    # Ninja puts the executable here. Visual Studio adds a configuration folder.
    direct = directory / name
    release = directory / "Release" / name
    if name.endswith(".exe") and not direct.is_file() and release.is_file():
        return release
    return direct


def config(a, *, bundle=None, preview=False):
    from serve import minimax_m2_kind as m2
    from strata_control import minimax_bundle
    pack = bundle or minimax_bundle.read(str(a.model_path))
    root, info = pack.root, pack.info
    pending = preview and pack.url

    def asset(name):
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("expected a plain filename in model.json")
        if pending:  # preview a remote bundle before downloading
            return root / name
        path = (root / name).resolve(strict=True)
        if path.parent != root or not path.is_file():
            raise ValueError(f"expected a regular file inside the bundle for {name}")
        return path

    model = asset(info["model"])
    if not pack.shards:
        order = asset(info["order"])
        asset("tokenizer.json")
        asset("chat_template.jinja")
        if model.suffix != ".m2rp" or (not pending and model.stat().st_size != info["file_bytes"]):
            raise ValueError("expected a complete .m2rp file matching model.json")
    exe = a.exe or default_engine(Path(__file__).resolve().parents[2] / "engine/build/m27/src/minimax_m2", m2.EXE)
    gpu = [int(i) for i in a.gpu.split(",")]
    if not 1 <= len(gpu) <= 6 or min(gpu) < 0 or len(gpu) != len(set(gpu)):
        raise ValueError("choose 1 to 6 distinct nonnegative GPU indices")
    ctx = int(info["context"]) if a.context is None else a.context
    raw_batch = str(a.prefill_batch)
    size = "8192" if raw_batch == "auto" else raw_batch.removeprefix("auto:")
    if not size.isascii() or not size.isdigit():
        raise ValueError("--prefill expects a number, auto or auto:N")
    batch = int(size)
    if not 256 <= ctx <= 65536 or not 1 <= batch <= 8192 or not 1 <= a.port <= 65535:
        raise ValueError("expected context 256..65536, prefill batch 1..8192 and port 1..65535")
    args = ["--model", str(model)]
    if not pack.shards:
        args.extend(["--cache-order", str(order)])
    if not a.fixed_expert_cache:
        args.append("--adaptive")
        if not pack.shards:
            args.append("--rp-cache")
    args.extend(["--balance-layers", "--kv8", "--split-decode", "--fast-attention", "--fast-experts",
                 "--fast-projections", "--context", str(ctx), "--prefill-batch", str(a.prefill_batch)])
    if a.expert_profile:
        args.extend(["--expert-profile", str(a.expert_profile.expanduser().resolve(strict=True))])
    if a.expert_profile_save:
        path = a.expert_profile_save.expanduser()
        if path.is_symlink() or not path.parent.is_dir() or (path.exists() and not path.is_file()):
            raise ValueError("choose a regular --expert-profile-save file in an existing directory")
        args.extend(["--expert-profile-save", str(path.resolve())])
    if a.expert_profile_save_every is not None:
        v = a.expert_profile_save_every
        if not a.expert_profile_save or not math.isfinite(v) or v < 0:
            raise ValueError("--expert-profile-save-every needs --expert-profile-save and nonnegative minutes")
        args.extend(["--expert-profile-save-every", str(v)])
    if a.kv not in ("q8_0", "int8"):
        i = args.index("--kv8")
        args[i:i+1] = ["--kv", a.kv]
    if a.kv_resident is not None:
        if not 1 <= a.kv_resident <= ctx:
            raise ValueError("--kv-resident must fit the context")
        args.extend(["--kv-resident", str(a.kv_resident)])
    if a.gpu_sampler:
        args.append("--gpu-sampler")
    if a.decode_graph:
        args.append("--decode-graph")
    if not 1 <= a.parallel <= min(8, batch):
        raise ValueError("--parallel expects 1..8 within --prefill-batch")
    if a.parallel > 1:
        args.extend(["--parallel", str(a.parallel)])
    if a.suffix_draft is not None:
        if not 3 <= a.suffix_draft <= 32 or not 2 <= a.lookup_max_t <= min(8, batch):
            raise ValueError("--suffix-draft expects 3..32, --lookup-max-t expects 2..8 within --prefill-batch")
        args.extend(["--suffix-draft", str(a.suffix_draft), "--lookup-max-t", str(a.lookup_max_t)])
    for flag, v, high in (("--adapt-async", a.adapt_async, 1), ("--adapt-every", a.adapt_every, 1048576), ("--adapt-swaps", a.adapt_swaps, 62*256),
                          ("--adapt-decay", a.adapt_decay, 1), ("--adapt-min-gain", a.adapt_min_gain, 1048576)):
        if v is not None:
            if a.fixed_expert_cache or not 0 <= v <= high:
                raise ValueError(f"{flag} expects 0..{high} with adaptive placement")
            args.extend([flag, str(v)])
    if a.cpu_experts is not None:
        if a.cpu_experts != "auto" and not 1 <= a.cpu_experts <= 256:
            raise ValueError("--cpu-experts expects 1..256 workers")
        args.extend(["--cpu-experts", str(a.cpu_experts)])
    if a.pool_tasks is not None and not 0 <= a.pool_tasks <= 4096:
        raise ValueError("--pool-tasks expects 0..4096")
    for name in ("pool_cores", "pool_affinity", "pool_tasks", "host_core", "aux_cpus"):
        value = getattr(a, name)
        flag = "--" + name.replace("_", "-")
        if value is not None:
            if a.cpu_experts is None or not str(value).strip() or str(value).startswith("-"):
                raise ValueError(f"{flag} needs a value and --cpu-experts")
            args.extend([flag, str(value)])
    if a.no_host_worker:
        if a.cpu_experts is None:
            raise ValueError("--no-host-worker requires --cpu-experts")
        args.append("--no-host-worker")
    if a.cpu_expert_kib is not None:
        if a.cpu_experts is None or not 1 <= a.cpu_expert_kib <= 65536:
            raise ValueError("--cpu-expert-kib requires --cpu-experts and a limit of 1..65536 KiB")
        args.extend(["--cpu-expert-kib", str(a.cpu_expert_kib)])
    if a.cpu_expert_pct is not None:
        if a.cpu_experts is None or not 1 <= a.cpu_expert_pct <= 100:
            raise ValueError("--cpu-expert-pct requires --cpu-experts and a limit of 1..100")
        args.extend(["--cpu-expert-pct", str(a.cpu_expert_pct)])
    if a.pcie_frac is not None:
        if a.cpu_experts is None or a.cpu_expert_pct is not None:
            raise ValueError("--pcie-frac needs --cpu-experts and conflicts with --cpu-expert-pct")
        if a.pcie_frac != "auto" and not 0 <= float(a.pcie_frac) <= 1:
            raise ValueError("--pcie-frac expects auto or 0..1")
        args.extend(["--pcie-frac", str(a.pcie_frac)])
    if a.cpu_prefill is not None:
        if a.cpu_experts is None or not 1 <= a.cpu_prefill <= 8:
            raise ValueError("--cpu-prefill requires --cpu-experts and a limit of 1..8 rows")
        args.extend(["--cpu-prefill", str(a.cpu_prefill)])
    if a.prefill_pipe is not None:
        if a.prefill_pipe != "auto" and not 0 <= a.prefill_pipe <= 1048576:
            raise ValueError("--prefill-pipe expects auto or 0..1048576")
        args.extend(["--prefill-pipe", str(a.prefill_pipe)])
    helpers = {i: v for i in range(1, 6) if (v := getattr(a, f"expert_cache_device{i}")) is not None}
    if a.peer_device is not None:
        if a.peer_device < 1 or a.peer_device != len(gpu)-1 or helpers or a.remote_expert_opt:
            raise ValueError("--peer-device must be the last position in --gpu, separate from helper caches")
        args.extend(["--peer-device", str(a.peer_device)])
        for key, lo, hi, default in (("peer_slots", 0, 15872, 0), ("peer_prefill_rows", -1, 8192, -1),
                                     ("peer_adapt_swaps", -1, 256, -1)):
            v = getattr(a, key)
            flag = "--" + key.replace("_", "-")
            if not lo <= v <= hi:
                raise ValueError(f"{flag} expects {lo}..{hi}")
            if v != default:
                args.extend([flag, str(v)])
    elif a.peer_slots or a.peer_prefill_rows != -1 or a.peer_adapt_swaps != -1:
        raise ValueError("peer limits need --peer-device")
    if helpers:
        if len(helpers) > 3 or list(helpers) != list(range(len(gpu)-len(helpers), len(gpu))):
            raise ValueError("put up to three helpers at the end of --gpu")
        for i, v in helpers.items():
            if v != "auto" and not 1 <= v <= 15872:
                raise ValueError("helper cache expects auto or 1..15872")
            args.extend([f"--expert-cache-device{i}", str(v)])
        if a.expert_cache_remote_placement != "stripe":
            args.extend(["--expert-cache-remote-placement", a.expert_cache_remote_placement])
        if a.remote_expert_opt:
            args.append("--remote-expert-opt")
    elif a.remote_expert_opt or a.expert_cache_remote_placement != "stripe":
        raise ValueError("helper options need --expert-cache-deviceN")
    if a.peer_reserve_mib != 600:
        if not 0 <= a.peer_reserve_mib <= 1048576 or (not helpers and a.peer_device is None):
            raise ValueError("--peer-reserve-mib expects 0..1048576 with a helper or peer")
        args.extend(["--peer-reserve-mib", str(a.peer_reserve_mib)])
    if a.tier:
        args.extend(["--tier", a.tier])
    if a.ram_budget_mib is not None:
        if not 1 <= a.ram_budget_mib <= 1048576:
            raise ValueError("--ram-budget-mib expects 1..1048576 MiB")
        args.extend(["--ram-budget-mib", str(a.ram_budget_mib)])
    if a.host_expert_mib is not None:
        if not 0 <= a.host_expert_mib <= 1048576:
            raise ValueError("--host-expert-mib expects 0..1048576 MiB")
        args.extend(["--host-expert-mib", str(a.host_expert_mib)])
    if a.skip_tau is not None:
        if not 0 <= a.skip_tau <= 1:
            raise ValueError("--skip-tau expects a routing fraction in 0..1")
        if a.skip_tau:
            args.extend(["--skip-tau", str(a.skip_tau)])
    if a.turbo_ssd:
        args.append("--turbo-ssd")
    if a.turbo_ssd_threshold is not None:
        if not a.turbo_ssd or not 0 < a.turbo_ssd_threshold <= 1:
            raise ValueError("--turbo-ssd-threshold needs --turbo-ssd and a positive fraction up to 1")
        args.extend(["--turbo-ssd-threshold", str(a.turbo_ssd_threshold)])
    if a.file_prefetch is not None:
        auto = a.tier in ("auto", "C") or (not a.tier and a.ram_budget_mib is not None)
        if (a.host_expert_mib is None and not auto) or not 0 <= a.file_prefetch <= 256:
            raise ValueError("--file-prefetch needs a file tier and 0..256 experts")
        args.extend(["--file-prefetch", str(a.file_prefetch)])
    if a.vram_elastic:
        if helpers or a.peer_device is not None:
            raise ValueError("--vram-elastic needs one card or a layer split without helper cards")
        args.append("--vram-elastic")
    if a.vram_segment_mib is not None:
        if not a.vram_elastic or not 64 <= a.vram_segment_mib <= 1048576:
            raise ValueError("--vram-segment-mib needs --vram-elastic and at least 64 MiB")
        args.extend(["--vram-segment-mib", str(a.vram_segment_mib)])
    if a.vram_reserve_mib is not None:
        if not 0 <= a.vram_reserve_mib <= 1048576:
            raise ValueError("--vram-reserve-mib expects 0..1048576 MiB")
        args.extend(["--vram-reserve-mib", str(a.vram_reserve_mib)])
    if a.vram_mib is not None:
        if not 1024 <= a.vram_mib <= 1048576:
            raise ValueError("--vram-mib expects 1024..1048576 MiB")
        args.extend(["--vram-mib", str(a.vram_mib)])
    for name, upper, default in (("mib", 1048576, 0), ("slots", 4096, 4), ("min-tokens", 65536, 0),
                                 ("min-free-mib", 1048576, 2560), ("rewind-keep", 65536, 0)):
        flag = "conversation-cache-" + name
        value = getattr(a, flag.replace("-", "_"))
        if not 0 <= value <= upper:
            raise ValueError(f"--{flag} expects 0..{upper}")
        if value != default:
            args.extend(["--" + flag, str(value)])
    if a.slot_save_path:
        if a.parallel != 1:
            raise ValueError("--slot-save-path needs a single slot")
        args.append("--session-files")
    return {**({"slot_save_path": str(a.slot_save_path.resolve())} if a.slot_save_path else {}),
            **({"log": str(a.log.resolve())} if a.log else {}),
            "arch": m2.ARCH, "backend": "cuda", "model_name": info["name"], "tokenizer": str(pack.model_path),
            "exe": str(exe.resolve()), "args": args, "gpu": gpu, "gpu_order": "as_given",
            "env": {"STRATA_MM2_PREFILL": "1", "STRATA_MM2_GROUP_ROWS": "8"},
            "reasoning_effort": "none" if a.thinking == "off" else "high",
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 40}}


def tuning_base(engine, *, config_path=None, model_path=None, context=None):
    """Get the same model, placement and arguments as a normal MiniMax launch."""
    import argparse
    from strata_control import profiles

    if config_path:
        cfg = profiles.read_run_config(Path(config_path))
        if cfg.get("arch") != "minimax-m2" or Path(cfg["exe"]).resolve() != engine.resolve():
            raise ValueError("choose a MiniMax M2 configuration for the same --engine")
    elif model_path:
        parser = argparse.ArgumentParser(add_help=False)
        add_options(parser)
        args = parser.parse_args(["--exe", str(engine), "--model-path", str(model_path)])
        args.context = context
        cfg = config(args)
    else:
        raise ValueError("MiniMax M2 needs --config with a run configuration or --model-path with a local model")
    args = cfg["args"]
    if len(args) < 2 or args[0] != "--model":
        raise ValueError("MiniMax M2 expects --model first in the run configuration")
    model = Path(args[1])
    if not model.is_absolute():
        model = Path(cfg.get("cwd") or ".") / model
    if not model.is_file():
        raise ValueError("MiniMax M2 model file not found")
    if config_path and model_path and Path(model_path).resolve() != model.resolve():
        raise ValueError("--model-path must name the same model file as --config")
    pairs = dict(zip(args, args[1:]))
    tokens = int(pairs.get("--context", 4096))
    if context is not None and context != tokens:
        raise ValueError("--context must match the MiniMax run configuration")
    return cfg, model.resolve(), tokens, pairs.get("--tier", "auto")


def run(a):
    try:
        cfg = config(a)
        if a.print_config:
            print(json.dumps(cfg, indent=2, ensure_ascii=False))
            return 0
        if not Path(cfg["exe"]).is_file():
            raise ValueError(f"build the strata-minimax-m2 target first, or use --exe ({cfg['exe']})")
        from serve import minimax_m2_kind as m2, server
        if a.plan:
            args = m2.engine_args(cfg)
            args[:2] = [args[1], "--plan"]
            return subprocess.run([cfg["exe"], *args], env=server.child_env(cfg)).returncode
        with tempfile.TemporaryDirectory(prefix="strata-m2-") as temp:
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            return server.main(["--engine", "strata", "--config", str(path),
                                "--host", "127.0.0.1", "--port", str(a.port)])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"strata minimax-m2: {exc}", file=sys.stderr)
        return 2
