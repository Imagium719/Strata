"""MiniMax M2.7, Windows and Linux CUDA. Only data files are read from a model bundle."""
import json
from pathlib import Path
import secrets
import sys

ARCH = "minimax-m2"
EXE = "strata-minimax-m2.exe" if sys.platform == "win32" else "strata-minimax-m2"
EOS = 200020

# The M2 template has a thinking switch but no effort words. These are
# server-side limits for the reasoning span, in generated tokens.
EFFORT_BUDGETS = {"minimal": 1024, "low": 2048, "medium": 4096, "high": 8192, "xhigh": 16384}


def is_m2(cfg):
    return cfg.get("arch") == ARCH


def is_engine(exe, args):
    return Path(str(exe)).name.lower().removesuffix(".exe") == "strata-minimax-m2" or (
        len(args) >= 2 and args[0] == "--model" and (
            str(args[1]).endswith(".m2rp") or
            (str(args[1]).endswith(".gguf") and "--balance-layers" in args and "--prefill-batch" in args)))


def engine_args(cfg):
    args = list(cfg["args"])
    if len(args) < 2 or args[0] != "--model" or "--batch" in args:
        raise ValueError("MiniMax M2 needs --model MODEL and --prefill-batch for the prompt chunk size")
    if cfg.get("vram_elastic") is True and "--vram-elastic" not in args:
        args.append("--vram-elastic")
        if cfg.get("vram_segment_mib") is not None and "--vram-segment-mib" not in args:
            args.extend(["--vram-segment-mib", str(int(cfg["vram_segment_mib"]))])
    return args


def tokenizer(root):
    """Use Strata's byte decoder, special-token escaping and incremental encoder."""
    import strata_tokenizer as st
    root = Path(root)
    if root.suffix == ".gguf" and root.is_file():
        from strata_control.minimax_gguf import header
        md = header(root).metadata
        template = md.get("tokenizer.chat_template")
        if (md.get("tokenizer.ggml.pre") != ARCH or md.get("tokenizer.ggml.model") != "gpt2"
                or md.get("tokenizer.ggml.eos_token_id") != EOS or not isinstance(template, str)
                or "<minimax:tool_call>" not in template):
            raise ValueError("expected a MiniMax M2.7 BPE and chat template in the first GGUF shard")
        # GGUF pads this 200054-token vocabulary to 200064 embedding rows.
        tok = _build(st, md["tokenizer.ggml.tokens"][:200054], md["tokenizer.ggml.merges"],
                     md["tokenizer.ggml.token_type"][:200054], md.get("tokenizer.ggml.ignore_merges"))
        tok.minimax_template = template
        return tok
    data = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))
    model = data["model"]
    parts = data["pre_tokenizer"]["pretokenizers"]
    if (model["type"] != "BPE" or parts[0]["pattern"]["Regex"] != st.O200K_PATTERN
            or parts[1]["type"] != "ByteLevel" or data["normalizer"] != {"type": "NFC"}):
        raise ValueError("expected MiniMax M2.7 NFC and o200k byte-level BPE")
    tokens = [None] * 200054
    types = [1] * len(tokens)
    for text, i in model["vocab"].items():
        tokens[i] = text
    for item in data["added_tokens"]:
        i = item["id"]
        tokens[i], types[i] = item["content"], 3 if item["special"] else 4
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    return _build(st, tokens, merges, types, model.get("ignore_merges"))


def _build(st, tokens, merges, types, ignore_merges):
    if (len(types) != 200054 or len(tokens) != 200054 or None in tokens
            or tokens[200019:200021] != ["]~b]", "[e~["] or tokens[200050:200052] != ["<think>", "</think>"]):
        raise ValueError("unexpected MiniMax M2.7 vocabulary")
    tok = st.Tokenizer(tokens, merges, types, "o200k", {"eos": EOS}, normalizer="nfc")
    tok.ignore_merges = bool(ignore_merges)
    return tok


def sampling_keys(sampling):
    # A zero top-k disables the cut. M2 has no fixed-size list of 64 candidates.
    keys = []
    for name, wire in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                       ("min_p", "min_p"), ("repetition_penalty", "penalty_repeat"),
                       ("frequency_penalty", "penalty_freq"), ("presence_penalty", "penalty_present"),
                       ("penalty_last_n", "penalty_last_n")):
        v = sampling.get(name)
        if type(v) in (int, float):
            keys.append(f"{wire}={v}")
    seed = sampling.get("seed")
    keys.append(f"seed={seed % 2**64 if type(seed) is int else secrets.randbits(63)}")
    tune = sampling.get("strata_tune")
    if isinstance(tune, dict):
        for name, wire, limit in (("pcie_frac", "pcie_frac", 1), ("prefill_pipe", "pipe", 262144)):
            v = tune.get(name)
            if type(v) in (int, float) and 0 <= v <= limit:
                keys.append(f"{wire}={float(v)!r}")
        aux = tune.get("aux_cpus")
        if type(aux) in (bool, int) and aux in (0, 1):
            keys.append(f"aux_cpus={int(aux)}")
    if sampling.get("strata_checkpoint") is False:
        keys.append("ckpt=0")
    from serve import logit_bias
    from serve.server_parts.core import allowed_ids, top_logprobs
    k = top_logprobs(sampling)
    if k is not None:
        keys.append(f"logprobs={k}")
        allowed = allowed_ids(sampling)
        if allowed:
            keys.append("allowed=" + ",".join(str(i) for i in allowed))
    return " " + " ".join(keys) + logit_bias.engine_key(sampling.get("logit_bias"))


def refuse(engine, req):
    if getattr(engine, "minimax_m2_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if (top_logprobs(req) is not None or req.get("logit_bias")) and getattr(engine, "info", {}).get("logit_bias") != 1:
        raise ValueError("rebuild the MiniMax M2 engine for logprobs or logit_bias")
    if any(not isinstance(t, dict) for t in req.get("tools") or []):
        raise ValueError("expected a list of tool schemas")
