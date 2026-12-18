"""MiniMax M2.7, Linux CUDA. Only data files are read from a model bundle."""
import json
from pathlib import Path
import secrets

ARCH = "minimax-m2"
EXE = "strata-minimax-m2"
EOS = 200020


def is_m2(cfg):
    return cfg.get("arch") == ARCH


def is_engine(exe, args):
    return Path(str(exe)).name == EXE or (
        len(args) >= 2 and args[0] == "--model" and str(args[1]).endswith(".m2rp"))


def engine_args(cfg):
    args = list(cfg["args"])
    if len(args) < 2 or args[0] != "--model" or "--batch" in args:
        raise ValueError("MiniMax M2 needs --model MODEL and --prefill-batch for the prompt chunk size")
    return args


def tokenizer(root):
    """Use Strata's byte decoder, special-token escaping and incremental encoder."""
    import strata_tokenizer as st
    data = json.loads((Path(root) / "tokenizer.json").read_text(encoding="utf-8"))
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
    if None in tokens or tokens[200019:200021] != ["]~b]", "[e~["] or tokens[200050:200052] != ["<think>", "</think>"]:
        raise ValueError("unexpected MiniMax M2.7 vocabulary")
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    tok = st.Tokenizer(tokens, merges, types, "o200k", {"eos": EOS}, normalizer="nfc")
    tok.ignore_merges = bool(model.get("ignore_merges", False))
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
