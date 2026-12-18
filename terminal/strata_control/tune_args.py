"""Pure argument helpers shared by Terminal tuning and source calibration."""

from __future__ import annotations

from pathlib import Path


def arg_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def with_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    """`args` with `flag value` set (replaced if present), or removed when value is None."""
    out = list(args)
    if flag in out:
        i = out.index(flag)
        del out[i:i + 2]
    if value is not None:
        out += [flag, value]
    return out


def worker_candidates(default: int, extra=()) -> list[int]:
    """The engine's own count, and fewer: two thirds, a half and a quarter (at least 2), plus `extra` (the P-cores
    minus one on a hybrid CPU, one socket's cores minus one on a 2-socket PC), without repeats.  Bench #780 #815
    #707 #674: 4 beat 15 by 28.7% on 8P + 16E; 17-18 beat 35 by ~20% on 2-socket Xeons."""
    c = [default]
    for w in (round(default * 2 / 3), round(default / 2), round(default / 4), *extra):
        if 2 <= w < default and w not in c:
            c.append(w)
    return c


def minimax_read_only(args, cwd=None):
    """Never collect heat from the calibration prompts in a person's profile."""
    target = arg_value(args, "--expert-profile-save")
    if target is None:
        return list(args)
    out = with_arg(with_arg(args, "--expert-profile-save", None), "--expert-profile-save-every", None)
    if (Path(cwd or ".") / target).is_file():
        out = with_arg(out, "--expert-profile", target)
    return out
