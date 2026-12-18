"""MiniMax's XML wrapper and named parameters, translated for Strata's stream parser."""
import re

OPEN = "<minimax:tool_call>"
CLOSE = "</minimax:tool_call>"
_INVOKE = re.compile(r'<invoke\s+name="([^"<>\r\n]+)"\s*>')
_PARAM = re.compile(r'<parameter\s+name="([^"<>\r\n]+)"\s*>')


def declarations(tools):
    # Strata passes plain schemas to every family. The MiniMax template
    # renders tool.function rather than tool.
    return [{"type": "function", "function": t} if "function" not in t else t for t in tools or []]


def force_text(force):
    if not force:
        return force
    match = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not match:
        return force
    name = match.group(1)
    if name and not _INVOKE.fullmatch(f'<invoke name="{name}">'):
        raise ValueError("invalid MiniMax tool name")
    return OPEN + "\n" + (f'<invoke name="{name}">\n' if name else "")


class MiniMaxDialect:
    """One wrapper may hold several invocations. Only reinterpret structural
    tags at their expected positions. Stream the parameter body unchanged."""

    def __init__(self):
        self.state = "text"
        self.buf = ""

    def feed(self, delta, final=False):
        self.buf += delta
        out = []
        while self.buf:
            if self.state in ("text", "value"):
                tag = OPEN if self.state == "text" else "</parameter>"
                i = self.buf.find(tag)
                if i < 0:
                    # Leave only a possible partial delimiter across calls.
                    cut = len(self.buf)
                    if not final:
                        mark = self.buf.rfind("<", max(0, cut - len(tag)))
                        if mark >= 0 and tag.startswith(self.buf[mark:]):
                            cut = mark
                    out.append(self.buf[:cut])
                    self.buf = self.buf[cut:]
                    break
                out.append(self.buf[:i])
                self.buf = self.buf[i+len(tag):]
                if self.state == "text":
                    self.state = "wrapper"
                else:
                    out.append("\n</parameter>\n")
                    self.state = "args"
                continue
            self.buf = self.buf.lstrip()
            wrapper = self.state == "wrapper"
            end = CLOSE if wrapper else "</invoke>"
            if self.buf.startswith(end):
                self.buf = self.buf[len(end):]
                self.state = "text" if wrapper else "wrapper"
                if not wrapper:
                    out.append("</function>\n</tool_call>")
                continue
            m = (_INVOKE if wrapper else _PARAM).match(self.buf)
            if m:
                self.buf = self.buf[m.end():]
                if wrapper:
                    out.append(f"<tool_call>\n<function={m.group(1)}>\n")
                    self.state = "args"
                else:
                    out.append(f"<parameter={m.group(1)}>\n")
                    self.state = "value"
                continue
            if not final and ">" not in self.buf and len(self.buf) <= 4096:
                break
            # A malformed or truncated name is not a tool. Preserve its text.
            if wrapper and self.buf:
                out.append(OPEN)
            self.state = "text"
        return "".join(out)
