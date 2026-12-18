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
        self.opener = OPEN

    def feed(self, delta, final=False):
        self.buf += delta
        out = []
        while self.buf:
            if self.state in ("text", "value"):
                # M2 may start with the short wrapper and end with the
                # special MiniMax token in the very same tool call.
                tags = (OPEN, "<tool_call>") if self.state == "text" else ("</parameter>",)
                found = [(i, tag) for tag in tags if (i := self.buf.find(tag)) >= 0]
                if not found:
                    # Leave only a possible partial delimiter across calls.
                    cut = len(self.buf)
                    if not final:
                        mark = self.buf.rfind("<", max(0, cut - len(tags[0])))
                        if mark >= 0 and any(tag.startswith(self.buf[mark:]) for tag in tags):
                            cut = mark
                    out.append(self.buf[:cut])
                    self.buf = self.buf[cut:]
                    break
                i, tag = min(found)
                out.append(self.buf[:i])
                self.buf = self.buf[i+len(tag):]
                if self.state == "text":
                    self.opener = tag
                    self.state = "wrapper"
                else:
                    out.append("\n</parameter>\n")
                    self.state = "args"
                continue
            self.buf = self.buf.lstrip()
            wrapper = self.state == "wrapper"
            ends = (CLOSE, "</tool_call>") if wrapper else ("</invoke>",)
            end = next((s for s in ends if self.buf.startswith(s)), None)
            if end:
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
                out.append(self.opener)
            self.state = "text"
        return "".join(out)
