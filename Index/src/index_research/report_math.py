from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Formula:
    ordinal: int
    start: int
    end: int
    line: int
    display: bool
    latex: str


def escaped(text, index):
    count = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        count += 1
        index -= 1
    return bool(count % 2)


def math_visible_source(text):
    """Mask fenced and inline code, preserving every character offset/newline."""
    data = list(text)
    offset = 0
    fence = None
    for line in text.splitlines(keepends=True):
        opening = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if fence is not None or opening:
            for j, c in enumerate(line):
                if c != "\n":
                    data[offset + j] = " "
            if fence is None:
                fence = (opening.group(1)[0], len(opening.group(1)))
            elif re.match(
                r"^\s{0,3}" + re.escape(fence[0]) + "{" + str(fence[1]) + r",}\s*$",
                line,
            ):
                fence = None
        offset += len(line)
    masked = "".join(data)
    i = 0
    while i < len(masked):
        if masked[i] != "`":
            i += 1
            continue
        end = i + 1
        while end < len(masked) and masked[end] == "`":
            end += 1
        token = masked[i:end]
        close = masked.find(token, end)
        if close < 0:
            i = end
            continue
        for j in range(i, close + len(token)):
            if data[j] != "\n":
                data[j] = " "
        i = close + len(token)
    return "".join(data)


def extract_formulas(text):
    source = math_visible_source(text)
    result = []
    i = 0
    while i < len(source):
        if source[i] != "$" or escaped(source, i):
            i += 1
            continue
        display = source.startswith("$$", i)
        width = 2 if display else 1
        j = i + width
        while j < len(source):
            if (
                source[j] == "$"
                and not escaped(source, j)
                and (not display or source.startswith("$$", j))
            ):
                break
            j += 1
        if j >= len(source):
            raise ValueError(
                f"Unclosed math delimiter at line {source.count(chr(10),0,i)+1}"
            )
        body = text[i + width : j]
        if not body.strip():
            raise ValueError("Empty math formula")
        if not display and "\n" in body:
            raise ValueError("Inline math must stay on one source line")
        result.append(
            Formula(
                len(result),
                i,
                j + width,
                text.count("\n", 0, i) + 1,
                display,
                body.strip(),
            )
        )
        i = j + width
    return result
