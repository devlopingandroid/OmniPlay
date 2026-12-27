"""Low-latency voice-friendly response normalizer applied strictly before TTS synthesis."""

from __future__ import annotations

import re

_RAW_TOOL_TAG_RE = re.compile(
    r"<(?:tool_call|function_call|tool_response|think)>.*?</(?:tool_call|function_call|tool_response|think)>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_TOOL_TAG_RE = re.compile(
    r"</?(?:tool_call|function_call|tool_response|think)\b[^>]*>",
    re.IGNORECASE,
)
_RAW_TOOL_JSON_RE = re.compile(
    r"""\{\s*"(?:tool_calls|function|name)"\s*:\s*(?:\[|\{|").*?\}\s*""",
    re.DOTALL,
)
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://(?:www\.)?([a-zA-Z0-9.-]+)(?:/[^\s)>\]]*)?", re.IGNORECASE)
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_LINE_RE = re.compile(r"(?m)^\s*[-*•+]\s+")
_NUMBERED_LINE_RE = re.compile(r"(?m)^\s*(\d+)[.)]\s+")
_BOLD_ITALIC_RE = re.compile(r"(?<![A-Za-z0-9_])(\*{1,3}|_{2,3})(.+?)\1(?![A-Za-z0-9_])")

_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
_INLINE_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)")
_SINGLE_DOLLAR_LATEX_RE = re.compile(
    r"(^|[\s(])\$([^$\n]+?)\$(?=[\s.,;:!?)]|$)"
)
_FRAC_RE = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")

_RUPEE_RATE_RE = re.compile(
    r"(?:₹|INR)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*/\s*(month|mo|year|yr|day|week|hour|hr|visit)\b",
    re.IGNORECASE,
)
_RUPEE_RE = re.compile(r"₹\s*([0-9][0-9,]*(?:\.[0-9]+)?)")
_DOLLAR_RATE_RE = re.compile(
    r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*/\s*(month|mo|year|yr|day|week|hour|hr|visit)\b",
    re.IGNORECASE,
)
_DOLLAR_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

_LATEX_CMD_MAP: tuple[tuple[str, str], ...] = (
    (r"\\times\b", " times "),
    (r"\\cdot\b", " times "),
    (r"\\div\b", " divided by "),
    (r"\\approx\b", " approximately "),
    (r"\\pm\b", " plus or minus "),
    (r"\\neq\b", " not equal to "),
    (r"\\leq\b", " less than or equal to "),
    (r"\\geq\b", " greater than or equal to "),
    (r"\\%", "%"),
)

_UNIT_PERIOD_EXPAND = {
    "mo": "month",
    "yr": "year",
    "hr": "hour",
}


def _clean_latex_body(expr: str) -> str:
    body = expr.strip()
    body = _FRAC_RE.sub(r"\1 over \2", body)
    for pat, repl in _LATEX_CMD_MAP:
        body = re.sub(pat, repl, body)
    body = body.replace("{", "").replace("}", "")
    body = re.sub(r"\s+", " ", body).strip()
    return body


def _is_likely_latex_math(inner: str) -> bool:
    stripped = inner.strip()
    if not stripped:
        return False
    if "\\" in stripped or any(op in stripped for op in ("=", "+", "*", "^", "<", ">")):
        return True
    # Pure number wrapped in matching dollar delimiters like "$90$" or "$ 3.14 $":
    if re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", stripped):
        return True
    return False


def _replace_single_dollar_latex(match: re.Match[str]) -> str:
    prefix = match.group(1)
    inner = match.group(2)
    if _is_likely_latex_math(inner):
        return f"{prefix}{_clean_latex_body(inner)}"
    return match.group(0)


def normalize_text_for_speech(
    text: str,
    *,
    language: str = "en",
) -> str:
    """Convert rich LLM text into clean, accurate spoken prose suitable for Kokoro TTS.

    Preserves numbers, negative values, decimals, order/ticket identifiers,
    names, and 24-hour times while stripping Markdown, LaTeX delimiters, raw
    tool JSON, code blocks, URLs, and symbols. Designed specifically for
    spoken TTS input (stored chat text can remain rich if desired).
    """
    if not text or not text.strip():
        return ""

    out = text
    # 1. Remove any accidental raw tool tags or raw tool invocation JSON envelopes.
    out = _RAW_TOOL_TAG_RE.sub(" ", out)
    out = _UNCLOSED_TOOL_TAG_RE.sub(" ", out)
    out = _RAW_TOOL_JSON_RE.sub(" ", out)

    # 2. Strip fenced code blocks and inline code markers while keeping identifiers.
    out = _CODE_FENCE_RE.sub(" code snippet omitted ", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)

    # 3. Markdown links, images, and raw URLs.
    out = _MD_IMAGE_RE.sub(r"\1", out)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _URL_RE.sub(lambda m: m.group(1), out)

    # 4. LaTeX math (display, \(...\), and unambiguously mathematical $...$ like "$90$").
    out = _DISPLAY_MATH_RE.sub(
        lambda m: f" {_clean_latex_body(m.group(1) or m.group(2) or '')} ",
        out,
    )
    out = _INLINE_PAREN_MATH_RE.sub(
        lambda m: f" {_clean_latex_body(m.group(1))} ",
        out,
    )
    out = _SINGLE_DOLLAR_LATEX_RE.sub(_replace_single_dollar_latex, out)

    # 5. Spoken currency and unit rates (only after LaTeX $...$ math is unwrapped).
    if (language or "en").lower().startswith("en"):
        out = _RUPEE_RATE_RE.sub(
            lambda m: f"{m.group(1)} rupees per {_UNIT_PERIOD_EXPAND.get(m.group(2).lower(), m.group(2).lower())}",
            out,
        )
        out = _RUPEE_RE.sub(r"\1 rupees", out)
        out = _DOLLAR_RATE_RE.sub(
            lambda m: f"{m.group(1)} dollars per {_UNIT_PERIOD_EXPAND.get(m.group(2).lower(), m.group(2).lower())}",
            out,
        )
        out = _DOLLAR_RE.sub(r"\1 dollars", out)
        out = _PERCENT_RE.sub(r"\1 percent", out)
        out = re.sub(r"\bkm/h\b", "kilometers per hour", out, flags=re.IGNORECASE)
        out = re.sub(r"\bm/s\b", "meters per second", out, flags=re.IGNORECASE)

    # 6. Markdown structural cleanup (preserve minus signs, decimals, NR-1001, and snake_case).
    out = _HEADING_RE.sub("", out)
    out = _BULLET_LINE_RE.sub("", out)
    out = _NUMBERED_LINE_RE.sub(r"\1. ", out)
    # Apply twice to handle nested emphasis cleanly without mangling underscores inside identifiers.
    out = _BOLD_ITALIC_RE.sub(r"\2", out)
    out = _BOLD_ITALIC_RE.sub(r"\2", out)

    # 7. Clean excess punctuation & whitespace while keeping sentence breaks natural.
    out = re.sub(r"(?:(?<=[.!?,;:])\s*\r?\n+|\r\n|\r|\n+)", lambda m: " " if m.group(0).lstrip().startswith(("\r", "\n")) and re.search(r"[.!?,;:]\s*$", m.group(0)) else ". ", out)
    out = re.sub(r"\s*([.,;:!?])+", lambda m: m.group(0)[-1], out)
    out = re.sub(r"([.,;:!?])\1{2,}", r"\1", out)
    out = re.sub(r"^\s*[,;.]+\s*", "", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out
