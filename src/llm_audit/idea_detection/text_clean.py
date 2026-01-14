from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List


_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_LATEX_CMD_RE = re.compile(r"\\\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^\}]*\})?", re.MULTILINE)
_LATEX_MATH_RE = re.compile(r"\$\$.*?\$\$|\$.*?\$", re.DOTALL)
_CITATION_RE = re.compile(r"\[[0-9,\s]+\]", re.MULTILINE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class CleanConfig:
    """Text cleaning / truncation used before embedding.

    Rationale: arXiv-like text contains URLs/LaTeX/citations; long noisy tails can dominate embeddings.
    """

    strip_urls: bool = True
    strip_citations: bool = True
    strip_latex: bool = True
    strip_latex_math: bool = True
    lowercase: bool = False
    max_chars: int = 1200
    collapse_whitespace: bool = True


def clean_text(s: str, cfg: CleanConfig) -> str:
    if s is None:
        return ""
    t = str(s)

    if cfg.strip_urls:
        t = _URL_RE.sub(" ", t)
    if cfg.strip_citations:
        t = _CITATION_RE.sub(" ", t)
    if cfg.strip_latex_math:
        t = _LATEX_MATH_RE.sub(" ", t)
    if cfg.strip_latex:
        t = _LATEX_CMD_RE.sub(" ", t)

    if cfg.collapse_whitespace:
        t = _WHITESPACE_RE.sub(" ", t)
    t = t.strip()
    if cfg.lowercase:
        t = t.lower()

    if cfg.max_chars and len(t) > int(cfg.max_chars):
        t = t[: int(cfg.max_chars)].rstrip()
    return t


def clean_many(texts: Iterable[str], cfg: CleanConfig) -> List[str]:
    return [clean_text(t, cfg) for t in texts]
