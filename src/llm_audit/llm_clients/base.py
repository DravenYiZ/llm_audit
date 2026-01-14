from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Union


@dataclass
class GenerationConfig:
    """
    Unified generation config.

    Compatibility notes:
    - Some modules use `n_suffixes` (VeilProbe-style sampling).
    - Some clients use `n` (generic naming).
    We keep both and sync them.
    """
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0

    # Optional stop sequences. Most clients will ignore this if unsupported.
    stop: Optional[Union[str, Sequence[str]]] = None

    # Generic name (some code uses this)
    n: int = 1
    # VeilProbe naming (some code uses this)
    n_suffixes: Optional[int] = None

    def __post_init__(self) -> None:
        # Ensure both names are always available and consistent.
        if self.n_suffixes is None:
            self.n_suffixes = int(self.n)
        self.n = int(self.n_suffixes)


class BaseLLMClient(Protocol):
    """
    Canonical client interface used throughout the repo.
    Use Protocol to support both class-based clients and duck-typed clients.
    """

    def generate(self, prompt: str, cfg: GenerationConfig) -> List[str]:
        ...


# Backward-compatible alias (some code imports LLMClient)
LLMClient = BaseLLMClient
