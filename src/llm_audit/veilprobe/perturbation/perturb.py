from __future__ import annotations

from typing import Any, Dict, List, Tuple

from tqdm import tqdm

from llm_audit.llm_clients.hf_client import HFCausalClient
from llm_audit.utils.seed import set_seed

from .stopwords import get_stopwords
from .synonyms import MaskLMSuggester, pick_synonym
from .token_importance import WordScore, aggregate_to_words, compute_token_saliency


def _parse_gamma(gamma: float) -> float:
    """
    VeilProbe paper uses gamma=10 to denote Top-10% important words.
    For backward compatibility:
      - if 0 < gamma <= 1: treat as fraction
      - if 1 < gamma <= 100: treat as percentage
    """
    g = float(gamma)
    if g <= 0:
        return 0.0
    if g <= 1.0:
        return g
    if g <= 100.0:
        return g / 100.0
    return min(1.0, g / 100.0)


def _avg_word_scores(
    text: str,
    proxies: List[HFCausalClient],
    cfg: Dict[str, Any],
    max_len: int,
) -> List[WordScore]:
    """
    Compute word-level importance by averaging token-importance across proxies.

    IMPORTANT:
    - Must pass `cfg` into compute_token_saliency() so OT params in YAML (ot_num_beams, ipot_max_iter, etc.) take effect.
    """
    per_proxy: List[List[WordScore]] = []
    for p in proxies:
        # New API (paper-aligned): compute_token_saliency(client, text, cfg=..., max_len=...)
        # Backward compatible fallback if old signature doesn't accept cfg=
        try:
            sal, offsets = compute_token_saliency(p, text, cfg=cfg, max_len=max_len)
        except TypeError:
            sal, offsets = compute_token_saliency(p, text, max_len=max_len)

        per_proxy.append(aggregate_to_words(text, sal, offsets))

    # Align by (start,end,word)
    spans = {}
    for ws in per_proxy:
        for w in ws:
            spans[(w.start, w.end, w.word)] = 0.0

    # Average scores
    out: List[WordScore] = []
    for (s, e, wtxt) in spans.keys():
        vals = []
        for ws in per_proxy:
            v = 0.0
            for w in ws:
                if w.start == s and w.end == e:
                    v = float(w.score)
                    break
            vals.append(v)
        out.append(WordScore(wtxt, s, e, float(sum(vals) / max(1, len(vals)))))

    out.sort(key=lambda x: x.score, reverse=True)
    return out


def perturb_text_multi(
    text: str,
    proxy_clients: List[HFCausalClient],
    cfg: Dict[str, Any],
) -> Tuple[str, List[Dict[str, Any]]]:
    gamma = _parse_gamma(float(cfg.get("gamma", 10)))
    _mc_raw = cfg.get("max_changes", 6)

    max_changes = None  # None => no explicit cap (paper-aligned option)
    if _mc_raw is not None:
        try:
            max_changes = int(_mc_raw)
        except Exception:
            max_changes = 6
        if max_changes <= 0:
            max_changes = None

    min_word_len = int(cfg.get("min_word_len", 4))
    stop = get_stopwords(str(cfg.get("stopwords_lang", "en")))
    strategy = str(cfg.get("synonym_strategy", "wordnet"))
    max_len = int(cfg.get("max_len", 256))

    if not proxy_clients:
        raise ValueError("proxy_clients is empty")

    # IMPORTANT: pass cfg so OT params are honored
    words = _avg_word_scores(text, proxy_clients, cfg=cfg, max_len=max_len)

    # filter candidates
    cands = [w for w in words if len(w.word) >= min_word_len and w.word.lower() not in stop]
    if len(cands) == 0 or gamma <= 0.0:
        return text, []

    k = max(1, int(round(len(cands) * gamma)))
    if max_changes is not None:
        k = min(k, max_changes)
    k = min(k, len(cands))

    # optional MLM suggester (for masklm strategy)
    suggester = None
    if strategy.lower() in {"masklm", "mlm"}:
        suggester = MaskLMSuggester(
            model_name=str(cfg.get("masklm_model", "bert-base-uncased")),
            device=str(cfg.get("proxy_device", "cpu")),
        )

    out = text
    changes: List[Dict[str, Any]] = []

    # apply replacements from right-to-left to keep offsets valid
    selected = sorted(cands[:k], key=lambda x: x.start, reverse=True)
    for w in selected:
        repl = pick_synonym(w.word, strategy=strategy, suggester=suggester, context=out, span=(w.start, w.end))
        if repl is None or repl.strip() == "" or repl.lower() == w.word.lower():
            continue

        # preserve capitalization
        if w.word and w.word[0].isupper():
            repl = repl.capitalize()

        out = out[: w.start] + repl + out[w.end :]
        changes.append({"from": w.word, "to": repl, "start": w.start, "end": w.end, "score": float(w.score)})

    return out, changes


def perturb_text(text: str, proxy: HFCausalClient, cfg: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    """Backward-compatible single-proxy API."""
    return perturb_text_multi(text, [proxy], cfg)


def perturb_batch(
    rows: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    proxy_clients: List[HFCausalClient],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    set_seed(seed)
    out = []
    for r in tqdm(rows, desc="perturb"):
        pert, ch = perturb_text_multi(str(r["text"]), proxy_clients, cfg)
        out.append({**r, "perturbed_text": pert, "changes": ch})
    return out
