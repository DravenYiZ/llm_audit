from __future__ import annotations

import random
from typing import List, Optional, Tuple, Any

import nltk
from nltk.corpus import wordnet as wn

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

from llm_audit.utils.hf_device import prepare_inputs_for_hf_model, model_uses_device_map


_WORDNET_READY = False


def _ensure_wordnet() -> None:
    global _WORDNET_READY
    if _WORDNET_READY:
        return
    try:
        wn.synsets("dog")
        _WORDNET_READY = True
        return
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        wn.synsets("dog")
        _WORDNET_READY = True


def wordnet_synonyms(word: str) -> List[str]:
    _ensure_wordnet()
    w0 = (word or "").strip().lower()
    if not w0:
        return []
    syns = set()
    for s in wn.synsets(w0):
        for l in s.lemmas():
            w = l.name().replace("_", " ").strip().lower()
            if w and w != w0:
                syns.add(w)
    return list(syns)


class MaskLMSuggester:
    """
    Masked-LM suggester with unified input placement:
    - if model uses device_map => keep inputs on CPU
    - else => move to embedding device
    """

    def __init__(self, model_name: str = "bert-base-uncased", device: str = "cpu") -> None:
        self.device = str(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)

        # best-effort single-device move (most masked LMs are small)
        try:
            if self.device.startswith("cuda") and torch.cuda.is_available():
                self.model.to(self.device)
            else:
                self.model.to("cpu")
        except Exception:
            self.model.to("cpu")

        self.model.eval()

    @torch.no_grad()
    def suggest(
        self,
        context: str,
        target_word: str,
        topk: int = 10,
        span: Optional[Tuple[int, int]] = None,
    ) -> List[str]:
        if not context or not target_word:
            return []

        mask_token = self.tok.mask_token
        if not mask_token:
            return []

        ctx = str(context)
        tgt = str(target_word)

        # mask by span if provided
        if span is not None:
            try:
                s, e = int(span[0]), int(span[1])
                if 0 <= s < e <= len(ctx):
                    masked = ctx[:s] + mask_token + ctx[e:]
                else:
                    span = None
                    masked = ctx
            except Exception:
                span = None
                masked = ctx
        else:
            masked = ctx

        if span is None:
            idx = masked.lower().find(tgt.lower())
            if idx < 0:
                return []
            masked = masked[:idx] + mask_token + masked[idx + len(tgt) :]

        enc = self.tok(masked, return_tensors="pt")
        base_device = torch.device(self.device if (self.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=base_device)

        logits = self.model(**inputs).logits[0]

        mi = (inputs["input_ids"][0] == self.tok.mask_token_id).nonzero(as_tuple=True)[0]
        if len(mi) == 0:
            return []

        probs = logits[int(mi[0])].softmax(dim=-1)
        top = torch.topk(probs, k=int(topk))

        toks = [self.tok.decode([int(i)]).strip() for i in top.indices]
        toks = [t for t in toks if t.isalpha() and t.lower() != tgt.lower()]
        return toks


def pick_synonym(
    word: str,
    context: str,
    strategy: str,
    masklm: Any = None,
    suggester: Any = None,  # <-- compat: newer code passes suggester=
    span: Optional[Tuple[int, int]] = None,
    topk: int = 15,
) -> Optional[str]:
    """
    Compatibility:
    - old: pick_synonym(word, context, strategy, masklm=None)
    - new: pick_synonym(w.word, strategy=..., suggester=..., context=..., span=...)
    """
    w = (word or "").strip()
    ctx = "" if context is None else str(context)
    strat = (strategy or "").strip().lower()

    if strat == "wordnet":
        cands = [x for x in wordnet_synonyms(w) if x.isalpha()]
        return random.choice(cands) if cands else None

    if strat in {"masklm", "mlm"}:
        mlm = suggester if suggester is not None else masklm
        if mlm is None:
            mlm = MaskLMSuggester()

        if hasattr(mlm, "suggest") and callable(getattr(mlm, "suggest")):
            cands = mlm.suggest(ctx, w, topk=int(topk), span=span)
        elif callable(mlm):
            try:
                cands = mlm(context=ctx, target_word=w, topk=int(topk), span=span)
            except TypeError:
                cands = mlm(ctx, w, int(topk))
        else:
            cands = []

        if not cands:
            return None
        return str(cands[0]).strip() if str(cands[0]).strip() else None

    return None
