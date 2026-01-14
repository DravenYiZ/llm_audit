from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import nltk
from nltk.corpus import wordnet as wn

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from llm_audit.utils.hf_device import prepare_inputs_for_hf_model, model_uses_device_map


def _ensure_wordnet() -> None:
    try:
        wn.synsets("dog")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']+")


@dataclass
class RewriteConfig:
    method: str = "wordnet"
    gamma: float = 0.15
    max_changes: int = 6
    min_word_len: int = 4
    seed: int = 42
    min_char_diff_ratio: float = 0.01

    paraphrase_model: str = "t5-small"
    paraphrase_prefix: str = "paraphrase: "
    paraphrase_max_new_tokens: int = 96
    paraphrase_temperature: float = 0.9
    paraphrase_top_p: float = 0.95
    paraphrase_device: str = "cpu"
    paraphrase_dtype: str = "float16"


class HFParaphraser:
    def __init__(self, cfg: RewriteConfig, cache_dir: Optional[str] = None):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.paraphrase_model, cache_dir=cache_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(cfg.paraphrase_model, cache_dir=cache_dir)

        self.base_device = torch.device(cfg.paraphrase_device)
        dt = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(str(cfg.paraphrase_dtype).lower(), torch.float16)

        try:
            if not model_uses_device_map(self.model):
                self.model.to(device=self.base_device, dtype=dt)
        except Exception:
            try:
                self.model.to(device=self.base_device)
            except Exception:
                pass

        self.model.eval()

    @torch.no_grad()
    def paraphrase(self, text: str, n: int = 1) -> List[str]:
        t = str(text)
        prefix = self.cfg.paraphrase_prefix or ""
        enc = self.tokenizer(
            prefix + t,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=self.base_device)

        temp = float(self.cfg.paraphrase_temperature)
        top_p = float(self.cfg.paraphrase_top_p)
        do_sample = True if temp > 0 else False

        out = self.model.generate(
            **inputs,
            max_new_tokens=int(self.cfg.paraphrase_max_new_tokens),
            do_sample=do_sample,
            temperature=max(temp, 1e-6) if do_sample else None,
            top_p=top_p if do_sample else None,
            num_return_sequences=int(max(1, n)),
            num_beams=1 if do_sample else int(max(1, n)),
        )

        dec = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        seen = set()
        res: List[str] = []
        for s in dec:
            s = (s or "").strip()
            if not s:
                continue
            if s in seen:
                continue
            seen.add(s)
            res.append(s)
        return res


def _wordnet_synonyms(word: str) -> List[str]:
    _ensure_wordnet()
    syns = set()
    w0 = word.lower()
    for s in wn.synsets(word):
        for l in s.lemmas():
            w = l.name().replace("_", " ").lower()
            if w != w0 and w.isalpha():
                syns.add(w)
    return list(syns)


def _simple_stopwords() -> set:
    return {
        "the","a","an","and","or","to","of","in","on","for","with","by","from","as","at",
        "is","are","was","were","be","been","this","that","these","those","we","our","their",
        "they","it","its","can","may","might","also","not",
    }


def _char_diff_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    from difflib import SequenceMatcher
    return 1.0 - float(SequenceMatcher(None, a, b).ratio())


def wordnet_rewrite(text: str, cfg: RewriteConfig) -> Tuple[str, Dict[str, int]]:
    random.seed(int(cfg.seed))
    t = str(text)
    tokens = list(_WORD_RE.finditer(t))
    if not tokens:
        return t, {"changes": 0, "candidates": 0}

    stop = _simple_stopwords()
    cands: List[Tuple[int, int, str]] = []
    for m in tokens:
        w = m.group(0)
        wl = w.lower()
        if len(w) < int(cfg.min_word_len):
            continue
        if wl in stop:
            continue
        cands.append((m.start(), m.end(), w))

    if not cands:
        return t, {"changes": 0, "candidates": 0}

    n_try = max(1, int(round(len(cands) * float(cfg.gamma))))
    n_try = min(n_try, int(cfg.max_changes))

    picked = random.sample(cands, k=min(n_try, len(cands)))
    picked.sort(key=lambda x: x[0], reverse=True)

    changes = 0
    for s, e, w in picked:
        syns = _wordnet_synonyms(w)
        if not syns:
            continue
        rep = random.choice(syns)
        if rep.lower() == w.lower():
            continue
        t = t[:s] + rep + t[e:]
        changes += 1

    if _char_diff_ratio(text, t) < float(cfg.min_char_diff_ratio):
        return str(text), {"changes": 0, "candidates": len(cands)}

    return t, {"changes": changes, "candidates": len(cands)}


def rewrite_text(
    text: str,
    cfg: RewriteConfig,
    paraphraser: Optional[HFParaphraser] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[str, Dict[str, int]]:
    m = (cfg.method or "wordnet").lower()
    if m in {"none", "identity"}:
        return str(text), {"changes": 0, "candidates": 0}
    if m == "wordnet":
        return wordnet_rewrite(text, cfg)
    if m in {"hf", "hf_paraphrase", "paraphrase"}:
        paraphraser = paraphraser or HFParaphraser(cfg, cache_dir=cache_dir)
        outs = paraphraser.paraphrase(str(text), n=1)
        if not outs:
            return str(text), {"changes": 0, "candidates": 0}
        cand = outs[0]
        if _char_diff_ratio(text, cand) < float(cfg.min_char_diff_ratio):
            return str(text), {"changes": 0, "candidates": 0}
        return cand, {"changes": 1, "candidates": 1}
    raise ValueError(f"Unknown rewrite method: {cfg.method}")
