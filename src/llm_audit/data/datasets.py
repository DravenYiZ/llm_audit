from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import hashlib
import json
import random
import requests
from tqdm import tqdm

from llm_audit.utils.jsonl import write_jsonl


def _split_continuation_words(text: str, prompt_words: int, gt_words: int) -> Tuple[str, str]:
    """Split text into a prompt prefix and a ground-truth continuation by word counts.

    This is intentionally simple and tokenizer-agnostic to keep dataset preparation lightweight and stable across LLMs.
    """
    words = (text or "").strip().split()
    if not words:
        return "", ""
    pw = max(1, int(prompt_words))
    gw = max(1, int(gt_words))
    prompt = " ".join(words[:pw]).strip()
    gt = " ".join(words[pw: pw + gw]).strip()
    return prompt, gt




def _split_continuation_tokens(
    text: str,
    prompt_tokens: int,
    gt_tokens: int,
    tokenizer_name: str,
) -> Tuple[str, str]:
    """Split text into prompt and ground-truth continuation by *token* counts.

    This aligns better with VeilProbe-main's `seq128` setting, which is typically token-based.
    """
    from transformers import AutoTokenizer  # local import to keep dataset prep lightweight

    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    ids = tok.encode(text or "", add_special_tokens=False)
    if len(ids) == 0:
        return "", ""
    p = ids[: max(0, int(prompt_tokens))]
    g = ids[max(0, int(prompt_tokens)) : max(0, int(prompt_tokens)) + max(0, int(gt_tokens))]
    prompt = tok.decode(p, skip_special_tokens=True)
    gt = tok.decode(g, skip_special_tokens=True)
    return prompt.strip(), gt.strip()
def _apply_text_split(rows: List[Dict[str, Any]], split_cfg: Dict[str, Any]) -> None:
    """Mutate rows in-place to add fields used by VeilProbe-style sampling and Step2 features.

    Adds:
      - prompt: the prefix used as the LLM input
      - gt_suffix: the ground-truth continuation segment

    Optional behavior (recommended for VeilProbe paper alignment):
      - overwrite_text: if True, move original r['text'] -> r['raw_text'] and set r['text'] = prompt
        so the rest of the pipeline (sampling/perturb/mapper/features) uses the prompt prefix.

    Supported modes:
      - continuation_words: split by word counts
      - continuation_tokens: split by tokenizer token counts (closer to VeilProbe-main `seq128`)
    """
    if not split_cfg or not bool(split_cfg.get("enabled", False)):
        return

    mode = str(split_cfg.get("mode", "continuation_words")).lower()
    if mode not in {"continuation_words", "words", "continuation_tokens", "tokens"}:
        raise ValueError(f"Unsupported dataset.split.mode: {mode}")

    overwrite_text = bool(split_cfg.get("overwrite_text", True))

    # Defaults: VeilProbe-main commonly uses seq128
    prompt_words = int(split_cfg.get("prompt_words", 128))
    gt_words = int(split_cfg.get("gt_words", 128))
    prompt_tokens = int(split_cfg.get("prompt_tokens", 128))
    gt_tokens = int(split_cfg.get("gt_tokens", 128))

    tokenizer_name = str(split_cfg.get("tokenizer_name") or "").strip()

    for r in rows:
        original = str(r.get("text", "") or "")
        if not original.strip():
            r.setdefault("prompt", "")
            r.setdefault("gt_suffix", "")
            continue

        if mode in {"continuation_tokens", "tokens"}:
            if not tokenizer_name:
                # Fall back to words if tokenizer is not specified
                p, gt = _split_continuation_words(original, prompt_words, gt_words)
            else:
                p, gt = _split_continuation_tokens(original, prompt_tokens, gt_tokens, tokenizer_name)
        else:
            p, gt = _split_continuation_words(original, prompt_words, gt_words)

        r["prompt"] = p
        r["gt_suffix"] = gt

        if overwrite_text:
            # Preserve original text for traceability.
            r.setdefault("raw_text", original)
            r["text"] = p


def _pick_first_split(ds_dict: Any) -> Any:
    # datasets.load_dataset may return Dataset or DatasetDict.
    try:
        keys = list(ds_dict.keys())
    except Exception:
        return ds_dict
    if "train" in keys:
        return ds_dict["train"]
    if "validation" in keys:
        return ds_dict["validation"]
    if "test" in keys:
        return ds_dict["test"]
    return ds_dict[keys[0]]


def _coerce_int_label(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (int, float)):
        return int(x)
    s = str(x).strip()
    if s == "":
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def _decop_extract_passage(row: Dict[str, Any]) -> str:
    """Extract the verbatim passage from a DE-COP style MCQ row.

    Expected columns (case-insensitive):
      - Example_A/B/C/D
      - Answer (A/B/C/D)

    Fallback: Example_A -> text/content -> empty.
    """
    # normalize keys for case-insensitive lookup
    lower = {str(k).lower(): k for k in row.keys()}

    def get(k: str) -> Any:
        kk = lower.get(k.lower())
        return row.get(kk) if kk is not None else None

    ans = str(get("answer") or "A").strip().upper()
    letter = ans[0] if ans and ans[0] in "ABCD" else "A"

    # Try the indicated option first
    passage = get(f"example_{letter}")
    if passage is None:
        # Fallback to Example_A (DE-COP often uses A as the verbatim option)
        passage = get("example_a")
    if passage is None:
        passage = get("text") or get("content") or ""

    return str(passage or "").strip()


def _prepare_decop_hf_dataset(cfg: Dict[str, Any], storage_dir: Path) -> None:
    """Prepare DE-COP (BookTection/arXivTection) from HuggingFace into members/nonmembers jsonl."""
    run = cfg.get("run", {}) or {}
    cache_dir = run.get("cache_dir")

    ds_cfg = cfg.get("dataset", {}) or {}
    hf_cfg = ds_cfg.get("hf", {}) or {}
    repo = str(hf_cfg.get("repo") or "").strip()
    if not repo:
        raise ValueError("dataset.hf.repo is required for DE-COP HF datasets")

    split = hf_cfg.get("split")  # optional
    label_is_member = bool(hf_cfg.get("label_is_member", True))
    max_per_class = hf_cfg.get("max_per_class", None)
    seed = int((run.get("seed", 42) or 42))

    # Load from HF
    from datasets import load_dataset  # local import to keep base deps light

    ds_any = load_dataset(repo, cache_dir=cache_dir)
    ds = None
    if split is not None and str(split).strip():
        # split may be "train" etc.
        try:
            ds = ds_any[str(split)]
        except Exception:
            ds = None
    if ds is None:
        ds = _pick_first_split(ds_any)

    members: List[Dict[str, Any]] = []
    nonmembers: List[Dict[str, Any]] = []

    # Determine id field (best-effort)
    for i, row in enumerate(tqdm(ds, desc=f"load {repo}", total=len(ds))):
        # row can be dict-like
        r = dict(row)

        rid = r.get("ID", None)
        if rid is None:
            rid = r.get("id", None)
        if rid is None:
            rid = r.get("_id", None)
        rid = str(rid if rid is not None else f"{i}")

        lab = _coerce_int_label(r.get("Label", r.get("label", None)))
        if lab is None:
            # Some dataset variants may store membership under a different name.
            lab = _coerce_int_label(r.get("member", r.get("is_member", None)))
        if lab is None:
            # If no label exists, we cannot use this row.
            continue

        if not label_is_member:
            lab = 1 - int(lab)

        passage = _decop_extract_passage(r)
        if not passage:
            continue

        # Keep full passage for traceability; downstream pipeline uses r['text'] as the prompt prefix.
        item = {"id": rid, "text": passage, "label": int(lab)}

        # Optional split -> create prompt+gt and overwrite r['text'] to prompt
        split_cfg = ds_cfg.get("split", {}) or {}
        _apply_text_split([item], split_cfg)

        if int(item["label"]) == 1:
            members.append(item)
        else:
            nonmembers.append(item)

    # Optional per-class cap (sampling)
    if max_per_class is not None:
        try:
            cap = int(max_per_class)
        except Exception:
            cap = None
        if cap is not None and cap > 0:
            rnd = random.Random(seed)
            rnd.shuffle(members)
            rnd.shuffle(nonmembers)
            members = members[:cap]
            nonmembers = nonmembers[:cap]

    write_jsonl(storage_dir / "members.jsonl", members)
    write_jsonl(storage_dir / "nonmembers.jsonl", nonmembers)



def _dataset_config_fingerprint(cfg: Dict[str, Any]) -> str:
    """Stable hash of dataset-relevant config to prevent silent cache reuse."""
    ds = cfg.get("dataset", {}) or {}
    payload = {
        "name": ds.get("name"),
        "source": ds.get("source"),
        "storage_dir": str(ds.get("storage_dir")),
        "hf": ds.get("hf", {}) or {},
        "split": ds.get("split", {}) or {},
        # include a small subset of run fields that affect preprocessing
        "seed": (cfg.get("run", {}) or {}).get("seed", None),
    }
    b = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(b).hexdigest()[:16]


def prepare_dataset(cfg: Dict[str, Any], *, force: bool = False) -> None:
    """Prepare members/nonmembers JSONL files.

    IMPORTANT (reproducibility): dataset preprocessing results are cached on disk.
    If the dataset config changes (e.g., max_per_class, split policy), reusing old
    cached files is *silently wrong*. We therefore record a fingerprint and
    automatically rebuild when it changes, or when force=True.

    Output files in dataset.storage_dir:
      - members.jsonl
      - nonmembers.jsonl
      - dataset_meta.json  (fingerprint + minimal config snapshot)
    """
    ds = cfg.get("dataset", {}) or {}
    name = ds.get("name")
    storage_dir = Path(ds.get("storage_dir", "data/datasets/unknown"))
    storage_dir.mkdir(parents=True, exist_ok=True)

    members_path = storage_dir / "members.jsonl"
    nonmembers_path = storage_dir / "nonmembers.jsonl"
    meta_path = storage_dir / "dataset_meta.json"

    fp = _dataset_config_fingerprint(cfg)
    meta_ok = False
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_ok = (meta.get("fingerprint") == fp)
        except Exception:
            meta_ok = False

    if force or (members_path.exists() and nonmembers_path.exists() and not meta_ok):
        # Config changed -> rebuild to avoid silently using stale subsets/splits.
        for p in (members_path, nonmembers_path):
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass

    if members_path.exists() and nonmembers_path.exists() and meta_ok:
        return

    source = ds.get("source", "local_only")
    if source == "local_only":
        raise FileNotFoundError(
            f"dataset.source=local_only but files missing or stale in {storage_dir}. "
            f"Expected {members_path} and {nonmembers_path}."
        )

# --- HuggingFace DE-COP datasets (paper-aligned) ---
    if name in {"decop_hf_booktection", "decop_hf_arxivtection"}:
        if source not in {"hf", "huggingface", "hf_datasets"}:
            # Allow flexible naming but keep intent explicit
            raise ValueError(f"dataset.name={name} expects dataset.source=hf")
        _prepare_decop_hf_dataset(cfg, storage_dir)
        meta_path.write_text(json.dumps({"fingerprint": fp, "dataset": ds}, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    # --- Legacy: arXiv time split from arXiv API ---
    if name != "arxiv_time_split":
        raise NotImplementedError(f"Unknown dataset name: {name}")

    cutoff_dt = datetime.fromisoformat(ds["cutoff_date"])
    api_cfg = ds.get("arxiv_api", {}) or {}
    cats = api_cfg.get("categories", ["cs.LG"])
    fields = api_cfg.get("fields", ["title", "abstract"])
    n_member = int(api_cfg.get("n_member", 50))
    n_nonmember = int(api_cfg.get("n_nonmember", 50))

    # Optional explicit windows (recommended for strict experimental control).
    # If provided, they override the default buffered windows.
    def _parse_opt_date(x):
        if x is None:
            return None
        if isinstance(x, str) and x.strip():
            return datetime.fromisoformat(x.strip())
        return None

    member_start = _parse_opt_date(api_cfg.get("member_start"))
    member_end = _parse_opt_date(api_cfg.get("member_end"))
    nonmember_start = _parse_opt_date(api_cfg.get("nonmember_start"))
    nonmember_end = _parse_opt_date(api_cfg.get("nonmember_end"))

    if member_start is None or member_end is None:
        # Default buffered window before cutoff
        _member_end = cutoff_dt - timedelta(days=60)
        _member_start = _member_end - timedelta(days=365 * 2)
        member_start = member_start or _member_start
        member_end = member_end or _member_end

    if nonmember_start is None or nonmember_end is None:
        # Default buffered window after cutoff
        _nonmember_start = cutoff_dt + timedelta(days=180)
        _nonmember_end = _nonmember_start + timedelta(days=365 * 2)
        nonmember_start = nonmember_start or _nonmember_start
        nonmember_end = nonmember_end or _nonmember_end

    members = fetch_arxiv(
        cats, member_start, member_end, n_member, fields, label=1, id_prefix="m"
    )
    nonmembers = fetch_arxiv(
        cats, nonmember_start, nonmember_end, n_nonmember, fields, label=0, id_prefix="n"
    )

    # Optional: add continuation split fields and overwrite text to prompt (paper-aligned)
    split_cfg = ds.get("split", {}) or {}
    _apply_text_split(members, split_cfg)
    _apply_text_split(nonmembers, split_cfg)

    write_jsonl(members_path, members)
    write_jsonl(nonmembers_path, nonmembers)
    meta_path.write_text(json.dumps({"fingerprint": fp, "dataset": ds}, indent=2, ensure_ascii=False), encoding="utf-8")


def load_dataset(storage_dir: Path) -> Tuple[Path, Path]:
    mp = storage_dir / "members.jsonl"
    np_ = storage_dir / "nonmembers.jsonl"
    if not mp.exists() or not np_.exists():
        raise FileNotFoundError(f"Missing dataset files in {storage_dir}.")
    return mp, np_


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H%M")


def fetch_arxiv(categories: List[str], start_dt: datetime, end_dt: datetime, n: int, fields: List[str], label: int, id_prefix: str):
    query_cats = " OR ".join([f"cat:{c}" for c in categories])
    q = f"({query_cats}) AND submittedDate:[{_fmt(start_dt)} TO {_fmt(end_dt)}]"
    base_url = "https://export.arxiv.org/api/query"

    import xml.etree.ElementTree as ET
    rows = []
    start = 0
    batch = min(max(n * 3, 50), 200)

    while len(rows) < n and start < 5000:
        params = {"search_query": q, "start": str(start), "max_results": str(batch), "sortBy": "submittedDate",
                  "sortOrder": "descending" if label == 0 else "ascending"}
        r = requests.get(base_url, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall("a:entry", ns)
        if not entries:
            break

        for e in entries:
            title = (e.findtext("a:title", default="", namespaces=ns) or "").strip().replace("\n", " ")
            abstract = (e.findtext("a:summary", default="", namespaces=ns) or "").strip().replace("\n", " ")
            published = (e.findtext("a:published", default="", namespaces=ns) or "").strip()
            submitted_date = published[:10] if published else None

            parts = []
            if "title" in fields and title:
                parts.append(title)
            if "abstract" in fields and abstract:
                parts.append(abstract)
            text = "\n\n".join(parts).strip()
            if not text:
                continue

            rows.append({"id": f"{id_prefix}{len(rows)}", "text": text, "submitted_date": submitted_date, "label": label})
            if len(rows) >= n:
                break
        start += batch

    return rows[:n]