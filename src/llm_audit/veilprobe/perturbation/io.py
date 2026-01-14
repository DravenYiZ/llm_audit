from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List
from llm_audit.utils.jsonl import read_jsonl

def load_pairs_as_texts(pairs_original_jsonl: Path) -> List[Dict[str, Any]]:
    rows=[]
    for r in read_jsonl(pairs_original_jsonl):
        rows.append({"id": r["id"], "text": r["text"], "label": r.get("label")})
    return rows
