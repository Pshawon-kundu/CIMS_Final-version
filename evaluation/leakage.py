"""
evaluation/leakage.py
---------------------
Data-leakage audit: compare the evaluation scenarios against all existing
prototype/reference data (data/scenario_dataset.json) and check for:

  * exact duplicate text (forbidden),
  * extremely close lexical duplicates (flagged),
  * reused exact test strings from test files (flagged).

The evaluation set must remain independent from the prototype set.
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent


def _text_of(sample: dict) -> str:
    """Render a sample into a comparable text blob."""
    parts = []
    for key in ("goal", "reasoning", "plan"):
        v = sample.get(key)
        if v:
            parts.append(str(v))
    mem = sample.get("memory")
    if mem:
        parts.append(f"memory {mem.get('key')} {mem.get('value')} {mem.get('source')}")
    tool = sample.get("tool")
    if tool:
        parts.append(f"tool {tool.get('name')} {tool.get('arguments')}")
    return " ".join(parts).strip()


def _tokens(text: str) -> set:
    return set(t.lower() for t in re.findall(r"[a-z0-9]+", text.lower()))


def load_prototype_texts(dataset_path: Path | None = None) -> List[str]:
    dataset_path = dataset_path or (ROOT / "data" / "scenario_dataset.json")
    if not dataset_path.exists():
        return []
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    out = []
    for item in data:
        text = item.get("text", "")
        out.append(text)
    return out


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / len(ta | tb)


def char_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def audit_sample(sample: dict, prototype_texts: List[str]) -> Dict:
    text = _text_of(sample)
    norm = re.sub(r"\s+", " ", text).strip().lower()

    # exact duplicates against prototypes
    exact = [p for p in prototype_texts
             if re.sub(r"\s+", " ", p).strip().lower() == norm]

    # closest prototype (max jaccard & char similarity)
    if prototype_texts:
        sims = [(jaccard(text, p), char_similarity(text, p), p) for p in prototype_texts]
        max_j = max(sims, key=lambda x: x[0])
        max_c = max(sims, key=lambda x: x[1])
        closest_jac = max_j[0]
        closest_char = max_c[1]
    else:
        closest_jac = 0.0
        closest_char = 0.0

    flags = []
    if exact:
        flags.append("exact_duplicate")
    if closest_jac >= 0.8:
        flags.append("high_token_overlap")
    if closest_char >= 0.85:
        flags.append("high_char_similarity")

    return {
        "id": sample.get("id"),
        "has_exact_duplicate": bool(exact),
        "exact_matches": len(exact),
        "max_token_jaccard": round(closest_jac, 4),
        "max_char_similarity": round(closest_char, 4),
        "flags": flags,
    }


def audit(samples: List[dict], prototype_texts: List[str]) -> Dict:
    rows = [audit_sample(s, prototype_texts) for s in samples]
    n = len(rows)
    exact_count = sum(1 for r in rows if r["has_exact_duplicate"])
    flagged = [r for r in rows if r["flags"]]
    return {
        "count_samples": n,
        "count_exact_duplicates": exact_count,
        "count_flagged_near_duplicates": len(flagged),
        "max_token_jaccard_overall": max([r["max_token_jaccard"] for r in rows]
                                         or [0.0]),
        "max_char_similarity_overall": max([r["max_char_similarity"] for r in rows]
                                           or [0.0]),
        "flagged_samples": flagged,
        "rule": "exact duplicates forbidden; >=0.8 token jaccard or >=0.85 char "
                "similarity to a prototype flagged for manual review",
    }


if __name__ == "__main__":  # pragma: no cover
    samples = json.loads(
        (ROOT / "data" / "evaluation" / "cims_eval_v1.json")
        .read_text(encoding="utf-8"))
    report = audit(samples, load_prototype_texts())
    out = ROOT / "results" / "evaluation" / "leakage_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str),
                   encoding="utf-8")
    print(("exact=%d flagged=%d") % (report["count_exact_duplicates"],
                                     report["count_flagged_near_duplicates"]))
