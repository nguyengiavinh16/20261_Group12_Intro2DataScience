"""Build 60 high-precision direct-extension blind F1 pairs (PAIR_361..PAIR_420) from cached S2 contexts."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

SCRATCH_DIR = Path(r"C:\Users\NCPC\.gemini\antigravity\brain\e83c6605-e478-4ba0-a4f2-378a9e0d178f\scratch")
CACHE_PATH = SCRATCH_DIR / "s2_refs_cache.json"

TIER1_RE = re.compile(
    r"\b(we extend|we build on|building upon|build upon|we adapt|we modify|extension of|extend the|extends the|generalize the|generalizes the|directly build|built upon)\b",
    re.IGNORECASE,
)
TIER2_RE = re.compile(
    r"\b(based on the|we follow|following|inspired by|generalize)\b",
    re.IGNORECASE,
)


def main() -> None:
    rng = random.Random(42)

    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["paper_id", "title", "abstract", "year", "venue"],
    )
    edges_df = pd.read_parquet(
        "data/processed/edges_flow.parquet",
        columns=["src_old", "dst_new"],
    )
    edge_set: Set[Tuple[str, str]] = set(zip(edges_df["src_old"].astype(str), edges_df["dst_new"].astype(str)))

    pid_meta: Dict[str, Dict[str, Any]] = {}
    for row in nodes_df.itertuples(index=False):
        pid_meta[str(row.paper_id)] = {
            "title": str(row.title),
            "abstract": str(row.abstract or ""),
            "year": int(row.year),
            "venue": str(row.venue),
        }

    already_used: Set[Tuple[str, str]] = set()
    for b in range(1, 7):
        with open(SCRATCH_DIR / f"f1_blind_batch_{b}.json", "r", encoding="utf-8") as f:
            for item in json.load(f):
                already_used.add((str(item["src_old"]), str(item["dst_new"])))

    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        cache = json.load(f)

    tier1_cands: List[Dict[str, Any]] = []
    tier2_cands: List[Dict[str, Any]] = []

    for dst_id, refs in cache.items():
        if dst_id not in pid_meta:
            continue
        dm = pid_meta[dst_id]
        for r in refs:
            cp = r.get("citedPaper") or {}
            src_id = cp.get("paperId")
            if not src_id or src_id not in pid_meta:
                continue
            key = (str(src_id), str(dst_id))
            if key not in edge_set or key in already_used:
                continue
            ctxs = [str(c)[:500] for c in (r.get("contexts") or []) if c][:3]
            if not ctxs:
                continue
            sm = pid_meta[src_id]
            intents = [str(x) for x in (r.get("intents") or [])]
            is_inf = bool(r.get("isInfluential"))
            ctx_joined = " ".join(ctxs)

            t1 = bool(TIER1_RE.search(ctx_joined))
            t2 = bool(TIER2_RE.search(ctx_joined)) and ("methodology" in intents)
            if not (t1 or t2):
                continue

            rec = {
                "src_old": str(src_id),
                "dst_new": str(dst_id),
                "src_title": sm["title"],
                "src_year": sm["year"],
                "src_venue": sm["venue"],
                "src_abstract": sm["abstract"][:650],
                "dst_title": dm["title"],
                "dst_year": dm["year"],
                "dst_venue": dm["venue"],
                "dst_abstract": dm["abstract"][:650],
                "s2_contexts": ctxs,
                "s2_intents": intents,
                "s2_is_influential": is_inf,
                "_score": (4 if t1 else 0) + (2 if "methodology" in intents else 0) + (1 if is_inf else 0) + len(ctxs),
            }
            if t1:
                tier1_cands.append(rec)
            else:
                tier2_cands.append(rec)

    tier1_cands.sort(key=lambda x: (-x["_score"], x["dst_new"], x["src_old"]))
    tier2_cands.sort(key=lambda x: (-x["_score"], x["dst_new"], x["src_old"]))

    selected: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    dst_counts: Dict[str, int] = defaultdict(int)

    for pool in (tier1_cands, tier2_cands, tier1_cands + tier2_cands):
        max_d = 5 if pool is not (tier1_cands + tier2_cands) else 10
        for rec in pool:
            if len(selected) >= 60:
                break
            key = (rec["src_old"], rec["dst_new"])
            if key in seen_pairs or dst_counts[rec["dst_new"]] >= max_d:
                continue
            seen_pairs.add(key)
            dst_counts[rec["dst_new"]] += 1
            selected.append(rec)

    assert len(selected) == 60, f"Expected 60, got {len(selected)}"
    rng.shuffle(selected)

    blind_records: List[Dict[str, Any]] = []
    for idx, rec in enumerate(selected, 361):
        blind_records.append(
            {
                "pair_id": f"PAIR_{idx:03d}",
                "src_old": rec["src_old"],
                "dst_new": rec["dst_new"],
                "src_title": rec["src_title"],
                "src_year": rec["src_year"],
                "src_venue": rec["src_venue"],
                "src_abstract": rec["src_abstract"],
                "dst_title": rec["dst_title"],
                "dst_year": rec["dst_year"],
                "dst_venue": rec["dst_venue"],
                "dst_abstract": rec["dst_abstract"],
                "s2_contexts": rec["s2_contexts"],
                "s2_intents": rec["s2_intents"],
                "s2_is_influential": rec["s2_is_influential"],
            }
        )

    bpath = SCRATCH_DIR / "f1_blind_batch_7.json"
    with open(bpath, "w", encoding="utf-8") as f:
        json.dump(blind_records, f, indent=2, ensure_ascii=False)
    print(f"Tier1={len(tier1_cands)}, Tier2={len(tier2_cands)} -> Wrote {len(blind_records)} pairs to {bpath}")


if __name__ == "__main__":
    main()
