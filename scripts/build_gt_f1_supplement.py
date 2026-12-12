"""Build 120 supplemental blind F1 pairs (PAIR_241..PAIR_360) from cached S2 contexts to balance Core_Extends and incomplete-metadata strata."""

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

EXTEND_RE = re.compile(
    r"\b(extend|extends|extending|build on|building on|builds on|based on|follow|following|adopt|adapt|modify|modified|generalize|generalizes|inspired by|framework|formulation|we propose|our method|architecture)\b",
    re.IGNORECASE,
)


def main() -> None:
    rng = random.Random(42)

    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["node_idx", "paper_id", "title", "abstract", "year", "venue", "has_abstract", "has_refs"],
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
            "has_abstract": bool(row.has_abstract),
            "has_refs": bool(row.has_refs),
        }

    already_used: Set[Tuple[str, str]] = set()
    for b in range(1, 5):
        with open(SCRATCH_DIR / f"f1_blind_batch_{b}.json", "r", encoding="utf-8") as f:
            for item in json.load(f):
                already_used.add((str(item["src_old"]), str(item["dst_new"])))

    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        cache = json.load(f)

    high_inf_cands: List[Dict[str, Any]] = []
    incomplete_cands: List[Dict[str, Any]] = []
    fallback_meth_cands: List[Dict[str, Any]] = []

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
            has_ext_cue = bool(EXTEND_RE.search(ctx_joined))
            is_incomplete = (not sm["has_abstract"]) or (not dm["has_abstract"]) or (not sm["has_refs"])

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
                "_score": (3 if is_inf else 0) + (2 if "methodology" in intents else 0) + (2 if has_ext_cue else 0) + len(ctxs),
                "_incomplete": is_incomplete,
            }
            if is_incomplete:
                incomplete_cands.append(rec)
            if is_inf and ("methodology" in intents or has_ext_cue):
                high_inf_cands.append(rec)
            elif is_inf or ("methodology" in intents and has_ext_cue):
                fallback_meth_cands.append(rec)

    high_inf_cands.sort(key=lambda x: (-x["_score"], x["dst_new"], x["src_old"]))
    incomplete_cands.sort(key=lambda x: (-x["_score"], x["dst_new"], x["src_old"]))
    fallback_meth_cands.sort(key=lambda x: (-x["_score"], x["dst_new"], x["src_old"]))

    selected: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    dst_counts: Dict[str, int] = defaultdict(int)

    def try_add(pool: List[Dict[str, Any]], target_total: int, max_per_dst: int = 4) -> None:
        for rec in pool:
            if len(selected) >= target_total:
                break
            key = (rec["src_old"], rec["dst_new"])
            if key in seen_pairs:
                continue
            if dst_counts[rec["dst_new"]] >= max_per_dst:
                continue
            seen_pairs.add(key)
            dst_counts[rec["dst_new"]] += 1
            selected.append(rec)

    try_add(high_inf_cands, 90, max_per_dst=4)
    try_add(incomplete_cands, 120, max_per_dst=4)
    try_add(fallback_meth_cands, 120, max_per_dst=4)
    try_add(high_inf_cands + incomplete_cands + fallback_meth_cands, 120, max_per_dst=8)

    assert len(selected) == 120, f"Only found {len(selected)} supplemental pairs"
    rng.shuffle(selected)

    blind_records: List[Dict[str, Any]] = []
    for idx, rec in enumerate(selected, 241):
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

    for b, chunk in [(5, blind_records[:60]), (6, blind_records[60:120])]:
        bpath = SCRATCH_DIR / f"f1_blind_batch_{b}.json"
        with open(bpath, "w", encoding="utf-8") as f:
            json.dump(chunk, f, indent=2, ensure_ascii=False)
        print(f"Wrote {len(chunk)} supplemental blind pairs to {bpath}")

    n_inc = sum(1 for r in selected if r["_incomplete"])
    n_inf = sum(1 for r in selected if r["s2_is_influential"])
    print(f"Summary: total={len(selected)} | isInfluential={n_inf} | incomplete={n_inc}")


if __name__ == "__main__":
    main()
