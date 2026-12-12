"""Sample stratified candidate edges for F1 Gold Audit and fetch Semantic Scholar full-text contexts (strictly blind)."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
import requests

SCRATCH_DIR = Path(r"C:\Users\NCPC\.gemini\antigravity\brain\e83c6605-e478-4ba0-a4f2-378a9e0d178f\scratch")
CACHE_PATH = SCRATCH_DIR / "s2_refs_cache.json"


def load_cache() -> Dict[str, Any]:
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: Dict[str, Any]) -> None:
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def fetch_s2_refs_batch(paper_ids: List[str], cache: Dict[str, Any]) -> bool:
    """Try S2 batch endpoint once; return True if batch succeeded."""
    missing = [pid for pid in paper_ids if pid not in cache]
    if not missing:
        return True
    try:
        r = requests.post(
            "https://api.semanticscholar.org/graph/v1/paper/batch",
            params={"fields": "paperId,references.citedPaper.paperId,references.isInfluential,references.intents,references.contexts"},
            json={"ids": missing[:25]},
            timeout=25,
        )
        if r.status_code == 200:
            data = r.json()
            for pid, obj in zip(missing[:25], data):
                if isinstance(obj, dict):
                    cache[pid] = obj.get("references") or []
            save_cache(cache)
            return True
    except Exception:
        pass
    return False


def fetch_s2_refs_single(dst_id: str, cache: Dict[str, Any]) -> List[Dict[str, Any]]:
    if dst_id in cache:
        return cache[dst_id]
    url = f"https://api.semanticscholar.org/graph/v1/paper/{dst_id}/references"
    params = {"fields": "citedPaper.paperId,isInfluential,intents,contexts", "limit": 1000}
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code == 200:
                refs = r.json().get("data") or []
                cache[dst_id] = refs
                return refs
            if r.status_code == 404:
                cache[dst_id] = []
                return []
            if r.status_code == 429:
                wait_s = min(15.0, 2.0 * (1.6 ** attempt))
                time.sleep(wait_s)
                continue
        except Exception:
            time.sleep(2.0)
    return []


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["node_idx", "paper_id", "title", "abstract", "year", "venue", "has_abstract", "has_refs"],
    )
    f1_edge_df = pd.read_parquet(
        "data/processed/f1_edge_oof.parquet",
        columns=["src_idx", "dst_idx", "src_old", "dst_new", "E1_cosine", "w_salience_oof"],
    )

    node_meta: Dict[int, Dict[str, Any]] = {}
    for row in nodes_df.itertuples(index=False):
        node_meta[int(row.node_idx)] = {
            "paper_id": str(row.paper_id),
            "title": str(row.title),
            "abstract": str(row.abstract or ""),
            "year": int(row.year),
            "venue": str(row.venue),
            "has_abstract": bool(row.has_abstract),
            "has_refs": bool(row.has_refs),
        }

    # Quantile bins on w_salience_oof solely for stratified sampling diversity (never exported!)
    q33 = float(f1_edge_df["w_salience_oof"].quantile(0.33))
    q67 = float(f1_edge_df["w_salience_oof"].quantile(0.67))

    # Build candidate pool per dst_new so each S2 API call yields multiple stratified edges
    src_has_abs = nodes_df.set_index("node_idx")["has_abstract"].to_dict()
    src_has_refs = nodes_df.set_index("node_idx")["has_refs"].to_dict()
    dst_has_abs = src_has_abs
    dst_year = nodes_df.set_index("node_idx")["year"].to_dict()
    dst_venue = nodes_df.set_index("node_idx")["venue"].to_dict()

    # Sample ~150k edges slice deterministically first to keep grouping super fast
    sub = f1_edge_df.sample(n=min(250000, len(f1_edge_df)), random_state=42).copy()
    sub["complete"] = (
        sub["src_idx"].map(src_has_abs).astype(bool)
        & sub["dst_idx"].map(dst_has_abs).astype(bool)
        & sub["src_idx"].map(src_has_refs).astype(bool)
    )
    sub["stratum"] = 1
    sub.loc[sub["w_salience_oof"] <= q33, "stratum"] = 0
    sub.loc[sub["w_salience_oof"] >= q67, "stratum"] = 2
    sub["dst_year"] = sub["dst_idx"].map(dst_year)
    sub["dst_venue"] = sub["dst_idx"].map(dst_venue)

    # Pick citing papers dst_new that have >= 4 edges spanning >= 2 strata, balanced across venues and eras
    by_dst: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in sub.itertuples(index=False):
        by_dst[str(row.dst_new)].append(
            {
                "src_idx": int(row.src_idx),
                "dst_idx": int(row.dst_idx),
                "src_old": str(row.src_old),
                "dst_new": str(row.dst_new),
                "complete": bool(row.complete),
                "stratum": int(row.stratum),
                "dst_year": int(row.dst_year),
                "dst_venue": str(row.dst_venue),
            }
        )

    good_dsts = []
    for dst_id, elist in by_dst.items():
        strata = {e["stratum"] for e in elist}
        if len(elist) >= 5 and len(strata) >= 2:
            good_dsts.append((dst_id, elist))
    rng.shuffle(good_dsts)

    # Select ~80 diverse citing papers (~450-480 edges) covering all 8 venues and <=2021 / >=2022
    selected_dsts: List[Tuple[str, List[Dict[str, Any]]]] = []
    bucket_counts: Dict[Tuple[str, bool], int] = defaultdict(int)
    for dst_id, elist in good_dsts:
        yr = elist[0]["dst_year"]
        vn = elist[0]["dst_venue"]
        era = yr <= 2021
        if bucket_counts[(vn, era)] < 6:
            selected_dsts.append((dst_id, elist[:8]))
            bucket_counts[(vn, era)] += 1
        if len(selected_dsts) >= 80:
            break
    if len(selected_dsts) < 80:
        seen_d = {d for d, _ in selected_dsts}
        for dst_id, elist in good_dsts:
            if dst_id not in seen_d:
                selected_dsts.append((dst_id, elist[:8]))
                seen_d.add(dst_id)
            if len(selected_dsts) >= 80:
                break

    print(f"Selected {len(selected_dsts)} citing papers for S2 context lookup")

    cache = load_cache()
    dst_ids_all = [d for d, _ in selected_dsts]
    for idx, dst_id in enumerate(dst_ids_all):
        if dst_id not in cache:
            fetch_s2_refs_single(dst_id, cache)
            if (idx + 1) % 5 == 0:
                save_cache(cache)
                print(f"  Fetched {idx + 1}/{len(dst_ids_all)} citing papers...", flush=True)
            time.sleep(1.6)
    save_cache(cache)

    # Match candidate edges with S2 full-text citation records
    enriched: List[Dict[str, Any]] = []
    for dst_id, elist in selected_dsts:
        refs = cache.get(dst_id, [])
        ref_map: Dict[str, Dict[str, Any]] = {}
        for r in refs:
            cp = r.get("citedPaper") or {}
            cid = cp.get("paperId")
            if cid:
                ref_map[str(cid)] = {
                    "contexts": [str(c)[:500] for c in (r.get("contexts") or []) if c][:3],
                    "intents": [str(x) for x in (r.get("intents") or [])],
                    "is_influential": bool(r.get("isInfluential")),
                }
        for e in elist:
            s2_rec = ref_map.get(e["src_old"])
            if not s2_rec or not s2_rec["contexts"]:
                continue
            sm = node_meta[e["src_idx"]]
            dm = node_meta[e["dst_idx"]]
            enriched.append(
                {
                    "src_old": e["src_old"],
                    "dst_new": e["dst_new"],
                    "complete": e["complete"],
                    "stratum": e["stratum"],
                    "src_title": sm["title"],
                    "src_year": sm["year"],
                    "src_venue": sm["venue"],
                    "src_abstract": sm["abstract"][:650],
                    "dst_title": dm["title"],
                    "dst_year": dm["year"],
                    "dst_venue": dm["venue"],
                    "dst_abstract": dm["abstract"][:650],
                    "s2_contexts": s2_rec["contexts"],
                    "s2_intents": s2_rec["intents"],
                    "s2_is_influential": s2_rec["is_influential"],
                }
            )

    print(f"Enriched edges with real S2 full-text contexts: {len(enriched)}")

    # Balance up to 240 edges across strata (0, 1, 2) and completeness (~70/30)
    by_stratum = {0: [], 1: [], 2: []}
    for rec in enriched:
        by_stratum[rec["stratum"]].append(rec)
    for k in by_stratum:
        # Prefer mix of complete and incomplete
        comp = [r for r in by_stratum[k] if r["complete"]]
        incomp = [r for r in by_stratum[k] if not r["complete"]]
        rng.shuffle(comp)
        rng.shuffle(incomp)
        by_stratum[k] = comp[:60] + incomp[:30] + comp[60:] + incomp[30:]

    final_pool: List[Dict[str, Any]] = []
    for s in (0, 1, 2):
        final_pool.extend(by_stratum[s][:80])
    # Fill up to 240 if any stratum had < 80
    seen_pairs = {(r["src_old"], r["dst_new"]) for r in final_pool}
    for rec in enriched:
        if len(final_pool) >= 240:
            break
        key = (rec["src_old"], rec["dst_new"])
        if key not in seen_pairs:
            final_pool.append(rec)
            seen_pairs.add(key)

    final_pool = final_pool[:240]
    rng.shuffle(final_pool)

    # Strip stratum/complete metadata so annotation batches are 100% blind to F1
    blind_records: List[Dict[str, Any]] = []
    for idx, rec in enumerate(final_pool, 1):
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

    n_batches = 4
    batch_size = (len(blind_records) + n_batches - 1) // n_batches
    for b in range(n_batches):
        chunk = blind_records[b * batch_size : (b + 1) * batch_size]
        bpath = SCRATCH_DIR / f"f1_blind_batch_{b+1}.json"
        with open(bpath, "w", encoding="utf-8") as f:
            json.dump(chunk, f, indent=2, ensure_ascii=False)
        print(f"Wrote {len(chunk)} blind pairs to {bpath}")

    print(
        f"Summary: total={len(blind_records)} | complete_ratio={sum(r['complete'] for r in final_pool)/max(1,len(final_pool)):.1%}"
    )


if __name__ == "__main__":
    main()
