"""Build data/ground_truth/f3_oral_vs_poster.csv automatically from papercopilot/paperlists."""

from __future__ import annotations

import difflib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests

sys.path.insert(0, ".")
from src.utils.text_utils import normalize_title

COHORTS: List[Tuple[str, int, str]] = [
    ("iclr", 2018, "ICLR"),
    ("iclr", 2019, "ICLR"),
    ("iclr", 2020, "ICLR"),
    ("iclr", 2021, "ICLR"),
    ("nips", 2018, "NeurIPS"),
    ("nips", 2019, "NeurIPS"),
    ("nips", 2020, "NeurIPS"),
    ("nips", 2021, "NeurIPS"),
    ("cvpr", 2019, "CVPR"),
    ("cvpr", 2020, "CVPR"),
    ("iccv", 2019, "ICCV"),
]

VALID_TIERS = {"Oral", "Spotlight", "Highlight", "Poster"}


def map_status_to_tier(raw_status: object, src_venue: str, year: int) -> str | None:
    if not isinstance(raw_status, str):
        return None
    s = raw_status.strip()
    if src_venue == "iclr" and year == 2020 and s == "Talk":
        return "Oral"
    if s in VALID_TIERS:
        return s
    return None


def main() -> None:
    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["paper_id", "title", "norm_title", "venue", "year"],
    )
    nodes_sub = nodes_df[nodes_df["year"].between(2018, 2021)].copy()

    exact_lookup: Dict[Tuple[str, int], Tuple[str, str]] = {}
    vy_candidates: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
    for row in nodes_sub.itertuples(index=False):
        nt = str(row.norm_title)
        yr = int(row.year)
        vn = str(row.venue)
        exact_lookup.setdefault((nt, yr), (nt, str(row.title)))
        vy_candidates.setdefault((vn, yr), []).append((nt, str(row.title)))

    records: List[Dict[str, object]] = []
    seen_keys = set()

    for src_v, yr, corpus_v in COHORTS:
        url = f"https://raw.githubusercontent.com/papercopilot/paperlists/main/{src_v}/{src_v}{yr}.json"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        items = resp.json()

        cands = vy_candidates.get((corpus_v, yr), [])
        # Group candidates by first token or length to keep fuzzy match fast
        cands_by_len: Dict[int, List[Tuple[str, str]]] = {}
        for c_nt, c_title in cands:
            cands_by_len.setdefault(len(c_nt) // 10, []).append((c_nt, c_title))

        n_valid = 0
        n_exact = 0
        n_fuzzy = 0
        for item in items:
            tier = map_status_to_tier(item.get("status"), src_v, yr)
            if tier is None:
                continue
            raw_title = str(item.get("title") or "").strip()
            if not raw_title:
                continue
            n_valid += 1
            nt = normalize_title(raw_title)
            if not nt:
                continue

            matched_nt = None
            if (nt, yr) in exact_lookup:
                matched_nt = exact_lookup[(nt, yr)][0]
                n_exact += 1
            else:
                b_idx = len(nt) // 10
                pool = []
                for bi in (b_idx - 1, b_idx, b_idx + 1):
                    pool.extend(cands_by_len.get(bi, []))
                best_ratio = 0.0
                best_nt = None
                for c_nt, _ in pool:
                    r = difflib.SequenceMatcher(None, nt, c_nt).ratio()
                    if r > best_ratio:
                        best_ratio = r
                        best_nt = c_nt
                if best_ratio >= 0.90 and best_nt is not None:
                    matched_nt = best_nt
                    n_fuzzy += 1

            if matched_nt is None:
                continue
            key = (matched_nt, yr)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            records.append(
                {
                    "title": raw_title,
                    "norm_title": matched_nt,
                    "venue": corpus_v,
                    "year": yr,
                    "tier": tier,
                }
            )

        print(
            f"[{corpus_v} {yr}] valid_source={n_valid} | exact={n_exact} | fuzzy={n_fuzzy} | matched_rate={(n_exact+n_fuzzy)/max(1,n_valid):.1%}"
        )

    out_df = pd.DataFrame(records, columns=["title", "norm_title", "venue", "year", "tier"])
    out_path = Path("data/ground_truth/f3_oral_vs_poster.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} rows to {out_path}")
    print(out_df.groupby(["venue", "year", "tier"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
