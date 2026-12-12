"""Merge and strictly validate the 5 synthesized F5 Multi-Hop QA batches into data/ground_truth/f5_multihop_qa_150.json."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd

sys.path.insert(0, ".")
from src.utils.eval_utils import verify_alce_citations
from src.utils.text_utils import infer_domain_tags

SCRATCH_DIR = Path(r"C:\Users\NCPC\.gemini\antigravity\brain\e83c6605-e478-4ba0-a4f2-378a9e0d178f\scratch")
OUT_PATH = Path("data/ground_truth/f5_multihop_qa_150.json")


def main() -> None:
    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["paper_id", "title", "has_abstract", "year"],
    )
    edges_df = pd.read_parquet(
        "data/processed/edges_flow.parquet",
        columns=["src_old", "dst_new"],
    )

    pid_title = dict(zip(nodes_df["paper_id"].astype(str), nodes_df["title"].astype(str)))
    pid_has_abs = dict(zip(nodes_df["paper_id"].astype(str), nodes_df["has_abstract"].astype(bool)))
    valid_edges: Set[tuple[str, str]] = set(zip(edges_df["src_old"].astype(str), edges_df["dst_new"].astype(str)))

    all_items: List[Dict[str, Any]] = []
    for b in range(1, 6):
        bpath = SCRATCH_DIR / f"f5_qa_batch_{b}.json"
        if not bpath.exists():
            raise FileNotFoundError(f"Missing batch file: {bpath}")
        with open(bpath, "r", encoding="utf-8") as f:
            batch = json.load(f)
        if not isinstance(batch, list) or len(batch) != 30:
            raise ValueError(f"{bpath} expected 30 items, got {len(batch) if isinstance(batch, list) else type(batch)}")
        all_items.extend(batch)

    assert len(all_items) == 150, f"Expected 150 items, got {len(all_items)}"

    required_keys = {"qa_id", "split", "q_type", "question", "filters", "gold_paper_ids", "gold_edges", "reference_answer"}
    train_val_pids: Set[str] = set()
    test_pids: Set[str] = set()
    split_counts = Counter()
    qtype_counts = Counter()

    title_leaks = []
    alce_failures = []
    filter_warnings = []

    for item in all_items:
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(f"{item.get('qa_id')} missing keys: {missing}")

        qa_id = str(item["qa_id"])
        split = str(item["split"])
        q_type = str(item["q_type"])
        q_txt = str(item["question"])
        ref_ans = str(item["reference_answer"])
        gpids = [str(p) for p in item["gold_paper_ids"]]
        gedges = item["gold_edges"]

        split_counts[split] += 1
        qtype_counts[q_type] += 1

        if not (3 <= len(gpids) <= 5):
            raise ValueError(f"{qa_id}: expected 3-5 gold_paper_ids, got {len(gpids)}")

        for pid in gpids:
            if pid not in pid_has_abs or not pid_has_abs[pid]:
                raise ValueError(f"{qa_id}: paper {pid} missing or has_abstract == False")
            t_low = pid_title[pid].strip().lower()
            if len(t_low) >= 25 and t_low in q_txt.lower():
                title_leaks.append((qa_id, pid_title[pid]))

        for edge in gedges:
            if len(edge) != 2 or (str(edge[0]), str(edge[1])) not in valid_edges:
                raise ValueError(f"{qa_id}: invalid gold_edge {edge}")

        if split == "test":
            test_pids.update(gpids)
        else:
            train_val_pids.update(gpids)

        alce = verify_alce_citations(ref_ans, gpids, gpids)
        if alce["hallucination_rate"] > 0.0 or alce["citation_recall"] < 1.0:
            alce_failures.append((qa_id, alce))

        if q_type == "filtered_synthesis":
            yrs = re.findall(r"\b(20[12]\d)\b", q_txt)
            dom = str((item.get("filters") or {}).get("domain", ""))
            dom_hits = infer_domain_tags(q_txt)
            if len(yrs) < 2 or (dom in dom_hits and dom_hits[dom] != 1):
                filter_warnings.append((qa_id, dom, yrs, dom_hits))

    overlap = train_val_pids & test_pids
    if overlap:
        raise ValueError(f"Train/Test paper overlap detected: {len(overlap)} papers")
    if title_leaks:
        raise ValueError(f"Verbatim full-title leaks in questions: {title_leaks[:5]}")
    if alce_failures:
        raise ValueError(f"ALCE citation failures in reference_answer: {alce_failures[:5]}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_items, f, indent=2, ensure_ascii=False)

    print(f"Saved 150 validated QA items to {OUT_PATH}")
    print("Splits:", dict(split_counts))
    print("Q-types:", dict(qtype_counts))
    print("Train/Val unique papers:", len(train_val_pids), "| Test unique papers:", len(test_pids), "| Overlap:", len(overlap))
    print("Filter warnings (if any):", len(filter_warnings), filter_warnings[:5])


if __name__ == "__main__":
    main()
