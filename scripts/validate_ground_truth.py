"""End-to-end validation of all 5 Ground Truth files against existing src/ evaluators and corpus parquets."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from src.f3_foundational import (
    evaluate_tier1_tot,
    evaluate_tier2_best_papers,
    evaluate_tier3_oral_vs_poster,
)
from src.utils.eval_utils import cohens_kappa_score, verify_alce_citations
from src.utils.text_utils import infer_domain_tags


def main() -> None:
    print("=== 1. F3 GROUND TRUTH EVALUATION (against f3_scores_2026.parquet) ===")
    f3_2026 = pd.read_parquet("data/processed/f3_scores_2026.parquet")

    tot_df = pd.read_csv("data/ground_truth/f3_tot_awards.csv")
    t1 = evaluate_tier1_tot(f3_2026, tot_df)
    print(f"Tier 1 (ToT Awards, rows={len(tot_df)}):", json.dumps(t1, indent=2))
    assert t1["status"] == "evaluated", f"Tier 1 failed: {t1}"

    best_df = pd.read_csv("data/ground_truth/f3_best_papers.csv")
    t2 = evaluate_tier2_best_papers(f3_2026, best_df)
    print(f"Tier 2 (Best Papers, rows={len(best_df)}):", json.dumps(t2, indent=2))
    assert t2["status"] == "evaluated", f"Tier 2 failed: {t2}"

    oral_df = pd.read_csv("data/ground_truth/f3_oral_vs_poster.csv")
    t3 = evaluate_tier3_oral_vs_poster(f3_2026, oral_df)
    print(f"Tier 3 (Oral vs Poster, rows={len(oral_df)}): status={t3['status']}, groups={len(t3.get('groups', []))}")
    for g in t3.get("groups", []):
        print(" ", g)
    assert t3["status"] == "evaluated", f"Tier 3 failed: {t3}"

    print("\n=== 2. F1 EDGE AUDIT GOLD EVALUATION ===")
    gold_df = pd.read_csv("data/ground_truth/f1_edge_audit_gold.csv")
    f1_edge_df = pd.read_parquet(
        "data/processed/f1_edge_oof.parquet",
        columns=["src_old", "dst_new", "prob_bg", "prob_comp", "prob_core"],
    )
    merged = f1_edge_df.merge(gold_df, on=["src_old", "dst_new"], how="inner")
    assert len(merged) == len(gold_df), f"Unmatched gold edges: {len(gold_df) - len(merged)}"
    kappa = cohens_kappa_score(
        gold_df["annotator_1"].astype(int).tolist(),
        gold_df["annotator_2"].astype(int).tolist(),
    )
    y_gold = merged["gold_label"].to_numpy(dtype=int)
    y_pred = merged[["prob_bg", "prob_comp", "prob_core"]].to_numpy().argmax(axis=1)
    macro_f1 = float(f1_score(y_gold, y_pred, average="macro"))
    dist = dict(gold_df["gold_label"].value_counts().sort_index())
    print(f"F1 Gold edges: {len(gold_df)} | Matched in f1_edge_oof: {len(merged)}")
    print(f"Gold class distribution (0/1/2): {dist}")
    print(f"Inter-annotator Cohen's Kappa: {kappa:.4f}")
    print(f"True Full Macro-F1 on merged gold edges: {macro_f1:.4f}")

    print("\n=== 3. F5 MULTI-HOP QA 150 VALIDATION ===")
    with open("data/ground_truth/f5_multihop_qa_150.json", "r", encoding="utf-8") as f:
        qa_items = json.load(f)
    nodes_df = pd.read_parquet("data/processed/nodes.parquet", columns=["paper_id", "title", "has_abstract"])
    edges_df = pd.read_parquet("data/processed/edges_flow.parquet", columns=["src_old", "dst_new"])
    pid_abs = dict(zip(nodes_df["paper_id"].astype(str), nodes_df["has_abstract"].astype(bool)))
    pid_title = dict(zip(nodes_df["paper_id"].astype(str), nodes_df["title"].astype(str)))
    edge_set = set(zip(edges_df["src_old"].astype(str), edges_df["dst_new"].astype(str)))

    assert len(qa_items) == 150, f"Expected 150, got {len(qa_items)}"
    train_pids, test_pids = set(), set()
    qtypes = Counter()
    splits = Counter()
    hall_total = 0
    rec_total = 0
    title_leaks = 0
    for q in qa_items:
        splits[q["split"]] += 1
        qtypes[q["q_type"]] += 1
        gpids = [str(p) for p in q["gold_paper_ids"]]
        for p in gpids:
            assert pid_abs.get(p, False) is True
            if len(pid_title[p]) >= 25 and pid_title[p].lower() in q["question"].lower():
                title_leaks += 1
        for u, v in q["gold_edges"]:
            assert (str(u), str(v)) in edge_set
        if q["split"] == "test":
            test_pids.update(gpids)
        else:
            train_pids.update(gpids)
        alce = verify_alce_citations(q["reference_answer"], gpids, gpids)
        if alce["hallucination_rate"] > 0:
            hall_total += 1
        if alce["citation_recall"] == 1.0:
            rec_total += 1

    assert not (train_pids & test_pids), "Train/test node overlap!"
    assert hall_total == 0, f"Hallucinated citations in {hall_total} answers!"
    assert title_leaks == 0, f"Title leaks in {title_leaks} questions!"
    print(f"F5 items: {len(qa_items)} | splits: {dict(splits)} | q_types: {dict(qtypes)}")
    print(f"Train/Val unique nodes: {len(train_pids)} | Test unique nodes: {len(test_pids)} | Overlap: 0")
    print(f"ALCE full recall: {rec_total}/150 | Hallucinations: {hall_total}/150 | Verbatim title leaks: {title_leaks}/150")
    print("\nALL 5 GROUND TRUTH FILES PASSED VALIDATION!")


if __name__ == "__main__":
    main()
