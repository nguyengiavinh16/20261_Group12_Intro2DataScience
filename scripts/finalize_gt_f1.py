"""Merge blind annotator_1 & annotator_2 outputs, compute Cohen's Kappa, apply adjudication, and write f1_edge_audit_gold.csv."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, ".")
from src.utils.eval_utils import cohens_kappa_score

SCRATCH_DIR = Path(r"C:\Users\NCPC\.gemini\antigravity\brain\e83c6605-e478-4ba0-a4f2-378a9e0d178f\scratch")
OUT_CSV = Path("data/ground_truth/f1_edge_audit_gold.csv")


def load_ann(prefix: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for b in range(1, 8):
        p = SCRATCH_DIR / f"{prefix}_batch_{b}.json"
        with open(p, "r", encoding="utf-8") as f:
            arr = json.load(f)
        for item in arr:
            out[str(item["pair_id"])] = item
    return out


def main() -> None:
    blind_items: List[Dict[str, Any]] = []
    for b in range(1, 8):
        with open(SCRATCH_DIR / f"f1_blind_batch_{b}.json", "r", encoding="utf-8") as f:
            blind_items.extend(json.load(f))

    ann1 = load_ann("f1_ann1")
    ann2 = load_ann("f1_ann2")

    adj_path = SCRATCH_DIR / "f1_adjudicated.json"
    adj_map: Dict[str, Dict[str, Any]] = {}
    if adj_path.exists():
        with open(adj_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                adj_map[str(item["pair_id"])] = item

    y1_all, y2_all = [], []
    disagreements = []
    rows = []

    for item in blind_items:
        pid = str(item["pair_id"])
        a1 = int(ann1[pid]["label"])
        a2 = int(ann2[pid]["label"])
        y1_all.append(a1)
        y2_all.append(a2)

        if a1 == a2:
            gold = a1
            note = f"[auto_s2_dual_audit] agreed ({ann1[pid].get('reason', '')[:80]})"
        else:
            disagreements.append(
                {
                    **item,
                    "annotator_1": a1,
                    "ann1_reason": ann1[pid].get("reason", ""),
                    "annotator_2": a2,
                    "ann2_reason": ann2[pid].get("reason", ""),
                }
            )
            if pid in adj_map:
                gold = int(adj_map[pid]["gold_label"])
                note = f"[auto_s2_dual_audit adjudicated] {adj_map[pid].get('reason', '')[:100]}"
            else:
                gold = a1  # placeholder until adjudicated
                note = f"[auto_s2_dual_audit PENDING_ADJ] a1={a1}, a2={a2}"

        rows.append(
            {
                "src_old": item["src_old"],
                "dst_new": item["dst_new"],
                "gold_label": gold,
                "annotator_1": a1,
                "annotator_2": a2,
                "notes": note,
            }
        )

    kappa = cohens_kappa_score(y1_all, y2_all)
    print(f"Total pairs: {len(rows)} | Disagreements: {len(disagreements)} | Cohen's Kappa: {kappa:.4f}")
    print("annotator_1 dist:", dict(Counter(y1_all)))
    print("annotator_2 dist:", dict(Counter(y2_all)))

    if disagreements and not adj_path.exists():
        dis_path = SCRATCH_DIR / "f1_disagreements.json"
        with open(dis_path, "w", encoding="utf-8") as f:
            json.dump(disagreements, f, indent=2, ensure_ascii=False)
        print(f"Wrote {len(disagreements)} disagreements to {dis_path} for adjudication.")
        return

    out_df = pd.DataFrame(rows, columns=["src_old", "dst_new", "gold_label", "annotator_1", "annotator_2", "notes"])
    out_df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(out_df)} gold edges to {OUT_CSV}")
    print("gold_label dist:", dict(out_df["gold_label"].value_counts()))


if __name__ == "__main__":
    main()
