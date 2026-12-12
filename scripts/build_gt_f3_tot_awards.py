"""Build data/ground_truth/f3_tot_awards.csv from verified Test-of-Time awards (paper_year >= 2010)."""

from __future__ import annotations

import difflib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

sys.path.insert(0, ".")
from src.utils.text_utils import normalize_title

# Verified official Test-of-Time awards & official Honorable Mentions / Runners-up
# for papers published >= 2010 in the 8 corpus venues.
TOT_AWARDS: List[Tuple[str, str, int, int, str]] = [
    # NeurIPS Test of Time Award (paper_year 2010-2016)
    ("Online Learning for Latent Dirichlet Allocation", "NeurIPS", 2010, 2021, "NeurIPS Test of Time Award"),
    ("HOGWILD!: A Lock-Free Approach to Parallelizing Stochastic Gradient Descent", "NeurIPS", 2011, 2020, "NeurIPS Test of Time Award"),
    ("ImageNet Classification with Deep Convolutional Neural Networks", "NeurIPS", 2012, 2022, "NeurIPS Test of Time Award"),
    ("Distributed Representations of Words and Phrases and their Compositionality", "NeurIPS", 2013, 2023, "NeurIPS Test of Time Award"),
    ("Generative Adversarial Nets", "NeurIPS", 2014, 2024, "NeurIPS Test of Time Award"),
    ("Sequence to Sequence Learning with Neural Networks", "NeurIPS", 2014, 2024, "NeurIPS Test of Time Award"),
    ("Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", "NeurIPS", 2015, 2025, "NeurIPS Test of Time Award"),
    ("Equality of Opportunity in Supervised Learning", "NeurIPS", 2016, 2026, "NeurIPS Test of Time Award"),
    # ICML Test of Time Award + Official Honorable Mentions / Runners-Up (paper_year 2010-2016)
    ("Gaussian Process Optimization in the Bandit Setting: No Regret and Experimental Design", "ICML", 2010, 2020, "ICML Test of Time Award"),
    ("Bayesian Learning via Stochastic Gradient Langevin Dynamics", "ICML", 2011, 2021, "ICML Test of Time Award"),
    ("Poisoning Attacks against Support Vector Machines", "ICML", 2012, 2022, "ICML Test of Time Award"),
    ("Building high-level features using large scale unsupervised learning", "ICML", 2012, 2022, "ICML Test of Time Honorable Mention"),
    ("On Causal and Anticausal Learning", "ICML", 2012, 2022, "ICML Test of Time Honorable Mention"),
    ("Learning Fair Representations", "ICML", 2013, 2023, "ICML Test of Time Award"),
    ("Deep Canonical Correlation Analysis", "ICML", 2013, 2023, "ICML Test of Time Runner-Up"),
    ("Making a Science of Model Search: Hyperparameter Optimization in Hundreds of Dimensions for Vision Architectures", "ICML", 2013, 2023, "ICML Test of Time Runner-Up"),
    ("DeCAF: A Deep Convolutional Activation Feature for Generic Visual Recognition", "ICML", 2014, 2024, "ICML Test of Time Award"),
    ("Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", "ICML", 2015, 2025, "ICML Test of Time Award"),
    ("Trust Region Policy Optimization", "ICML", 2015, 2025, "ICML Test of Time Honorable Mention"),
    ("Variational Inference with Normalizing Flows", "ICML", 2015, 2025, "ICML Test of Time Honorable Mention"),
    ("Asynchronous Methods for Deep Reinforcement Learning", "ICML", 2016, 2026, "ICML Test of Time Award"),
    # ICLR Test of Time Award + Official Runners-Up (paper_year 2013-2016)
    ("Auto-Encoding Variational Bayes", "ICLR", 2014, 2024, "ICLR Test of Time Award"),
    ("Intriguing properties of neural networks", "ICLR", 2014, 2024, "ICLR Test of Time Runner-Up"),
    ("Adam: A Method for Stochastic Optimization", "ICLR", 2015, 2025, "ICLR Test of Time Award"),
    ("Neural Machine Translation by Jointly Learning to Align and Translate", "ICLR", 2015, 2025, "ICLR Test of Time Runner-Up"),
    ("Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks", "ICLR", 2016, 2026, "ICLR Test of Time Award"),
    ("Continuous control with deep reinforcement learning", "ICLR", 2016, 2026, "ICLR Test of Time Award"),
    # CVPR Longuet-Higgins Prize (paper_year 2010-2016)
    ("Secrets of optical flow estimation and their principles", "CVPR", 2010, 2020, "CVPR Longuet-Higgins Prize"),
    ("Accurate, dense, and robust multiview stereopsis", "CVPR", 2010, 2020, "CVPR Longuet-Higgins Prize"),
    ("Real-time human pose recognition in parts from single depth images", "CVPR", 2011, 2021, "CVPR Longuet-Higgins Prize"),
    ("Baby talk: Understanding and generating simple image descriptions", "CVPR", 2011, 2021, "CVPR Longuet-Higgins Prize"),
    ("Are we ready for autonomous driving? The KITTI vision benchmark suite", "CVPR", 2012, 2022, "CVPR Longuet-Higgins Prize"),
    ("Online Object Tracking: A Benchmark", "CVPR", 2013, 2023, "CVPR Longuet-Higgins Prize"),
    ("Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation", "CVPR", 2014, 2024, "CVPR Longuet-Higgins Prize"),
    ("Fully Convolutional Networks for Semantic Segmentation", "CVPR", 2015, 2025, "CVPR Longuet-Higgins Prize"),
    ("Going Deeper with Convolutions", "CVPR", 2015, 2025, "CVPR Longuet-Higgins Prize"),
    ("Deep Residual Learning for Image Recognition", "CVPR", 2016, 2026, "CVPR Longuet-Higgins Prize"),
    ("You Only Look Once: Unified, Real-Time Object Detection", "CVPR", 2016, 2026, "CVPR Longuet-Higgins Prize"),
    # ICCV Helmholtz Prize (paper_year 2011, 2013, 2015)
    ("ORB: An efficient alternative to SIFT or SURF", "ICCV", 2011, 2021, "ICCV Helmholtz Prize"),
    ("HMDB: A large video database for human motion recognition", "ICCV", 2011, 2021, "ICCV Helmholtz Prize"),
    ("Action Recognition with Improved Trajectories", "ICCV", 2013, 2023, "ICCV Helmholtz Prize"),
    ("Fast R-CNN", "ICCV", 2015, 2025, "ICCV Helmholtz Prize"),
    # ECCV Koenderink Prize (paper_year 2010, 2012, 2014, 2016)
    ("Improving the Fisher Kernel for Large-Scale Image Classification", "ECCV", 2010, 2020, "ECCV Koenderink Prize"),
    ("BRIEF: Binary Robust Independent Elementary Features", "ECCV", 2010, 2020, "ECCV Koenderink Prize"),
    ("A Naturalistic Open Source Movie for Optical Flow Evaluation", "ECCV", 2012, 2022, "ECCV Koenderink Prize"),
    ("Indoor Segmentation and Support Inference from RGBD Images", "ECCV", 2012, 2022, "ECCV Koenderink Prize"),
    ("Microsoft COCO: Common Objects in Context", "ECCV", 2014, 2024, "ECCV Koenderink Prize"),
    ("LSD-SLAM: Large-Scale Direct Monocular SLAM", "ECCV", 2014, 2024, "ECCV Koenderink Prize"),
    ("SSD: Single Shot MultiBox Detector", "ECCV", 2016, 2026, "ECCV Koenderink Prize"),
]


def main() -> None:
    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["paper_id", "title", "norm_title", "venue", "year"],
    )
    exact_by_nt: Dict[str, List[Tuple[str, str, str, int]]] = {}
    v_pool: Dict[str, List[Tuple[str, str, int]]] = {}
    for row in nodes_df.itertuples(index=False):
        nt = str(row.norm_title)
        vn = str(row.venue)
        yr = int(row.year)
        exact_by_nt.setdefault(nt, []).append((nt, str(row.title), vn, yr))
        v_pool.setdefault(vn, []).append((nt, str(row.title), yr))

    records: List[Dict[str, object]] = []
    seen = set()
    unmatched: List[Tuple[str, str, int, int, str]] = []

    for title, venue, p_yr, a_yr, award_name in TOT_AWARDS:
        nt = normalize_title(title)
        matched_nt = None
        matched_yr = p_yr
        matched_venue = venue

        cands = exact_by_nt.get(nt, [])
        if cands:
            # Prefer exact venue + closest year
            cands_sorted = sorted(cands, key=lambda x: (x[2] != venue, abs(x[3] - p_yr)))
            matched_nt, _, matched_venue, matched_yr = cands_sorted[0]
        else:
            best_ratio = 0.0
            best_item = None
            for c_nt, _, c_yr in v_pool.get(venue, []):
                if abs(c_yr - p_yr) > 1:
                    continue
                r = difflib.SequenceMatcher(None, nt, c_nt).ratio()
                if r > best_ratio:
                    best_ratio = r
                    best_item = (c_nt, c_yr)
            if best_ratio >= 0.85 and best_item is not None:
                matched_nt, matched_yr = best_item

        if matched_nt is None:
            unmatched.append((title, venue, p_yr, a_yr, award_name))
            continue

        if matched_nt in seen:
            continue
        seen.add(matched_nt)
        records.append(
            {
                "title": title,
                "norm_title": matched_nt,
                "venue": matched_venue,
                "paper_year": int(matched_yr),
                "award_year": int(a_yr),
                "award_name": award_name,
            }
        )

    out_df = pd.DataFrame(
        records,
        columns=["title", "norm_title", "venue", "paper_year", "award_year", "award_name"],
    )
    out_df = out_df.sort_values(["paper_year", "venue", "title"]).reset_index(drop=True)
    out_path = Path("data/ground_truth/f3_tot_awards.csv")
    out_df.to_csv(out_path, index=False)

    print(f"Matched {len(out_df)}/{len(TOT_AWARDS)} ToT award papers -> saved to {out_path}")
    print(out_df.groupby(["venue", "paper_year"]).size().unstack(fill_value=0))
    if unmatched:
        print(f"\nUnmatched ({len(unmatched)}):")
        for u in unmatched:
            print(" ", u)


if __name__ == "__main__":
    main()
