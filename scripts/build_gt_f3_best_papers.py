"""Build data/ground_truth/f3_best_papers.csv from Jeff Huang's Best Paper Awards + verified official venue awards (2014-2021)."""

from __future__ import annotations

import difflib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, ".")
from src.utils.text_utils import normalize_title

# Curated verified Best / Outstanding / Honorable Mention papers (2014-2021)
# supplementing Jeff Huang's Best Paper table (especially ICLR, ECCV, CVPR/ICCV/NeurIPS honorable mentions).
OFFICIAL_SUPPLEMENTS: List[Tuple[str, str, int, str]] = [
    # ICLR 2017-2021 (Jeff Huang omitted ICLR)
    ("Understanding deep learning requires rethinking generalization", "ICLR", 2017, "Best Paper"),
    ("Making Neural Programming Architectures Generalize via Recursion", "ICLR", 2017, "Best Paper"),
    ("Semi-supervised Knowledge Transfer for Deep Learning from Private Training Data", "ICLR", 2017, "Best Paper"),
    ("On the Convergence of Adam and Beyond", "ICLR", 2018, "Best Paper"),
    ("Spherical CNNs", "ICLR", 2018, "Best Paper"),
    ("Continuous Adaptation via Meta-Learning in Nonstationary and Competitive Environments", "ICLR", 2018, "Best Paper"),
    ("The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks", "ICLR", 2019, "Best Paper"),
    ("Ordered Neurons: Integrating Tree Structures into Recurrent Neural Networks", "ICLR", 2019, "Best Paper"),
    ("Beyond Fully-Connected Layers with Quaternions: Parameterization of Hypercomplex Multiplications with 1/n Parameters", "ICLR", 2021, "Outstanding Paper"),
    ("Complex Query Answering with Neural Link Predictors", "ICLR", 2021, "Outstanding Paper"),
    ("EigenGame: PCA as a Nash Equilibrium", "ICLR", 2021, "Outstanding Paper"),
    ("Learning Mesh-Based Simulation with Graph Networks", "ICLR", 2021, "Outstanding Paper"),
    ("Neural Synthesis of Binaural Speech from Mono Audio", "ICLR", 2021, "Outstanding Paper"),
    ("Optimal Rates for Averaged Stochastic Gradient Descent under Neural Tangent Kernel Regime", "ICLR", 2021, "Outstanding Paper"),
    ("Rethinking Architecture Selection in Differentiable NAS", "ICLR", 2021, "Outstanding Paper"),
    ("Score-Based Generative Modeling through Stochastic Differential Equations", "ICLR", 2021, "Outstanding Paper"),
    # ECCV 2014-2020 (Jeff Huang omitted ECCV)
    ("Large-Scale Object Classification Using Label Relation Graphs", "ECCV", 2014, "Best Paper"),
    ("Scene Chronology", "ECCV", 2014, "Best Paper"),
    ("Visualizing and Understanding Convolutional Networks", "ECCV", 2014, "Best Paper"),
    ("Focal Flow: Measuring Distance and Velocity with Defocus and Differential Motion", "ECCV", 2014, "Best Student Paper"),
    ("Real-Time 3D Reconstruction and 6-DoF Tracking with an Event Camera", "ECCV", 2016, "Best Paper"),
    ("The Fast Bilateral Solver", "ECCV", 2016, "Best Paper Honorable Mention"),
    ("Implicit 3D Orientation Learning for 6D Object Detection from RGB Images", "ECCV", 2018, "Best Paper"),
    ("Group Normalization", "ECCV", 2018, "Best Paper Honorable Mention"),
    ("GANimation: Anatomically-Aware Facial Animation from a Single Image", "ECCV", 2018, "Best Paper Honorable Mention"),
    ("RAFT: Recurrent All-Pairs Field Transforms for Optical Flow", "ECCV", 2020, "Best Paper"),
    ("Towards Streaming Perception", "ECCV", 2020, "Best Paper Honorable Mention"),
    ("NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis", "ECCV", 2020, "Best Paper Honorable Mention"),
    # CVPR Honorable Mentions & Best Student Papers 2014-2021
    ("3D Shape and Indirect Appearance by Structured Light Transport", "CVPR", 2014, "Best Paper Honorable Mention"),
    ("Partial Optimality by Pruning for MAP-Inference with General Graphical Models", "CVPR", 2014, "Best Student Paper"),
    ("Efficient Globally Optimal Consensus Maximisation with Tree Search", "CVPR", 2015, "Best Paper Honorable Mention"),
    ("Fully Convolutional Networks for Semantic Segmentation", "CVPR", 2015, "Best Paper Honorable Mention"),
    ("Picture: A Probabilistic Programming Language for Scene Perception", "CVPR", 2015, "Best Paper Honorable Mention"),
    ("Category-Specific Object Reconstruction from a Single Image", "CVPR", 2015, "Best Student Paper"),
    ("Sublabel-Accurate Relaxation of Nonconvex Energies", "CVPR", 2016, "Best Paper Honorable Mention"),
    ("Structural-RNN: Deep Learning on Spatio-Temporal Graphs", "CVPR", 2016, "Best Student Paper"),
    ("Annotating Object Instances with a Polygon-RNN", "CVPR", 2017, "Best Paper Honorable Mention"),
    ("YOLO9000: Better, Faster, Stronger", "CVPR", 2017, "Best Paper Honorable Mention"),
    ("Computational Imaging on the Electric Grid", "CVPR", 2017, "Best Student Paper"),
    ("Deep Learning of Graph Matching", "CVPR", 2018, "Best Paper Honorable Mention"),
    ("SPLATNet: Sparse Lattice Networks for Point Cloud Processing", "CVPR", 2018, "Best Paper Honorable Mention"),
    ("CodeSLAM - Learning a Compact, Optimisable Representation for Dense Visual SLAM", "CVPR", 2018, "Best Paper Honorable Mention"),
    ("Efficient Optimization for Rank-Based Loss Functions", "CVPR", 2018, "Best Paper Honorable Mention"),
    ("Total Capture: A 3D Deformation Model for Tracking Faces, Hands, and Bodies", "CVPR", 2018, "Best Student Paper"),
    ("A Style-Based Generator Architecture for Generative Adversarial Networks", "CVPR", 2019, "Best Paper Honorable Mention"),
    ("Learning the Depths of Moving People by Watching Frozen People", "CVPR", 2019, "Best Paper Honorable Mention"),
    ("Reinforced Cross-Modal Matching and Self-Supervised Imitation Learning for Vision-Language Navigation", "CVPR", 2019, "Best Student Paper"),
    ("DeepCap: Monocular Human Performance Capture Using Weak Supervision", "CVPR", 2020, "Best Student Paper Honorable Mention"),
    ("BSP-Net: Generating Compact Meshes via Binary Space Partitioning", "CVPR", 2020, "Best Student Paper"),
    ("Exploring Simple Siamese Representation Learning", "CVPR", 2021, "Best Paper Honorable Mention"),
    ("Learning High Fidelity Depths of Dressed Humans by Watching Social Media Dance Videos", "CVPR", 2021, "Best Paper Honorable Mention"),
    ("Less Is More: ClipBERT for Video-and-Language Learning via Sparse Sampling", "CVPR", 2021, "Best Paper Honorable Mention"),
    ("Task Programming: Learning Data Efficient Behavior Representations", "CVPR", 2021, "Best Student Paper"),
    # ICCV Marr Prize Honorable Mentions 2015-2021
    ("Holistically-Nested Edge Detection", "ICCV", 2015, "Marr Prize Honorable Mention"),
    ("First-Person Activity Forecasting with Online Inverse Reinforcement Learning", "ICCV", 2017, "Marr Prize Honorable Mention"),
    ("Asynchronous Single-Photon 3D Imaging", "ICCV", 2019, "Marr Prize Honorable Mention"),
    ("Specifying Object Attributes and Relations in Interactive Scene Generation", "ICCV", 2019, "Marr Prize Honorable Mention"),
    ("Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields", "ICCV", 2021, "Marr Prize Honorable Mention"),
    ("OpenGAN: Open-Set Recognition via Open Data Generation", "ICCV", 2021, "Marr Prize Honorable Mention"),
    ("Viewing Graph Solvability via Cycle Consistency", "ICCV", 2021, "Marr Prize Honorable Mention"),
    ("Common Objects in 3D: Large-Scale Learning and Evaluation of Real-Life 3D Category Reconstruction", "ICCV", 2021, "Marr Prize Honorable Mention"),
    # NeurIPS 2019 Honorable Mentions & 2021 Benchmarks HM
    ("Fast and Accurate Least-Mean-Squares Solvers", "NeurIPS", 2019, "Outstanding Paper Honorable Mention"),
    ("Nonparametric Density Estimation & Convergence Rates for GANs under Besov IPM Losses", "NeurIPS", 2019, "Outstanding Paper Honorable Mention"),
    ("Putting An End to End-to-End: Gradient-Isolated Learning of Representations", "NeurIPS", 2019, "Outstanding New Directions Honorable Mention"),
    ("Scene Representation Networks: Continuous 3D-Structure-Aware Neural Scene Representations", "NeurIPS", 2019, "Outstanding New Directions Honorable Mention"),
    ("RobustBench: a standardized adversarial robustness benchmark", "NeurIPS", 2021, "Datasets and Benchmarks Best Paper Honorable Mention"),
    # ICML 2014 Best Application Paper
    ("Compositional Morphology for Word Representations and Language Modelling", "ICML", 2014, "Best Application Paper"),
    # AAAI 2020-2021 additional winners
    ("Fair Division of Mixed Divisible and Indivisible Goods", "AAAI", 2020, "Outstanding Student Paper"),
    ("Mitigating Political Bias in Language Models Through Reinforced Calibration", "AAAI", 2021, "Outstanding Paper (Social Impact)"),
]


def map_jeff_conf(conf_str: str) -> str | None:
    u = conf_str.upper()
    if "AAAI" in u:
        return "AAAI"
    if "CVPR" in u:
        return "CVPR"
    if "ICCV" in u:
        return "ICCV"
    if "ECCV" in u:
        return "ECCV"
    if "ICML" in u:
        return "ICML"
    if "NEURIPS" in u or "NIPS" in u:
        return "NeurIPS"
    if "ICLR" in u:
        return "ICLR"
    return None


def fetch_jeff_huang() -> List[Tuple[str, str, int, str]]:
    url = "https://jeffhuang.com/best_paper_awards/"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    out: List[Tuple[str, str, int, str]] = []
    for tbl in soup.find_all("table"):
        trs = tbl.find_all("tr")
        if not trs:
            continue
        yr_txt = trs[0].get_text(strip=True)
        if not yr_txt.isdigit():
            continue
        yr = int(yr_txt)
        if not (2014 <= yr <= 2021):
            continue
        cur_conf = ""
        for tr in trs[1:]:
            tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
            if len(tds) == 3:
                cur_conf = tds[0]
                title = tds[1]
            elif len(tds) == 2:
                title = tds[0]
            else:
                continue
            venue = map_jeff_conf(cur_conf)
            if venue is not None and title:
                out.append((title, venue, yr, "Best/Outstanding Paper"))
    return out


def main() -> None:
    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["paper_id", "title", "norm_title", "venue", "year"],
    )
    nodes_sub = nodes_df[nodes_df["year"].between(2014, 2021)].copy()

    exact_lookup: Dict[Tuple[str, int], Tuple[str, str, str]] = {}
    vy_pool: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
    for row in nodes_sub.itertuples(index=False):
        nt = str(row.norm_title)
        yr = int(row.year)
        vn = str(row.venue)
        exact_lookup.setdefault((nt, yr), (nt, str(row.title), vn))
        vy_pool.setdefault((vn, yr), []).append((nt, str(row.title)))

    raw_items = fetch_jeff_huang()
    print(f"Fetched {len(raw_items)} rows from Jeff Huang (2014-2021)")
    raw_items.extend(OFFICIAL_SUPPLEMENTS)
    print(f"Total candidates including official supplements: {len(raw_items)}")

    records: List[Dict[str, object]] = []
    seen = set()
    unmatched: List[Tuple[str, str, int, str]] = []

    for title, venue, yr, award_type in raw_items:
        nt = normalize_title(title)
        if not nt:
            continue
        matched_nt = None
        matched_title = title
        matched_venue = venue

        if (nt, yr) in exact_lookup:
            matched_nt, _, matched_venue = exact_lookup[(nt, yr)]
        else:
            best_ratio = 0.0
            best_cand = None
            for c_nt, _ in vy_pool.get((venue, yr), []):
                r = difflib.SequenceMatcher(None, nt, c_nt).ratio()
                if r > best_ratio:
                    best_ratio = r
                    best_cand = c_nt
            if best_ratio >= 0.85 and best_cand is not None:
                matched_nt = best_cand

        if matched_nt is None:
            unmatched.append((title, venue, yr, award_type))
            continue

        key = (matched_nt, yr)
        if key in seen:
            continue
        seen.add(key)
        records.append(
            {
                "title": matched_title,
                "norm_title": matched_nt,
                "venue": matched_venue,
                "year": yr,
                "award_type": award_type,
            }
        )

    out_df = pd.DataFrame(records, columns=["title", "norm_title", "venue", "year", "award_type"])
    out_df = out_df.sort_values(["year", "venue", "title"]).reset_index(drop=True)
    out_path = Path("data/ground_truth/f3_best_papers.csv")
    out_df.to_csv(out_path, index=False)

    print(f"Matched {len(out_df)} papers -> saved to {out_path}")
    print("Breakdown by venue:")
    print(out_df.groupby(["venue", "year"]).size().unstack(fill_value=0))
    if unmatched:
        print(f"\nUnmatched ({len(unmatched)}):")
        for u in unmatched:
            print(" ", u)


if __name__ == "__main__":
    main()
