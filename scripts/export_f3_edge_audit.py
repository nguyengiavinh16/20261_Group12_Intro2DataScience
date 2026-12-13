"""Export a frozen, stratified 210-edge blind audit sample (70 strong / 70 mid / 70 weak) for F3."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 210-edge blind audit sample and hidden key")
    parser.add_argument("--nodes", default="data/processed/nodes.parquet")
    parser.add_argument("--f1-edges", default="data/processed/f1_edge_oof.parquet")
    parser.add_argument("--obs-year", type=int, default=2025)
    parser.add_argument("--n-per-stratum", type=int, default=70)
    parser.add_argument("--min-abs-len", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="artifacts/f3_audit")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_parquet(
        args.nodes,
        columns=["node_idx", "paper_id", "title", "abstract", "year"],
    )
    nodes["abs_len"] = nodes["abstract"].fillna("").astype(str).str.strip().str.len()
    valid_nodes = nodes[(nodes["year"] > 0) & (nodes["year"] <= args.obs_year) & (nodes["abs_len"] > args.min_abs_len)].copy()
    valid_idx = set(valid_nodes["node_idx"].to_numpy(dtype=np.int64))

    edges = pd.read_parquet(
        args.f1_edges,
        columns=[
            "src_idx",
            "dst_idx",
            "s1",
            "s2",
            "s3",
            "silver_label",
            "is_strong_edge",
            "w_salience_oof",
            "E2_s1_ref_pct",
            "E6_term_overlap",
            "E10_bib_jaccard",
            "E15_n_avail_signals",
        ],
    )
    elig = edges[
        edges["src_idx"].isin(valid_idx)
        & edges["dst_idx"].isin(valid_idx)
        & (edges["E15_n_avail_signals"] >= 2)
    ].copy()

    elig["stratum"] = np.where(
        elig["silver_label"] == 2,
        "strong",
        np.where(elig["silver_label"] == 1, "mid", "weak"),
    )

    rng = np.random.default_rng(args.seed)
    parts = []
    for st in ("strong", "mid", "weak"):
        pool = elig[elig["stratum"] == st]
        if len(pool) < args.n_per_stratum:
            raise ValueError(f"Stratum {st} has only {len(pool)} edges (< {args.n_per_stratum})")
        chosen_pos = rng.choice(len(pool), size=args.n_per_stratum, replace=False)
        parts.append(pool.iloc[chosen_pos])

    sampled = pd.concat(parts, ignore_index=True)
    perm = rng.permutation(len(sampled))
    sampled = sampled.iloc[perm].reset_index(drop=True)
    sampled["audit_id"] = [f"AUD_{i+1:03d}" for i in range(len(sampled))]

    node_meta = valid_nodes.set_index("node_idx")[["paper_id", "title", "abstract", "year"]]

    # src_idx = older/cited paper; dst_idx = newer/citing paper in G_flow
    cited = node_meta.loc[sampled["src_idx"].to_numpy(dtype=np.int64)].reset_index(drop=True)
    citing = node_meta.loc[sampled["dst_idx"].to_numpy(dtype=np.int64)].reset_index(drop=True)

    sample_df = pd.DataFrame(
        {
            "audit_id": sampled["audit_id"],
            "citing_paper_id": citing["paper_id"].astype(str),
            "citing_title": citing["title"].astype(str),
            "citing_abstract": citing["abstract"].astype(str),
            "citing_year": citing["year"].astype(int),
            "cited_paper_id": cited["paper_id"].astype(str),
            "cited_title": cited["title"].astype(str),
            "cited_abstract": cited["abstract"].astype(str),
            "cited_year": cited["year"].astype(int),
            "label": "",
        }
    )

    key_df = pd.DataFrame(
        {
            "audit_id": sampled["audit_id"],
            "src_idx": sampled["src_idx"].astype(int),
            "dst_idx": sampled["dst_idx"].astype(int),
            "cited_paper_id": cited["paper_id"].astype(str),
            "citing_paper_id": citing["paper_id"].astype(str),
            "stratum": sampled["stratum"].astype(str),
            "s1": sampled["s1"].astype(int),
            "s2": sampled["s2"].astype(int),
            "s3": sampled["s3"].astype(int),
            "E2_s1_ref_pct": sampled["E2_s1_ref_pct"].astype(float),
            "E10_bib_jaccard": sampled["E10_bib_jaccard"].astype(float),
            "E6_term_overlap": sampled["E6_term_overlap"].astype(float),
            "silver_label": sampled["silver_label"].astype(int),
            "is_strong_edge": sampled["is_strong_edge"].astype(bool),
            "w_salience_oof": sampled["w_salience_oof"].astype(float),
        }
    )

    sample_df.to_csv(out_dir / "edge_audit_sample.csv", index=False)
    key_df.to_csv(out_dir / "edge_audit_key.csv", index=False)
    print(f"Exported {len(sample_df)} blind edges to {out_dir / 'edge_audit_sample.csv'}")
    print("Stratum counts in key:", key_df["stratum"].value_counts().to_dict())


if __name__ == "__main__":
    main()
