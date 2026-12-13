"""Enrich F3 Ground Truth CSVs with verified paper_id (strict join on norm_title + venue + year) and source_url."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

sys.path.insert(0, ".")
from scripts.build_gt_f3_best_papers import OFFICIAL_SUPPLEMENTS
from src.utils.text_utils import normalize_title


TOT_SOURCE_URLS: Dict[str, str] = {
    "NeurIPS": "https://neurips.cc/Conferences/{award_year}/Awards",
    "ICML": "https://icml.cc/Conferences/{award_year}/Awards",
    "ICLR": "https://iclr.cc/Conferences/{award_year}/Awards",
    "CVPR": "https://www.thecvf.com/?page_id=213",
    "ICCV": "https://www.thecvf.com/?page_id=213",
    "ECCV": "https://www.computer.org/portal/web/awards/koenderink",
}

BEST_OFFICIAL_URLS: Dict[str, str] = {
    "ICLR": "https://iclr.cc/Conferences/{year}/Awards",
    "ECCV": "https://eccv.ecva.net/",
    "CVPR": "https://cvpr.thecvf.com/",
    "ICCV": "https://iccv.thecvf.com/",
    "NeurIPS": "https://neurips.cc/Conferences/{year}/Awards",
    "ICML": "https://icml.cc/Conferences/{year}/Awards",
    "AAAI": "https://aaai.org/about-aaai/aaai-awards/",
}

ORAL_SOURCE_URLS: Dict[Tuple[str, int], str] = {
    ("ICLR", 2018): "https://raw.githubusercontent.com/papercopilot/paperlists/main/iclr/iclr2018.json",
    ("ICLR", 2019): "https://raw.githubusercontent.com/papercopilot/paperlists/main/iclr/iclr2019.json",
    ("ICLR", 2020): "https://raw.githubusercontent.com/papercopilot/paperlists/main/iclr/iclr2020.json",
    ("ICLR", 2021): "https://raw.githubusercontent.com/papercopilot/paperlists/main/iclr/iclr2021.json",
    ("NeurIPS", 2018): "https://raw.githubusercontent.com/papercopilot/paperlists/main/nips/nips2018.json",
    ("NeurIPS", 2019): "https://raw.githubusercontent.com/papercopilot/paperlists/main/nips/nips2019.json",
    ("NeurIPS", 2020): "https://raw.githubusercontent.com/papercopilot/paperlists/main/nips/nips2020.json",
    ("NeurIPS", 2021): "https://raw.githubusercontent.com/papercopilot/paperlists/main/nips/nips2021.json",
    ("CVPR", 2019): "https://raw.githubusercontent.com/papercopilot/paperlists/main/cvpr/cvpr2019.json",
    ("CVPR", 2020): "https://raw.githubusercontent.com/papercopilot/paperlists/main/cvpr/cvpr2020.json",
    ("ICCV", 2019): "https://raw.githubusercontent.com/papercopilot/paperlists/main/iccv/iccv2019.json",
}


def main() -> None:
    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["paper_id", "norm_title", "venue", "year", "in_corpus"],
    )
    node_lookup: Dict[Tuple[str, str, int], str] = {}
    for row in nodes_df.itertuples(index=False):
        key = (str(row.norm_title), str(row.venue), int(row.year))
        node_lookup.setdefault(key, str(row.paper_id))

    gt_dir = Path("data/ground_truth")

    # 1. Tier 1: Test-of-Time
    tot_path = gt_dir / "f3_tot_awards.csv"
    tot_df = pd.read_csv(tot_path)
    tot_pids = []
    tot_urls = []
    for row in tot_df.itertuples(index=False):
        key = (str(row.norm_title), str(row.venue), int(row.paper_year))
        pid = node_lookup.get(key)
        if pid is None:
            raise ValueError(f"Tier 1 strict match failed for {key}")
        tot_pids.append(pid)
        tmpl = TOT_SOURCE_URLS.get(str(row.venue), "https://neurips.cc/")
        tot_urls.append(tmpl.format(award_year=int(row.award_year)))
    tot_df["paper_id"] = tot_pids
    tot_df["source_url"] = tot_urls
    tot_df.to_csv(tot_path, index=False)
    print(f"Enriched {tot_path}: {len(tot_df)} rows, all matched paper_id & source_url.")

    # 2. Tier 2: Best/Outstanding Papers
    best_path = gt_dir / "f3_best_papers.csv"
    best_df = pd.read_csv(best_path)
    supp_keys = {(normalize_title(t), v, int(y)) for (t, v, y, _) in OFFICIAL_SUPPLEMENTS}
    supp_award_types = {
        "Best Paper", "Outstanding Paper", "Best Student Paper",
        "Best Paper Honorable Mention", "Best Student Paper Honorable Mention",
        "Marr Prize Honorable Mention", "Outstanding Paper Honorable Mention",
        "Outstanding New Directions Honorable Mention",
        "Datasets and Benchmarks Best Paper Honorable Mention",
        "Best Application Paper", "Outstanding Student Paper",
        "Outstanding Paper (Social Impact)",
    }
    best_pids = []
    best_urls = []
    best_srcs = []
    for row in best_df.itertuples(index=False):
        key = (str(row.norm_title), str(row.venue), int(row.year))
        pid = node_lookup.get(key)
        if pid is None:
            raise ValueError(f"Tier 2 strict match failed for {key}")
        best_pids.append(pid)
        is_supp = (key in supp_keys) or (str(row.award_type) != "Best/Outstanding Paper" and str(row.award_type) in supp_award_types)
        if is_supp:
            tmpl = BEST_OFFICIAL_URLS.get(str(row.venue), "https://jeffhuang.com/best_paper_awards/")
            best_urls.append(tmpl.format(year=int(row.year)))
            best_srcs.append("official_supplement")
        else:
            best_urls.append("https://jeffhuang.com/best_paper_awards/")
            best_srcs.append("jeff_huang_html")
    best_df["paper_id"] = best_pids
    best_df["source_type"] = best_srcs
    best_df["source_url"] = best_urls
    best_df.to_csv(best_path, index=False)
    print(f"Enriched {best_path}: {len(best_df)} rows (sources: {pd.Series(best_srcs).value_counts().to_dict()}).")

    # 3. Tier 3: Oral / Spotlight vs Poster
    oral_path = gt_dir / "f3_oral_vs_poster.csv"
    oral_df = pd.read_csv(oral_path)
    oral_pids = []
    oral_urls = []
    for row in oral_df.itertuples(index=False):
        key = (str(row.norm_title), str(row.venue), int(row.year))
        pid = node_lookup.get(key)
        if pid is None:
            raise ValueError(f"Tier 3 strict match failed for {key}")
        oral_pids.append(pid)
        oral_urls.append(ORAL_SOURCE_URLS.get((str(row.venue), int(row.year)), "https://github.com/papercopilot/paperlists"))
    oral_df["paper_id"] = oral_pids
    oral_df["source_url"] = oral_urls
    oral_df.to_csv(oral_path, index=False)
    print(f"Enriched {oral_path}: {len(oral_df)} rows, all matched paper_id & source_url.")


if __name__ == "__main__":
    main()
