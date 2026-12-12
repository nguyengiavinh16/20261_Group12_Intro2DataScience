"""Mine 150 topic/node-disjoint multi-hop subgraphs from the real citation DAG for F5 Ground Truth."""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

sys.path.insert(0, ".")
from src.utils.text_utils import infer_domain_tags

SCRATCH_DIR = Path(r"C:\Users\NCPC\.gemini\antigravity\brain\e83c6605-e478-4ba0-a4f2-378a9e0d178f\scratch")

# Exact target distribution: 100 train/val (80 train, 20 val) + 50 test = 150 total
TARGETS = {
    "lineage_chain": {"train": 20, "val": 5, "test": 13},
    "branch_comparison": {"train": 20, "val": 5, "test": 13},
    "cross_domain_bridge": {"train": 20, "val": 5, "test": 12},
    "filtered_synthesis": {"train": 20, "val": 5, "test": 12},
}

VENUE_GROUPS = {
    "NeurIPS": "ML",
    "ICML": "ML",
    "ICLR": "ML",
    "JMLR": "ML",
    "AAAI": "AI",
    "CVPR": "Vision",
    "ICCV": "Vision",
    "ECCV": "Vision",
}


def main() -> None:
    rng = random.Random(42)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    nodes_df = pd.read_parquet(
        "data/processed/nodes.parquet",
        columns=["node_idx", "paper_id", "title", "abstract", "year", "venue", "has_abstract", "citation_count_raw"],
    )
    f1_edge_df = pd.read_parquet(
        "data/processed/f1_edge_oof.parquet",
        columns=["src_idx", "dst_idx", "src_old", "dst_new", "w_salience_oof", "pred_label_oof"],
    )

    valid_mask = nodes_df["has_abstract"].astype(bool) & (nodes_df["abstract"].fillna("").str.len() >= 150)
    valid_nodes = set(nodes_df.loc[valid_mask, "node_idx"].astype(int).tolist())
    print(f"Valid nodes (has_abstract & len>=150): {len(valid_nodes)}")

    node_info: Dict[int, Dict[str, Any]] = {}
    for row in nodes_df.loc[valid_mask].itertuples(index=False):
        nidx = int(row.node_idx)
        doms = [k for k, v in infer_domain_tags(f"{row.title} {row.abstract}").items() if v == 1]
        node_info[nidx] = {
            "node_idx": nidx,
            "paper_id": str(row.paper_id),
            "title": str(row.title),
            "abstract": str(row.abstract)[:1200],
            "year": int(row.year),
            "venue": str(row.venue),
            "venue_group": VENUE_GROUPS.get(str(row.venue), "Other"),
            "domains": doms,
            "cites": int(row.citation_count_raw or 0),
        }

    # Build strong directed DAG adjacency (year_old < year_new)
    edges_valid = f1_edge_df[
        f1_edge_df["src_idx"].isin(valid_nodes)
        & f1_edge_df["dst_idx"].isin(valid_nodes)
        & (f1_edge_df["w_salience_oof"] >= 0.45)
    ].sort_values("w_salience_oof", ascending=False)

    out_adj: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    edge_pair_set: Set[Tuple[int, int]] = set()
    for row in edges_valid.itertuples(index=False):
        u, v, w = int(row.src_idx), int(row.dst_idx), float(row.w_salience_oof)
        if node_info[u]["year"] < node_info[v]["year"]:
            out_adj[u].append((v, w))
            edge_pair_set.add((u, v))

    # Keep top-12 strongest outgoing edges per node for clean diverse mining
    for u in list(out_adj.keys()):
        out_adj[u] = out_adj[u][:15]

    print(f"Nodes with strong outgoing edges: {len(out_adj)}")

    used_train_nodes: Set[int] = set()
    used_test_nodes: Set[int] = set()
    used_subgraphs: Set[Tuple[int, ...]] = set()

    def can_use(nids: Set[int], split: str) -> bool:
        key = tuple(sorted(nids))
        if key in used_subgraphs:
            return False
        if split == "test":
            return not (nids & used_train_nodes) and not (nids & used_test_nodes)
        return not (nids & used_test_nodes) and not (nids & used_train_nodes)

    def mark_used(nids: Set[int], split: str) -> None:
        used_subgraphs.add(tuple(sorted(nids)))
        if split == "test":
            used_test_nodes.update(nids)
        else:
            used_train_nodes.update(nids)

    def collect_edges(nids: Set[int]) -> List[List[str]]:
        res = []
        for u in nids:
            for v in nids:
                if u != v and (u, v) in edge_pair_set:
                    res.append([node_info[u]["paper_id"], node_info[v]["paper_id"]])
        return res

    # Candidate pools for each q_type
    all_roots = [u for u in out_adj.keys() if len(node_info[u]["domains"]) >= 1]
    rng.shuffle(all_roots)

    split_schedule: List[Tuple[str, str]] = []
    for q_type, counts in TARGETS.items():
        for sp in ("test", "val", "train"):
            for _ in range(counts[sp]):
                split_schedule.append((q_type, sp))

    # Interleave test & train/val across types so neither exhausts good roots first
    interleaved: List[Tuple[str, str]] = []
    by_type = defaultdict(list)
    for qt, sp in split_schedule:
        by_type[qt].append(sp)
    max_len = max(len(v) for v in by_type.values())
    for i in range(max_len):
        for qt in TARGETS.keys():
            if i < len(by_type[qt]):
                interleaved.append((qt, by_type[qt][i]))

    mined: List[Dict[str, Any]] = []

    def try_lineage(split: str, min_sal: float = 0.55) -> Dict[str, Any] | None:
        for u in all_roots:
            if u in used_train_nodes or u in used_test_nodes:
                continue
            for v, w1 in out_adj[u]:
                if w1 < min_sal or v not in out_adj:
                    continue
                for x, w2 in out_adj[v]:
                    if w2 < min_sal:
                        continue
                    nids = {u, v, x}
                    # Try extending to 4th node occasionally
                    for z, w3 in out_adj.get(x, []):
                        if w3 >= min_sal and z not in nids and can_use(nids | {z}, split):
                            nids = nids | {z}
                            break
                    if not can_use(nids, split):
                        continue
                    yrs = [node_info[n]["year"] for n in nids]
                    doms = [d for n in nids for d in node_info[n]["domains"]]
                    dom = max(set(doms), key=doms.count) if doms else "ML"
                    return {
                        "q_type": "lineage_chain",
                        "split": split,
                        "nids": sorted(nids, key=lambda n: node_info[n]["year"]),
                        "filters": {"year_min": min(yrs), "year_max": max(yrs), "domain": dom},
                    }
        return None

    def try_branch(split: str, min_sal: float = 0.55) -> Dict[str, Any] | None:
        for u in all_roots:
            if u in used_train_nodes or u in used_test_nodes:
                continue
            children = [(v, w) for v, w in out_adj[u] if w >= min_sal]
            if len(children) < 2:
                continue
            for i in range(min(5, len(children))):
                for j in range(i + 1, min(6, len(children))):
                    v1, _ = children[i]
                    v2, _ = children[j]
                    nids = {u, v1, v2}
                    if not can_use(nids, split):
                        continue
                    yrs = [node_info[n]["year"] for n in nids]
                    doms = [d for n in nids for d in node_info[n]["domains"]]
                    dom = max(set(doms), key=doms.count) if doms else "ML"
                    return {
                        "q_type": "branch_comparison",
                        "split": split,
                        "nids": sorted(nids, key=lambda n: node_info[n]["year"]),
                        "filters": {"year_min": min(yrs), "year_max": max(yrs), "domain": dom},
                    }
        return None

    def try_cross_domain(split: str, min_sal: float = 0.50) -> Dict[str, Any] | None:
        for u in all_roots:
            if u in used_train_nodes or u in used_test_nodes:
                continue
            u_doms = set(node_info[u]["domains"])
            if not u_doms:
                continue
            for v, w1 in out_adj[u]:
                if w1 < min_sal:
                    continue
                v_doms = set(node_info[v]["domains"])
                for x, w2 in out_adj.get(v, []):
                    if w2 < min_sal:
                        continue
                    x_doms = set(node_info[x]["domains"])
                    nids = {u, v, x}
                    all_doms = u_doms | v_doms | x_doms
                    v_groups = {node_info[n]["venue_group"] for n in nids}
                    # Must have disjoint domain or at least 2 distinct primary domains & 2 venue groups
                    if len(all_doms) >= 2 and not (u_doms & x_doms) and len(v_groups) >= 2:
                        if can_use(nids, split):
                            yrs = [node_info[n]["year"] for n in nids]
                            dom_list = sorted(all_doms)
                            return {
                                "q_type": "cross_domain_bridge",
                                "split": split,
                                "nids": sorted(nids, key=lambda n: node_info[n]["year"]),
                                "filters": {"year_min": min(yrs), "year_max": max(yrs), "domain": f"{dom_list[0]}->{dom_list[-1]}"},
                            }
        return None

    def try_filtered(split: str, min_sal: float = 0.50) -> Dict[str, Any] | None:
        for u in all_roots:
            if u in used_train_nodes or u in used_test_nodes:
                continue
            u_doms = set(node_info[u]["domains"])
            if not u_doms:
                continue
            # Prefer a clean 3-5 year span (e.g., <= 4 years difference)
            for v, w1 in out_adj[u]:
                if w1 < min_sal:
                    continue
                if node_info[v]["year"] - node_info[u]["year"] > 3:
                    continue
                common_uv = u_doms & set(node_info[v]["domains"])
                if not common_uv:
                    continue
                # Either chain u->v->x or branch u->v, u->x
                cands_x = [(x, w2) for x, w2 in out_adj.get(v, []) if w2 >= min_sal] + [
                    (x, w2) for x, w2 in out_adj[u] if x != v and w2 >= min_sal
                ]
                for x, _ in cands_x:
                    if x in (u, v):
                        continue
                    common_all = common_uv & set(node_info[x]["domains"])
                    if not common_all:
                        continue
                    nids = {u, v, x}
                    yrs = [node_info[n]["year"] for n in nids]
                    if max(yrs) - min(yrs) <= 5 and can_use(nids, split):
                        dom = sorted(common_all)[0]
                        return {
                            "q_type": "filtered_synthesis",
                            "split": split,
                            "nids": sorted(nids, key=lambda n: node_info[n]["year"]),
                            "filters": {"year_min": min(yrs), "year_max": max(yrs), "domain": dom},
                        }
        return None

    for qt, sp in interleaved:
        item = None
        if qt == "lineage_chain":
            item = try_lineage(sp, 0.55) or try_lineage(sp, 0.45)
        elif qt == "branch_comparison":
            item = try_branch(sp, 0.55) or try_branch(sp, 0.45)
        elif qt == "cross_domain_bridge":
            item = try_cross_domain(sp, 0.50) or try_cross_domain(sp, 0.45)
        elif qt == "filtered_synthesis":
            item = try_filtered(sp, 0.50) or try_filtered(sp, 0.45)
        if item is None:
            raise RuntimeError(f"Failed to mine subgraph for {qt} / {sp}")
        nids = set(item["nids"])
        mark_used(nids, sp)
        item["gold_paper_ids"] = [node_info[n]["paper_id"] for n in item["nids"]]
        item["gold_edges"] = collect_edges(nids)
        item["papers"] = [
            {
                "paper_id": node_info[n]["paper_id"],
                "title": node_info[n]["title"],
                "year": node_info[n]["year"],
                "venue": node_info[n]["venue"],
                "domains": node_info[n]["domains"],
                "abstract": node_info[n]["abstract"],
            }
            for n in item["nids"]
        ]
        del item["nids"]
        mined.append(item)

    assert len(mined) == 150
    assert not (used_train_nodes & used_test_nodes)

    for idx, it in enumerate(mined, 1):
        it["qa_id"] = f"QA_{idx:03d}"

    # Write 5 batches of 30
    for b in range(5):
        batch = mined[b * 30 : (b + 1) * 30]
        bpath = SCRATCH_DIR / f"f5_subgraph_batch_{b+1}.json"
        with open(bpath, "w", encoding="utf-8") as f:
            json.dump(batch, f, indent=2, ensure_ascii=False)
        print(f"Wrote {len(batch)} subgraphs to {bpath}")

    print("Disjoint check: train/val nodes =", len(used_train_nodes), "| test nodes =", len(used_test_nodes), "| overlap =", len(used_train_nodes & used_test_nodes))


if __name__ == "__main__":
    main()
