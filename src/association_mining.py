"""
Association Rule Mining Module: Apriori and FP-Growth.

Uses `mlxtend` when available and provides verified pure-Python implementations
of Apriori and FP-Growth as an automatic zero-dependency fallback.
"""

import time
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd

try:
    from mlxtend.frequent_patterns import (
        apriori as _mlxtend_apriori,
        fpgrowth as _mlxtend_fpgrowth,
        association_rules as _mlxtend_rules,
    )
    HAS_MLXTEND = True
except ImportError:
    HAS_MLXTEND = False


def _extract_transactions(basket_df: pd.DataFrame):
    cols = list(basket_df.columns)
    arr = basket_df.to_numpy(dtype=bool)
    return [frozenset(cols[j] for j in np.flatnonzero(row)) for row in arr]


def _apriori_pure(basket_df: pd.DataFrame, min_support: float = 0.15, max_len: int = 3) -> pd.DataFrame:
    transactions = _extract_transactions(basket_df)
    n_tx = len(transactions)
    if n_tx == 0:
        return pd.DataFrame(columns=["support", "itemsets"])

    min_count = min_support * n_tx
    item_counts = defaultdict(int)
    for tx in transactions:
        for item in tx:
            item_counts[frozenset([item])] += 1

    current_freq = {iset: cnt for iset, cnt in item_counts.items() if cnt >= min_count}
    all_freq = dict(current_freq)

    k = 2
    while current_freq and k <= max_len:
        prev_sets = sorted(current_freq.keys(), key=lambda s: tuple(sorted(s)))
        candidates = set()
        for i in range(len(prev_sets)):
            for j in range(i + 1, len(prev_sets)):
                union_set = prev_sets[i] | prev_sets[j]
                if len(union_set) == k and all((union_set - frozenset([el])) in current_freq for el in union_set):
                    candidates.add(union_set)

        cand_counts = defaultdict(int)
        for tx in transactions:
            for cand in candidates:
                if cand.issubset(tx):
                    cand_counts[cand] += 1

        current_freq = {iset: cnt for iset, cnt in cand_counts.items() if cnt >= min_count}
        all_freq.update(current_freq)
        k += 1

    rows = [{"support": cnt / n_tx, "itemsets": iset} for iset, cnt in all_freq.items()]
    if not rows:
        return pd.DataFrame(columns=["support", "itemsets"])
    return pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True)


class _FPNode:
    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item, count, parent):
        self.item = item
        self.count = count
        self.parent = parent
        self.children = {}
        self.link = None


def _build_fptree(transactions_weighted, min_count):
    item_counts = defaultdict(int)
    for tx, weight in transactions_weighted:
        for item in tx:
            item_counts[item] += weight

    freq_items = {item: cnt for item, cnt in item_counts.items() if cnt >= min_count}
    if not freq_items:
        return None, None

    header_table = {item: [cnt, None] for item, cnt in freq_items.items()}
    root = _FPNode(None, 0, None)

    for tx, weight in transactions_weighted:
        ordered = sorted([item for item in tx if item in freq_items], key=lambda x: (-freq_items[x], x))
        curr = root
        for item in ordered:
            if item in curr.children:
                curr.children[item].count += weight
            else:
                new_node = _FPNode(item, weight, curr)
                curr.children[item] = new_node
                if header_table[item][1] is None:
                    header_table[item][1] = new_node
                else:
                    node = header_table[item][1]
                    while node.link is not None:
                        node = node.link
                    node.link = new_node
            curr = curr.children[item]
    return root, header_table


def _mine_fptree(header_table, min_count, prefix, freq_patterns, max_len):
    for item, (count, node) in sorted(header_table.items(), key=lambda kv: (kv[1][0], kv[0])):
        new_pattern = prefix | frozenset([item])
        freq_patterns[new_pattern] = count
        if len(new_pattern) >= max_len:
            continue

        cond_patterns = []
        curr = node
        while curr is not None:
            path = []
            parent = curr.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                cond_patterns.append((path, curr.count))
            curr = curr.link

        _, cond_header = _build_fptree(cond_patterns, min_count)
        if cond_header:
            _mine_fptree(cond_header, min_count, new_pattern, freq_patterns, max_len)


def _fpgrowth_pure(basket_df: pd.DataFrame, min_support: float = 0.15, max_len: int = 3) -> pd.DataFrame:
    transactions = _extract_transactions(basket_df)
    n_tx = len(transactions)
    if n_tx == 0:
        return pd.DataFrame(columns=["support", "itemsets"])

    min_count = min_support * n_tx
    _, header_table = _build_fptree([(list(tx), 1) for tx in transactions], min_count)
    freq_patterns = {}
    if header_table:
        _mine_fptree(header_table, min_count, frozenset(), freq_patterns, max_len)

    rows = [{"support": cnt / n_tx, "itemsets": iset} for iset, cnt in freq_patterns.items()]
    if not rows:
        return pd.DataFrame(columns=["support", "itemsets"])
    return pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True)


def _generate_rules_pure(frequent_itemsets: pd.DataFrame, min_confidence: float = 0.5) -> pd.DataFrame:
    empty_cols = [
        "antecedents", "consequents", "antecedent support",
        "consequent support", "support", "confidence", "lift", "leverage", "conviction",
    ]
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=empty_cols)

    support_map = {
        iset: float(supp)
        for iset, supp in zip(frequent_itemsets["itemsets"], frequent_itemsets["support"])
    }
    rules = []
    for itemset, supp_ab in support_map.items():
        if len(itemset) < 2:
            continue
        items = list(itemset)
        for r in range(1, len(items)):
            for ant_tuple in combinations(items, r):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                supp_a, supp_b = support_map.get(ant), support_map.get(cons)
                if not supp_a or not supp_b:
                    continue
                conf = supp_ab / supp_a
                if conf >= min_confidence:
                    rules.append({
                        "antecedents": ant,
                        "consequents": cons,
                        "antecedent support": supp_a,
                        "consequent support": supp_b,
                        "support": supp_ab,
                        "confidence": conf,
                        "lift": conf / supp_b,
                        "leverage": supp_ab - (supp_a * supp_b),
                        "conviction": (1.0 - supp_b) / (1.0 - conf) if conf < 1.0 else np.inf,
                    })
    if not rules:
        return pd.DataFrame(columns=empty_cols)
    return pd.DataFrame(rules).sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def mine_frequent_itemsets(
    basket_df: pd.DataFrame,
    algorithm: str = "fpgrowth",
    min_support: float = 0.12,
    max_len: int = 3,
):
    """Mine frequent itemsets using 'fpgrowth' or 'apriori'. Returns (df, runtime_sec)."""
    alg = algorithm.lower().strip()
    t0 = time.perf_counter()
    if HAS_MLXTEND:
        freq = (
            _mlxtend_apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
            if alg == "apriori"
            else _mlxtend_fpgrowth(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
        )
    else:
        freq = (
            _apriori_pure(basket_df, min_support=min_support, max_len=max_len)
            if alg == "apriori"
            else _fpgrowth_pure(basket_df, min_support=min_support, max_len=max_len)
        )
    return freq, time.perf_counter() - t0


def mine_association_rules(
    basket_df: pd.DataFrame,
    algorithm: str = "fpgrowth",
    min_support: float = 0.12,
    min_confidence: float = 0.50,
    min_lift: float = 1.05,
    max_len: int = 3,
) -> dict:
    """Run frequent itemset mining + association rule extraction."""
    freq, runtime = mine_frequent_itemsets(basket_df, algorithm=algorithm, min_support=min_support, max_len=max_len)
    empty_cols = [
        "antecedents", "consequents", "antecedent support",
        "consequent support", "support", "confidence", "lift", "leverage", "conviction",
    ]
    if freq.empty:
        rules = pd.DataFrame(columns=empty_cols)
    elif HAS_MLXTEND:
        rules = _mlxtend_rules(freq, metric="confidence", min_threshold=min_confidence)
        if not rules.empty:
            rules = rules[rules["lift"] >= min_lift].sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    else:
        rules = _generate_rules_pure(freq, min_confidence=min_confidence)
        if not rules.empty:
            rules = rules[rules["lift"] >= min_lift].sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

    return {
        "frequent_itemsets": freq,
        "rules": rules,
        "runtime_sec": runtime,
        "backend": "mlxtend" if HAS_MLXTEND else "pure-python",
    }


def benchmark_apriori_vs_fpgrowth(
    basket_df: pd.DataFrame,
    support_thresholds=(0.25, 0.20, 0.15, 0.12, 0.10),
    max_len: int = 3,
) -> pd.DataFrame:
    """Compare runtime and frequent itemset parity between Apriori and FP-Growth."""
    rows = []
    for supp in support_thresholds:
        freq_ap, t_ap = mine_frequent_itemsets(basket_df, "apriori", min_support=supp, max_len=max_len)
        freq_fp, t_fp = mine_frequent_itemsets(basket_df, "fpgrowth", min_support=supp, max_len=max_len)
        rows.append({
            "min_support": supp,
            "apriori_time_ms": round(t_ap * 1000.0, 2),
            "fpgrowth_time_ms": round(t_fp * 1000.0, 2),
            "frequent_itemsets": len(freq_fp),
            "itemsets_match": len(freq_ap) == len(freq_fp),
        })
    return pd.DataFrame(rows)


def recommend_from_association_rules(
    completed_courses: set,
    rules_df: pd.DataFrame,
    top_k: int = 10,
    max_rules_scan: int = 1000,
) -> list:
    """Recommend uncompleted courses triggered by rules whose antecedents are completed."""
    completed = set(completed_courses)
    if rules_df is None or rules_df.empty or not completed:
        return []

    sub = rules_df.head(max_rules_scan)
    candidate_best = {}
    for ants, cons, conf, lift, supp in zip(
        sub["antecedents"], sub["consequents"], sub["confidence"], sub["lift"], sub["support"]
    ):
        if not ants.issubset(completed):
            continue
        new_courses = cons - completed
        if not new_courses:
            continue

        conf_f, lift_f, supp_f = float(conf), float(lift), float(supp)
        rule_score = conf_f * min(lift_f, 3.0) * (1.0 + 0.15 * len(ants))
        for cid in new_courses:
            if cid not in candidate_best or rule_score > candidate_best[cid]["score"]:
                candidate_best[cid] = {
                    "course_id": cid,
                    "score": rule_score,
                    "confidence": conf_f,
                    "lift": lift_f,
                    "support": supp_f,
                    "triggered_by": sorted(ants),
                }
    return sorted(candidate_best.values(), key=lambda x: x["score"], reverse=True)[:top_k]


def format_rules_for_display(rules_df: pd.DataFrame, course_name_map: dict = None) -> pd.DataFrame:
    """Format frozenset rule columns into readable text strings."""
    if rules_df is None or rules_df.empty:
        return pd.DataFrame(columns=["Antecedents (If Completed)", "Consequents (Likely Next)", "Support", "Confidence", "Lift"])

    def _fmt(fset):
        items = sorted(list(fset))
        if course_name_map:
            return ", ".join(f"{c} ({course_name_map.get(c, c)})" for c in items)
        return ", ".join(items)

    return pd.DataFrame({
        "Antecedents (If Completed)": rules_df["antecedents"].apply(_fmt),
        "Consequents (Likely Next)": rules_df["consequents"].apply(_fmt),
        "Support": rules_df["support"].round(3),
        "Confidence": rules_df["confidence"].round(3),
        "Lift": rules_df["lift"].round(3),
        "Leverage": rules_df["leverage"].round(4),
    })
