import time
import pandas as pd
from mlxtend.frequent_patterns import (
    apriori as _mlxtend_apriori,
    fpgrowth as _mlxtend_fpgrowth,
    association_rules as _mlxtend_rules,
)


def mine_frequent_itemsets(basket_df: pd.DataFrame, algorithm: str = "fpgrowth", min_support: float = 0.12, max_len: int = 3):
    alg = algorithm.lower().strip()
    t0 = time.perf_counter()
    freq = (
        _mlxtend_apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
        if alg == "apriori"
        else _mlxtend_fpgrowth(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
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
    freq, runtime = mine_frequent_itemsets(basket_df, algorithm=algorithm, min_support=min_support, max_len=max_len)
    empty_cols = [
        "antecedents", "consequents", "antecedent support",
        "consequent support", "support", "confidence", "lift", "leverage", "conviction",
    ]
    if freq.empty:
        rules = pd.DataFrame(columns=empty_cols)
    else:
        rules = _mlxtend_rules(freq, metric="confidence", min_threshold=min_confidence)
        if not rules.empty:
            rules = (
                rules[rules["lift"] >= min_lift]
                .sort_values(["lift", "confidence"], ascending=False)
                .reset_index(drop=True)
            )

    return {
        "frequent_itemsets": freq,
        "rules": rules,
        "runtime_sec": runtime,
        "backend": "mlxtend",
    }


def benchmark_apriori_vs_fpgrowth(
    basket_df: pd.DataFrame,
    support_thresholds=(0.25, 0.20, 0.15, 0.12, 0.10),
    max_len: int = 3,
) -> pd.DataFrame:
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


def recommend_from_association_rules(completed_courses: set, rules_df: pd.DataFrame, top_k: int = 10, max_rules_scan: int = 1000) -> list:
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
                    "course_id": cid, "score": rule_score,
                    "confidence": conf_f, "lift": lift_f, "support": supp_f,
                    "triggered_by": sorted(ants),
                }
    return sorted(candidate_best.values(), key=lambda x: x["score"], reverse=True)[:top_k]


def format_rules_for_display(rules_df: pd.DataFrame, course_name_map: dict = None) -> pd.DataFrame:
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