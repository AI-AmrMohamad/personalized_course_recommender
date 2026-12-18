"""Unit tests for Apriori and FP-Growth association rule mining."""

import tempfile
import shutil

from src.data_generator import generate_datasets
from src.preprocessing import build_transaction_basket
from src.association_mining import (
    mine_frequent_itemsets,
    mine_association_rules,
    benchmark_apriori_vs_fpgrowth,
    recommend_from_association_rules,
)


def test_apriori_and_fpgrowth_produce_identical_itemsets():
    tmp_dir = tempfile.mkdtemp()
    try:
        _, _, e = generate_datasets(output_dir=tmp_dir, n_students=120, seed=42)
        basket = build_transaction_basket(e, min_grade=65.0)

        freq_ap, _ = mine_frequent_itemsets(basket, algorithm="apriori", min_support=0.18, max_len=3)
        freq_fp, _ = mine_frequent_itemsets(basket, algorithm="fpgrowth", min_support=0.18, max_len=3)

        assert set(freq_ap["itemsets"]) == set(freq_fp["itemsets"])
        assert len(freq_fp) > 0
    finally:
        shutil.rmtree(tmp_dir)


def test_association_rules_and_recommendations():
    tmp_dir = tempfile.mkdtemp()
    try:
        _, _, e = generate_datasets(output_dir=tmp_dir, n_students=150, seed=42)
        basket = build_transaction_basket(e, min_grade=65.0)

        res = mine_association_rules(basket, algorithm="fpgrowth", min_support=0.12, min_confidence=0.50, min_lift=1.05)
        rules = res["rules"]
        assert not rules.empty
        assert (rules["confidence"] >= 0.50).all()
        assert (rules["lift"] >= 1.05).all()

        recs = recommend_from_association_rules({"CS101", "CS104", "CS105"}, rules, top_k=5)
        assert len(recs) > 0
        assert all(r["course_id"] not in {"CS101", "CS104", "CS105"} for r in recs)

        bench = benchmark_apriori_vs_fpgrowth(basket, support_thresholds=(0.25, 0.20))
        assert bench["itemsets_match"].all()
    finally:
        shutil.rmtree(tmp_dir)
