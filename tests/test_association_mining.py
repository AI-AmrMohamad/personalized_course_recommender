"""Unit tests for Apriori and FP-Growth association rule mining."""

import tempfile
import shutil

from src.data_generator import generate_raw_datasets
from src.preprocessing import clean_datasets, build_transaction_basket
from src.association_mining import (
    mine_frequent_itemsets,
    mine_association_rules,
    benchmark_apriori_vs_fpgrowth,
    recommend_from_association_rules,
)


def test_apriori_and_fpgrowth_parity_and_rules():
    tmp_dir = tempfile.mkdtemp()
    try:
        rc, rs, re_df = generate_raw_datasets(output_dir=tmp_dir, n_students=150, seed=42, inject_dirty=True)
        _, _, e, _ = clean_datasets(rc, rs, re_df)
        basket = build_transaction_basket(e, min_grade=65.0)

        freq_ap, _ = mine_frequent_itemsets(basket, algorithm="apriori", min_support=0.18, max_len=3)
        freq_fp, _ = mine_frequent_itemsets(basket, algorithm="fpgrowth", min_support=0.18, max_len=3)
        assert set(freq_ap["itemsets"]) == set(freq_fp["itemsets"])

        res = mine_association_rules(basket, algorithm="fpgrowth", min_support=0.12, min_confidence=0.50, min_lift=1.05)
        assert not res["rules"].empty
        recs = recommend_from_association_rules({"CS101", "CS104", "CS105"}, res["rules"], top_k=5)
        assert len(recs) > 0

        bench = benchmark_apriori_vs_fpgrowth(basket, support_thresholds=(0.25, 0.20))
        assert bench["itemsets_match"].all()
    finally:
        shutil.rmtree(tmp_dir)
