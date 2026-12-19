"""
Personalized Course Recommendation System — Data Mining Package.
Algorithms: Association Rule Mining (Apriori & FP-Growth) + Collaborative Filtering (User-CF, Item-CF, SVD).
"""

from src.data_generator import generate_raw_datasets, get_default_data_dir, TRACKS, LEARNING_STYLES
from src.preprocessing import (
    load_raw_data,
    clean_datasets,
    engineer_and_prepare_features,
    load_full_pipeline_data,
    parse_prerequisites,
    build_user_item_matrix,
    build_transaction_basket,
    compute_dataset_summary,
)
from src.association_mining import (
    mine_frequent_itemsets,
    mine_association_rules,
    benchmark_apriori_vs_fpgrowth,
    recommend_from_association_rules,
    format_rules_for_display,
)
from src.collaborative_filtering import UserBasedCF, ItemBasedCF, SVDRecommender
from src.recommender import HybridCourseRecommender, evaluate_all_models

__all__ = [
    "generate_raw_datasets",
    "get_default_data_dir",
    "TRACKS",
    "LEARNING_STYLES",
    "load_raw_data",
    "clean_datasets",
    "engineer_and_prepare_features",
    "load_full_pipeline_data",
    "parse_prerequisites",
    "build_user_item_matrix",
    "build_transaction_basket",
    "compute_dataset_summary",
    "mine_frequent_itemsets",
    "mine_association_rules",
    "benchmark_apriori_vs_fpgrowth",
    "recommend_from_association_rules",
    "format_rules_for_display",
    "UserBasedCF",
    "ItemBasedCF",
    "SVDRecommender",
    "HybridCourseRecommender",
    "evaluate_all_models",
]
