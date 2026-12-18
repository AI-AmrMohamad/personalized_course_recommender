"""
Personalized Course Recommendation System — Core Data Mining Package.
"""

from src.data_generator import generate_datasets, TRACKS, LEARNING_STYLES
from src.preprocessing import (
    load_data,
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
    "generate_datasets",
    "TRACKS",
    "LEARNING_STYLES",
    "load_data",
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
