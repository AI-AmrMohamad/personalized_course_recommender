"""Unit tests for HybridCourseRecommender, prerequisite enforcement, learning path, and offline evaluation."""

import tempfile
import shutil

from src.data_generator import generate_raw_datasets
from src.preprocessing import (
    clean_datasets,
    engineer_and_prepare_features,
    build_user_item_matrix,
    build_transaction_basket,
    parse_prerequisites,
)
from src.association_mining import mine_association_rules
from src.collaborative_filtering import SVDRecommender
from src.recommender import HybridCourseRecommender, evaluate_all_models


def test_hybrid_prereqs_learning_path_and_evaluation():
    tmp_dir = tempfile.mkdtemp()
    try:
        rc, rs, re_df = generate_raw_datasets(output_dir=tmp_dir, n_students=120, seed=42, inject_dirty=True)
        c, s, e, _ = clean_datasets(rc, rs, re_df)
        prep = engineer_and_prepare_features(c, s, e)

        ui = build_user_item_matrix(e, all_courses=list(c["course_id"]))
        basket = build_transaction_basket(e, min_grade=65.0)
        svd = SVDRecommender(n_factors=8).fit(ui)
        rules = mine_association_rules(basket, min_support=0.12, min_confidence=0.45)["rules"]

        hybrid = HybridCourseRecommender(c, svd, rules)
        completed = {"CS101", "CS102", "CS104", "CS105"}
        profile = {
            "primary_interest": "AI & ML", "secondary_interest": "Data Science",
            "learning_style": "Analytical", "cumulative_gpa": 3.5,
            "study_hours_per_week": 16.0, "attendance_rate": 0.90, "lms_engagement": 0.82,
        }
        recs = hybrid.recommend(profile, completed, course_ratings={"CS101": 4.5, "CS104": 4.8, "CS105": 4.3}, top_k=6, enforce_prereqs=True)
        assert not recs.empty
        lookup = c.set_index("course_id")["prerequisites"].to_dict()
        for cid in recs["course_id"]:
            assert set(parse_prerequisites(lookup[cid])).issubset(completed)

        path = hybrid.build_learning_path(profile, completed, course_ratings={"CS101": 4.5, "CS104": 4.8, "CS105": 4.3}, n_semesters=3, max_credits_per_semester=12)
        assert len(path) >= 2

        rating_df, ranking_df = evaluate_all_models(c, prep["students_engineered"], e, k=5, test_ratio=0.25, seed=42)
        assert len(rating_df) == 3
        assert len(ranking_df) == 6
    finally:
        shutil.rmtree(tmp_dir)
