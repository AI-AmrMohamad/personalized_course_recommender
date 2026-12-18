"""Unit tests for HybridCourseRecommender, prerequisite enforcement, learning path, and evaluation."""

import tempfile
import shutil

from src.data_generator import generate_datasets
from src.preprocessing import build_user_item_matrix, build_transaction_basket, parse_prerequisites
from src.association_mining import mine_association_rules
from src.collaborative_filtering import SVDRecommender
from src.recommender import HybridCourseRecommender, evaluate_all_models


def test_hybrid_recommender_prereqs_and_learning_path():
    tmp_dir = tempfile.mkdtemp()
    try:
        c, s, e = generate_datasets(output_dir=tmp_dir, n_students=120, seed=42)
        ui = build_user_item_matrix(e, value_col="rating", all_courses=list(c["course_id"]))
        basket = build_transaction_basket(e, min_grade=65.0)
        svd = SVDRecommender(n_factors=8).fit(ui)
        rules = mine_association_rules(basket, min_support=0.12, min_confidence=0.45)["rules"]

        hybrid = HybridCourseRecommender(c, svd, rules)
        completed = {"CS101", "CS102", "CS104", "CS105"}
        profile = {
            "primary_interest": "AI & ML",
            "secondary_interest": "Data Science",
            "learning_style": "Analytical",
            "cumulative_gpa": 3.5,
            "study_hours_per_week": 16.0,
        }

        recs = hybrid.recommend(
            student_profile=profile,
            completed_courses=completed,
            course_ratings={"CS101": 4.5, "CS102": 4.0, "CS104": 4.7, "CS105": 4.4},
            top_k=6,
            enforce_prereqs=True,
        )
        assert not recs.empty
        assert set(recs["course_id"]).isdisjoint(completed)
        # Verify every recommended course has all prerequisites satisfied
        lookup = c.set_index("course_id")["prerequisites"].to_dict()
        for cid in recs["course_id"]:
            prereqs = parse_prerequisites(lookup[cid])
            assert set(prereqs).issubset(completed)

        path = hybrid.build_learning_path(
            student_profile=profile,
            completed_courses=completed,
            course_ratings={"CS101": 4.5, "CS102": 4.0, "CS104": 4.7, "CS105": 4.4},
            n_semesters=3,
            max_credits_per_semester=12,
        )
        assert len(path) >= 2
        assert all(sem["total_credits"] <= 12 for sem in path)
    finally:
        shutil.rmtree(tmp_dir)


def test_offline_evaluation_runs_cleanly():
    tmp_dir = tempfile.mkdtemp()
    try:
        c, s, e = generate_datasets(output_dir=tmp_dir, n_students=80, seed=42)
        rating_df, ranking_df = evaluate_all_models(c, s, e, k=5, test_ratio=0.25, seed=42)
        assert len(rating_df) == 3
        assert len(ranking_df) == 5
        assert (rating_df["RMSE"] > 0).all()
        assert (ranking_df["HitRate@5"] >= 0).all() and (ranking_df["HitRate@5"] <= 1).all()
    finally:
        shutil.rmtree(tmp_dir)
