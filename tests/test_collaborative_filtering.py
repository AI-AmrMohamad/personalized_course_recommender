"""Unit tests for User-Based CF, Item-Based CF, and SVD Matrix Factorization."""

import tempfile
import shutil

from src.data_generator import generate_datasets
from src.preprocessing import build_user_item_matrix
from src.collaborative_filtering import UserBasedCF, ItemBasedCF, SVDRecommender


def test_all_cf_models_fit_predict_and_cold_start():
    tmp_dir = tempfile.mkdtemp()
    try:
        c, _, e = generate_datasets(output_dir=tmp_dir, n_students=100, seed=42)
        ui = build_user_item_matrix(e, value_col="rating", all_courses=list(c["course_id"]))

        for model in (UserBasedCF(k_neighbors=15), ItemBasedCF(k_neighbors=8), SVDRecommender(n_factors=6)):
            model.fit(ui)
            preds_existing = model.predict_for_student("STU001")
            assert len(preds_existing) == 30
            assert float(preds_existing.min()) >= 1.0 and float(preds_existing.max()) <= 5.0

            recs_existing = model.recommend(student_id="STU001", top_k=5)
            taken = set(ui.loc["STU001"].dropna().index)
            assert len(recs_existing) == 5
            assert set(recs_existing.index).isdisjoint(taken)

            new_ratings = {"CS101": 4.5, "CS104": 4.8, "CS105": 4.2}
            recs_new = model.recommend(course_ratings=new_ratings, top_k=5)
            assert len(recs_new) == 5
            assert set(recs_new.index).isdisjoint(set(new_ratings.keys()))
    finally:
        shutil.rmtree(tmp_dir)
