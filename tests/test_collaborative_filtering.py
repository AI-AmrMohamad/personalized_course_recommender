"""Unit tests for User-Based CF, Item-Based CF, and SVD Matrix Factorization."""

import tempfile
import shutil

from src.data_generator import generate_raw_datasets
from src.preprocessing import clean_datasets, build_user_item_matrix
from src.collaborative_filtering import UserBasedCF, ItemBasedCF, SVDRecommender


def test_all_cf_models_fit_predict_and_cold_start():
    tmp_dir = tempfile.mkdtemp()
    try:
        rc, rs, re_df = generate_raw_datasets(output_dir=tmp_dir, n_students=120, seed=42, inject_dirty=True)
        c, _, e, _ = clean_datasets(rc, rs, re_df)
        ui = build_user_item_matrix(e, value_col="rating", all_courses=list(c["course_id"]))

        for model in (UserBasedCF(k_neighbors=15), ItemBasedCF(k_neighbors=8), SVDRecommender(n_factors=6)):
            model.fit(ui)
            preds = model.predict_for_student("STU001")
            assert len(preds) == 30
            assert float(preds.min()) >= 1.0 and float(preds.max()) <= 5.0

            recs_new = model.recommend(course_ratings={"CS101": 4.5, "CS104": 4.8, "CS105": 4.2}, top_k=5)
            assert len(recs_new) == 5
    finally:
        shutil.rmtree(tmp_dir)
