"""Unit tests for raw dirty generation, Step 1 cleaning, and Step 2 feature engineering/scaling/encoding."""

import tempfile
import shutil
import numpy as np

from src.data_generator import generate_raw_datasets
from src.preprocessing import (
    clean_datasets,
    engineer_and_prepare_features,
    parse_prerequisites,
    build_user_item_matrix,
    build_transaction_basket,
    compute_dataset_summary,
)


def test_raw_generation_has_intentional_issues_and_cleaning_fixes_all():
    tmp_dir = tempfile.mkdtemp()
    try:
        rc, rs, re_df = generate_raw_datasets(output_dir=tmp_dir, n_students=120, seed=42, inject_dirty=True)
        # Confirm raw data is genuinely dirty BEFORE cleaning
        assert rs.isna().sum().sum() > 0
        assert re_df.isna().sum().sum() > 0
        assert rs.duplicated().sum() > 0
        assert re_df.duplicated(subset=["student_id", "course_id"]).sum() > 0
        assert (re_df["numeric_grade"] > 100).any() or (re_df["numeric_grade"] < 0).any()

        # Step 1: Clean
        c, s, e, report = clean_datasets(rc, rs, re_df, save_dir=tmp_dir)
        assert len(c) == 30
        assert len(s) == 120
        assert s.isna().sum().sum() == 0
        assert e.isna().sum().sum() == 0
        assert s.duplicated(subset=["student_id"]).sum() == 0
        assert e.duplicated(subset=["student_id", "course_id"]).sum() == 0
        assert e["numeric_grade"].between(0, 100).all()
        assert e["rating"].between(1.0, 5.0).all()
        assert s["attendance_rate"].between(0.0, 1.0).all()
        assert report["after"]["students_nulls"] == 0
        assert report["after"]["enrollments_outliers"] == 0
    finally:
        shutil.rmtree(tmp_dir)


def test_feature_engineering_encoding_and_scaling():
    tmp_dir = tempfile.mkdtemp()
    try:
        rc, rs, re_df = generate_raw_datasets(output_dir=tmp_dir, n_students=100, seed=7, inject_dirty=True)
        c, s, e, _ = clean_datasets(rc, rs, re_df, save_dir=tmp_dir)
        prep = engineer_and_prepare_features(c, s, e, save_dir=tmp_dir)

        assert "engagement_index" in prep["students_engineered"].columns
        assert "academic_standing" in prep["students_engineered"].columns
        assert "difficulty_encoded" in prep["courses_engineered"].columns

        # StandardScaler yields ~0 mean and ~1 std
        means = prep["X_std_num"].mean(axis=0).abs()
        assert (means < 1e-6).all()

        # MinMaxScaler stays strictly in [0, 1]
        assert float(prep["X_mm_num"].min().min()) >= -1e-9
        assert float(prep["X_mm_num"].max().max()) <= 1.0 + 1e-9

        # Prepared matrix has no NaNs
        assert prep["X_student_prepared"].isna().sum().sum() == 0
    finally:
        shutil.rmtree(tmp_dir)


def test_parse_prereqs_and_matrices():
    tmp_dir = tempfile.mkdtemp()
    try:
        assert parse_prerequisites("") == []
        assert parse_prerequisites("CS102;CS105") == ["CS102", "CS105"]
        rc, rs, re_df = generate_raw_datasets(output_dir=tmp_dir, n_students=60, seed=42, inject_dirty=True)
        c, s, e, _ = clean_datasets(rc, rs, re_df)
        ui = build_user_item_matrix(e, all_courses=list(c["course_id"]))
        basket = build_transaction_basket(e, min_grade=65.0)
        summary = compute_dataset_summary(c, s, e)
        assert ui.shape == (60, 30)
        assert basket.dtypes.eq(bool).all()
        assert summary["n_students"] == 60
    finally:
        shutil.rmtree(tmp_dir)
