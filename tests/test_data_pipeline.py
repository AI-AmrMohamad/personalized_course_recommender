"""Unit tests for data generation and preprocessing utilities."""

import tempfile
import shutil

from src.data_generator import generate_datasets
from src.preprocessing import (
    load_data,
    parse_prerequisites,
    build_user_item_matrix,
    build_transaction_basket,
    compute_dataset_summary,
)


def test_generate_and_load_datasets():
    tmp_dir = tempfile.mkdtemp()
    try:
        c, s, e = generate_datasets(output_dir=tmp_dir, n_students=60, seed=7)
        assert len(c) == 30
        assert len(s) == 60
        assert len(e) > 300

        c2, s2, e2 = load_data(data_dir=tmp_dir)
        assert len(c2) == 30
        assert len(s2) == 60
        assert not e2.duplicated(subset=["student_id", "course_id"]).any()
    finally:
        shutil.rmtree(tmp_dir)


def test_parse_prerequisites():
    assert parse_prerequisites("") == []
    assert parse_prerequisites("CS101") == ["CS101"]
    assert parse_prerequisites("CS102;CS105") == ["CS102", "CS105"]


def test_matrix_and_basket_builders():
    tmp_dir = tempfile.mkdtemp()
    try:
        c, s, e = generate_datasets(output_dir=tmp_dir, n_students=50, seed=42)
        ui = build_user_item_matrix(e, value_col="rating", all_courses=list(c["course_id"]))
        assert ui.shape == (50, 30)
        assert float(ui.min().min()) >= 1.0
        assert float(ui.max().max()) <= 5.0

        basket = build_transaction_basket(e, min_grade=65.0)
        assert basket.dtypes.eq(bool).all()
        assert len(basket) <= 50

        summary = compute_dataset_summary(c, s, e)
        assert summary["n_students"] == 50
        assert summary["n_courses"] == 30
        assert 0.0 < summary["sparsity_pct"] < 100.0
    finally:
        shutil.rmtree(tmp_dir)
