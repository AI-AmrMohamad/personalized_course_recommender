"""
Data Loading, Cleaning, and Matrix Preprocessing Utilities.
"""

import os
import numpy as np
import pandas as pd

from src.data_generator import generate_datasets, get_default_data_dir


def load_data(data_dir: str = None):
    """
    Load courses, students, and enrollments DataFrames.
    Automatically generates the synthetic dataset if CSV files do not exist yet.
    """
    if data_dir is None:
        data_dir = get_default_data_dir()

    courses_path = os.path.join(data_dir, "courses.csv")
    students_path = os.path.join(data_dir, "students.csv")
    enrollments_path = os.path.join(data_dir, "enrollments.csv")

    if not (os.path.exists(courses_path) and os.path.exists(students_path) and os.path.exists(enrollments_path)):
        return generate_datasets(output_dir=data_dir)

    courses_df = pd.read_csv(courses_path)
    students_df = pd.read_csv(students_path)
    enrollments_df = pd.read_csv(enrollments_path)

    # Clean optional text columns
    courses_df["prerequisites"] = courses_df["prerequisites"].fillna("").astype(str)
    courses_df["tags"] = courses_df["tags"].fillna("").astype(str)

    # Deduplicate student-course pairs keeping the highest grade
    enrollments_df = (
        enrollments_df.sort_values("numeric_grade", ascending=False)
        .drop_duplicates(subset=["student_id", "course_id"], keep="first")
        .reset_index(drop=True)
    )

    return courses_df, students_df, enrollments_df


def parse_prerequisites(prereq_str: str) -> list:
    """Convert semicolon-delimited prerequisite string into a list of course IDs."""
    if not prereq_str or pd.isna(prereq_str):
        return []
    return [p.strip() for p in str(prereq_str).split(";") if p.strip()]


def build_user_item_matrix(
    enrollments_df: pd.DataFrame,
    value_col: str = "rating",
    all_courses: list = None,
) -> pd.DataFrame:
    """
    Create a Student x Course interaction matrix for Collaborative Filtering.
    Supports 'rating' (1-5) or 'composite_score' (weighted rating + scaled grade).
    """
    df = enrollments_df.copy()
    if value_col == "composite_score":
        grade_scaled = 1.0 + 4.0 * np.clip((df["numeric_grade"] - 50.0) / 50.0, 0.0, 1.0)
        df["composite_score"] = 0.55 * df["rating"] + 0.45 * grade_scaled

    matrix = df.pivot_table(
        index="student_id",
        columns="course_id",
        values=value_col,
        aggfunc="mean",
    )

    if all_courses is not None:
        matrix = matrix.reindex(columns=all_courses)
    return matrix


def build_transaction_basket(
    enrollments_df: pd.DataFrame,
    min_grade: float = 65.0,
) -> pd.DataFrame:
    """
    Build a Boolean Student x Course basket matrix for Association Rule Mining.
    Only includes courses completed with numeric_grade >= min_grade.
    """
    filtered = enrollments_df[enrollments_df["numeric_grade"] >= min_grade]
    if filtered.empty:
        filtered = enrollments_df
    basket = (
        filtered.groupby(["student_id", "course_id"])["completed"]
        .count()
        .unstack(fill_value=0)
    )
    return basket > 0


def compute_dataset_summary(
    courses_df: pd.DataFrame,
    students_df: pd.DataFrame,
    enrollments_df: pd.DataFrame,
) -> dict:
    """Compute high-level dataset statistics for EDA and reporting."""
    n_students = students_df["student_id"].nunique()
    n_courses = courses_df["course_id"].nunique()
    n_enrollments = len(enrollments_df)
    sparsity = 1.0 - (n_enrollments / max(n_students * n_courses, 1))

    return {
        "n_students": n_students,
        "n_courses": n_courses,
        "n_enrollments": n_enrollments,
        "avg_courses_per_student": round(n_enrollments / max(n_students, 1), 2),
        "avg_gpa": round(float(students_df["cumulative_gpa"].mean()), 2),
        "avg_grade": round(float(enrollments_df["numeric_grade"].mean()), 1),
        "avg_rating": round(float(enrollments_df["rating"].mean()), 2),
        "sparsity_pct": round(sparsity * 100.0, 2),
    }
