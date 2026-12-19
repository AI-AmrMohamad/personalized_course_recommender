"""
Data Cleaning, Feature Engineering, Encoding, Scaling & Matrix Preprocessing Module.

Explicitly separates the Data Mining preparation lifecycle into two auditable phases:
  Phase 1 — `clean_datasets(...)`:
      Standardizes messy text casing/whitespace, drops exact & key-conflict duplicates,
      detects & treats out-of-range outliers, imputes missing values (median / mode / domain rules),
      and recalculates consistent derived fields (letter grade, GPA points, cumulative GPA).
      Returns cleaned DataFrames + a complete Before-vs-After `cleaning_report`.

  Phase 2 — `engineer_and_prepare_features(...)`:
      Creates domain features (`engagement_index`, `academic_standing`, per-student grade/pass stats),
      applies Ordinal Encoding (`difficulty`, `academic_standing`), One-Hot Encoding
      (`primary_interest`, `secondary_interest`, `learning_style`), and compares
      `StandardScaler` (Z-score) vs. `MinMaxScaler` ([0, 1]) on all numeric behavioral features.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder

from src.data_generator import (
    generate_raw_datasets,
    get_default_data_dir,
    grade_to_letter_and_gpa,
)


TRACK_CANONICAL = {
    "core": "Core",
    "data science": "Data Science",
    "ai & ml": "AI & ML",
    "software eng": "Software Eng",
    "cybersecurity": "Cybersecurity",
}

STYLE_CANONICAL = {
    "hands-on": "Hands-On",
    "analytical": "Analytical",
    "project-based": "Project-Based",
    "theoretical": "Theoretical",
}

DIFF_CANONICAL = {
    "beginner": "Beginner",
    "intermediate": "Intermediate",
    "advanced": "Advanced",
}


def _normalize_label(val, canonical_map: dict):
    if pd.isna(val):
        return np.nan
    key = str(val).strip().lower()
    if key == "" or key == "nan":
        return np.nan
    return canonical_map.get(key, str(val).strip())


def load_raw_data(data_dir: str = None, n_students: int = 600, seed: int = 42):
    """Load raw dirty CSVs (`raw_*.csv`), generating them if absent."""
    if data_dir is None:
        data_dir = get_default_data_dir()
    rc_path = os.path.join(data_dir, "raw_courses.csv")
    rs_path = os.path.join(data_dir, "raw_students.csv")
    re_path = os.path.join(data_dir, "raw_enrollments.csv")

    if not (os.path.exists(rc_path) and os.path.exists(rs_path) and os.path.exists(re_path)):
        return generate_raw_datasets(output_dir=data_dir, n_students=n_students, seed=seed, inject_dirty=True)

    return pd.read_csv(rc_path), pd.read_csv(rs_path), pd.read_csv(re_path)


def clean_datasets(
    raw_courses: pd.DataFrame,
    raw_students: pd.DataFrame,
    raw_enrollments: pd.DataFrame,
    save_dir: str = None,
):
    """
    STEP 1 — DATA CLEANING PIPELINE
    Cleans nulls, exact duplicates, conflicting retake duplicates, out-of-range outliers,
    and inconsistent string casing across all three raw tables.

    Returns:
      (courses_df, students_df, enrollments_df, cleaning_report_dict)
    """
    c = raw_courses.copy()
    s = raw_students.copy()
    e = raw_enrollments.copy()

    # Audit metrics BEFORE cleaning
    before_audit = {
        "courses_rows": len(c),
        "students_rows": len(s),
        "enrollments_rows": len(e),
        "students_nulls": int(s.isna().sum().sum()),
        "enrollments_nulls": int(e.isna().sum().sum()),
        "courses_exact_dups": int(c.duplicated().sum()),
        "students_exact_dups": int(s.duplicated().sum()),
        "enrollments_exact_dups": int(e.duplicated().sum()),
        "enrollments_key_dups": int(e.duplicated(subset=["student_id", "course_id"]).sum()),
        "students_outliers": int(
            ((s["study_hours_per_week"] < 0) | (s["study_hours_per_week"] > 40)).sum()
            + ((s["attendance_rate"] < 0) | (s["attendance_rate"] > 1.0)).sum()
            + ((s["lms_engagement"] < 0) | (s["lms_engagement"] > 1.0)).sum()
            + ((s["cumulative_gpa"] < 0) | (s["cumulative_gpa"] > 4.0)).sum()
        ),
        "enrollments_outliers": int(
            ((e["numeric_grade"] < 0) | (e["numeric_grade"] > 100)).sum()
            + ((e["rating"] < 1.0) | (e["rating"] > 5.0)).sum()
        ),
    }

    # --- 1A. Clean Courses ---
    c["course_id"] = c["course_id"].astype(str).str.strip()
    c["track"] = c["track"].apply(lambda x: _normalize_label(x, TRACK_CANONICAL)).fillna("Core")
    c["difficulty"] = c["difficulty"].apply(lambda x: _normalize_label(x, DIFF_CANONICAL)).fillna("Intermediate")
    c["teaching_style"] = c["teaching_style"].apply(lambda x: _normalize_label(x, STYLE_CANONICAL)).fillna("Hands-On")
    c["prerequisites"] = c["prerequisites"].fillna("").astype(str).str.strip()
    c["tags"] = c["tags"].fillna("").astype(str).str.strip()
    c = c.drop_duplicates(subset=["course_id"], keep="first").reset_index(drop=True)

    # --- 1B. Clean Students ---
    s["student_id"] = s["student_id"].astype(str).str.strip()
    s["primary_interest"] = s["primary_interest"].apply(lambda x: _normalize_label(x, TRACK_CANONICAL))
    s["secondary_interest"] = s["secondary_interest"].apply(lambda x: _normalize_label(x, TRACK_CANONICAL))
    s["learning_style"] = s["learning_style"].apply(lambda x: _normalize_label(x, STYLE_CANONICAL))

    # Drop exact & student_id duplicates (keep row with fewest nulls)
    s["_null_cnt"] = s.isna().sum(axis=1)
    s = s.sort_values(["student_id", "_null_cnt"]).drop_duplicates(subset=["student_id"], keep="first").drop(columns=["_null_cnt"]).reset_index(drop=True)

    # Detect impossible outliers -> set to NaN so median imputation replaces them cleanly
    s.loc[(s["study_hours_per_week"] < 1.0) | (s["study_hours_per_week"] > 40.0), "study_hours_per_week"] = np.nan
    s.loc[(s["attendance_rate"] < 0.0) | (s["attendance_rate"] > 1.0), "attendance_rate"] = np.nan
    s.loc[(s["lms_engagement"] < 0.0) | (s["lms_engagement"] > 1.0), "lms_engagement"] = np.nan
    s.loc[(s["cumulative_gpa"] < 0.0) | (s["cumulative_gpa"] > 4.0), "cumulative_gpa"] = np.nan

    # Impute numeric columns with median; categorical columns with mode
    for num_col, dec in [("study_hours_per_week", 1), ("attendance_rate", 2), ("lms_engagement", 2), ("cumulative_gpa", 2)]:
        med = float(s[num_col].median())
        s[num_col] = s[num_col].fillna(med).round(dec)

    s["primary_interest"] = s["primary_interest"].fillna(s["primary_interest"].mode().iloc[0])
    sec_mode = s["secondary_interest"].mode().iloc[0]
    s["secondary_interest"] = s["secondary_interest"].fillna(sec_mode)
    # Ensure secondary_interest differs from primary_interest
    same_mask = s["secondary_interest"] == s["primary_interest"]
    if same_mask.any():
        s.loc[same_mask, "secondary_interest"] = s.loc[same_mask, "primary_interest"].map(
            lambda t: "Data Science" if t != "Data Science" else "AI & ML"
        )
    s["learning_style"] = s["learning_style"].fillna(s["learning_style"].mode().iloc[0])

    # --- 1C. Clean Enrollments ---
    e["student_id"] = e["student_id"].astype(str).str.strip()
    e["course_id"] = e["course_id"].astype(str).str.strip()

    # Keep only valid student_id and course_id references
    e = e[e["student_id"].isin(set(s["student_id"])) & e["course_id"].isin(set(c["course_id"]))].copy()

    # Replace out-of-range outliers with NaN before deduplication & imputation
    e.loc[(e["numeric_grade"] < 0.0) | (e["numeric_grade"] > 100.0), "numeric_grade"] = np.nan
    e.loc[(e["rating"] < 1.0) | (e["rating"] > 5.0), "rating"] = np.nan

    # Drop exact duplicates first, then resolve retake conflicts keeping highest valid numeric_grade
    e = e.drop_duplicates().copy()
    e = (
        e.sort_values(["numeric_grade", "rating"], ascending=[False, False], na_position="last")
        .drop_duplicates(subset=["student_id", "course_id"], keep="first")
        .reset_index(drop=True)
    )

    # Group-wise imputation: fill missing numeric_grade with course median (fallback global median)
    course_grade_med = e.groupby("course_id")["numeric_grade"].transform("median")
    e["numeric_grade"] = e["numeric_grade"].fillna(course_grade_med).fillna(float(e["numeric_grade"].median())).round(1)

    # Impute missing rating with course median (fallback global median)
    course_rate_med = e.groupby("course_id")["rating"].transform("median")
    e["rating"] = e["rating"].fillna(course_rate_med).fillna(float(e["rating"].median())).round(1)

    # Impute missing semester with mode
    e["semester"] = e["semester"].fillna(e["semester"].mode().iloc[0]).astype(str).str.strip()

    # Recompute letter_grade, gpa_points, and completed strictly from cleaned numeric_grade for 100% consistency
    lg_gpa = e["numeric_grade"].apply(grade_to_letter_and_gpa)
    e["letter_grade"] = [x[0] for x in lg_gpa]
    e["gpa_points"] = [x[1] for x in lg_gpa]
    e["completed"] = (e["numeric_grade"] >= 60.0).astype(int)

    # Recalculate student cumulative_gpa consistently from cleaned enrollments + course credits
    e_cred = e.merge(c[["course_id", "credits"]], on="course_id", how="left")
    e_cred["weighted_pts"] = e_cred["gpa_points"] * e_cred["credits"]
    gpa_calc = (
        e_cred.groupby("student_id")
        .agg(pts=("weighted_pts", "sum"), cr=("credits", "sum"))
    )
    gpa_map = (gpa_calc["pts"] / gpa_calc["cr"].clip(lower=1)).round(2).to_dict()
    s["cumulative_gpa"] = s["student_id"].map(gpa_map).fillna(s["cumulative_gpa"]).round(2)

    # Audit metrics AFTER cleaning
    after_audit = {
        "courses_rows": len(c),
        "students_rows": len(s),
        "enrollments_rows": len(e),
        "students_nulls": int(s.isna().sum().sum()),
        "enrollments_nulls": int(e.isna().sum().sum()),
        "courses_exact_dups": int(c.duplicated().sum()),
        "students_exact_dups": int(s.duplicated().sum()),
        "enrollments_exact_dups": int(e.duplicated().sum()),
        "enrollments_key_dups": int(e.duplicated(subset=["student_id", "course_id"]).sum()),
        "students_outliers": int(
            ((s["study_hours_per_week"] < 1.0) | (s["study_hours_per_week"] > 40.0)).sum()
            + ((s["attendance_rate"] < 0.0) | (s["attendance_rate"] > 1.0)).sum()
            + ((s["lms_engagement"] < 0.0) | (s["lms_engagement"] > 1.0)).sum()
            + ((s["cumulative_gpa"] < 0.0) | (s["cumulative_gpa"] > 4.0)).sum()
        ),
        "enrollments_outliers": int(
            ((e["numeric_grade"] < 0.0) | (e["numeric_grade"] > 100.0)).sum()
            + ((e["rating"] < 1.0) | (e["rating"] > 5.0)).sum()
        ),
    }

    cleaning_report = {
        "before": before_audit,
        "after": after_audit,
        "summary_table": pd.DataFrame([
            {"Check": "Course Rows", "Before Cleaning": before_audit["courses_rows"], "After Cleaning": after_audit["courses_rows"]},
            {"Check": "Student Rows", "Before Cleaning": before_audit["students_rows"], "After Cleaning": after_audit["students_rows"]},
            {"Check": "Enrollment Rows", "Before Cleaning": before_audit["enrollments_rows"], "After Cleaning": after_audit["enrollments_rows"]},
            {"Check": "Missing Values (Students)", "Before Cleaning": before_audit["students_nulls"], "After Cleaning": after_audit["students_nulls"]},
            {"Check": "Missing Values (Enrollments)", "Before Cleaning": before_audit["enrollments_nulls"], "After Cleaning": after_audit["enrollments_nulls"]},
            {"Check": "Exact Duplicates (All Tables)", "Before Cleaning": before_audit["courses_exact_dups"] + before_audit["students_exact_dups"] + before_audit["enrollments_exact_dups"], "After Cleaning": 0},
            {"Check": "Conflicting Retake Duplicates", "Before Cleaning": before_audit["enrollments_key_dups"], "After Cleaning": after_audit["enrollments_key_dups"]},
            {"Check": "Invalid Outliers (Students)", "Before Cleaning": before_audit["students_outliers"], "After Cleaning": after_audit["students_outliers"]},
            {"Check": "Invalid Outliers (Enrollments)", "Before Cleaning": before_audit["enrollments_outliers"], "After Cleaning": after_audit["enrollments_outliers"]},
        ]),
    }

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        c.to_csv(os.path.join(save_dir, "courses.csv"), index=False)
        s.to_csv(os.path.join(save_dir, "students.csv"), index=False)
        e.to_csv(os.path.join(save_dir, "enrollments.csv"), index=False)

    return c, s, e, cleaning_report


def engineer_and_prepare_features(
    courses_df: pd.DataFrame,
    students_df: pd.DataFrame,
    enrollments_df: pd.DataFrame,
    save_dir: str = None,
) -> dict:
    """
    STEP 2 — FEATURE ENGINEERING, ENCODING & SCALING PIPELINE
    Builds engineered student & course features, encodes categorical variables
    (One-Hot + Ordinal), and applies both StandardScaler and MinMaxScaler.
    """
    stu = students_df.copy()
    crs = courses_df.copy()
    enr = enrollments_df.copy()

    # 2A. Domain Feature Engineering (Student-Level Behavioral & Academic Aggregations)
    enr_agg = (
        enr.groupby("student_id", as_index=False)
        .agg(
            courses_taken=("course_id", "count"),
            avg_course_grade=("numeric_grade", "mean"),
            grade_std=("numeric_grade", "std"),
            pass_rate=("completed", "mean"),
            avg_rating_given=("rating", "mean"),
        )
    )
    enr_agg["grade_std"] = enr_agg["grade_std"].fillna(0.0).round(2)
    enr_agg["avg_course_grade"] = enr_agg["avg_course_grade"].round(2)
    enr_agg["pass_rate"] = enr_agg["pass_rate"].round(3)
    enr_agg["avg_rating_given"] = enr_agg["avg_rating_given"].round(2)

    stu = stu.merge(enr_agg, on="student_id", how="left")
    stu["courses_taken"] = stu["courses_taken"].fillna(0).astype(int)
    stu["avg_course_grade"] = stu["avg_course_grade"].fillna(stu["avg_course_grade"].median())
    stu["grade_std"] = stu["grade_std"].fillna(0.0)
    stu["pass_rate"] = stu["pass_rate"].fillna(1.0)
    stu["avg_rating_given"] = stu["avg_rating_given"].fillna(3.5)

    # Composite behavioral engagement index (0..100)
    stu["engagement_index"] = (
        0.35 * (stu["study_hours_per_week"] / 30.0)
        + 0.35 * stu["attendance_rate"]
        + 0.30 * stu["lms_engagement"]
    ).clip(0, 1).mul(100.0).round(2)

    # Categorical binning: academic_standing (ordered)
    stu["academic_standing"] = pd.cut(
        stu["cumulative_gpa"],
        bins=[-0.01, 2.0, 2.75, 3.4, 4.01],
        labels=["At-Risk", "Average", "Good", "Dean's List"],
    ).astype(str)

    # 2B. Course-Level Engineered Features
    crs_agg = (
        enr.groupby("course_id", as_index=False)
        .agg(
            historical_enrollments=("student_id", "count"),
            historical_avg_grade=("numeric_grade", "mean"),
            historical_pass_rate=("completed", "mean"),
            historical_avg_rating=("rating", "mean"),
        )
    )
    crs = crs.merge(crs_agg, on="course_id", how="left")
    crs["prereq_count"] = crs["prerequisites"].apply(lambda p: len(parse_prerequisites(p)))

    # 2C. Ordinal Encoding (ordered categories)
    ord_diff = OrdinalEncoder(categories=[["Beginner", "Intermediate", "Advanced"]])
    crs["difficulty_encoded"] = ord_diff.fit_transform(crs[["difficulty"]]).astype(int)

    ord_standing = OrdinalEncoder(categories=[["At-Risk", "Average", "Good", "Dean's List"]])
    stu["standing_encoded"] = ord_standing.fit_transform(stu[["academic_standing"]]).astype(int)

    # 2D. One-Hot Encoding (nominal categories)
    ohe_cols = ["primary_interest", "secondary_interest", "learning_style"]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ohe_mat = ohe.fit_transform(stu[ohe_cols])
    ohe_names = list(ohe.get_feature_names_out(ohe_cols))
    stu_ohe_df = pd.DataFrame(ohe_mat, columns=ohe_names, index=stu.index)

    # 2E. Feature Scaling: StandardScaler (Z-score) & MinMaxScaler ([0, 1])
    num_features = [
        "year_level",
        "study_hours_per_week",
        "attendance_rate",
        "lms_engagement",
        "cumulative_gpa",
        "courses_taken",
        "avg_course_grade",
        "grade_std",
        "pass_rate",
        "avg_rating_given",
        "engagement_index",
        "standing_encoded",
    ]
    std_scaler = StandardScaler()
    mm_scaler = MinMaxScaler()

    X_std_num = pd.DataFrame(
        std_scaler.fit_transform(stu[num_features]),
        columns=num_features,
        index=stu.index,
    )
    X_mm_num = pd.DataFrame(
        mm_scaler.fit_transform(stu[num_features]),
        columns=num_features,
        index=stu.index,
    )

    # Combined model-ready student feature matrix (StandardScaled numerics + One-Hot categoricals)
    X_student_prepared = pd.concat([X_std_num, stu_ohe_df], axis=1)
    X_student_prepared.index = stu["student_id"]

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        stu.to_csv(os.path.join(save_dir, "students_engineered.csv"), index=False)
        X_student_prepared.reset_index().to_csv(os.path.join(save_dir, "students_scaled_encoded.csv"), index=False)

    return {
        "students_engineered": stu,
        "courses_engineered": crs,
        "numeric_feature_names": num_features,
        "ohe_feature_names": ohe_names,
        "X_raw_num": stu[num_features].copy(),
        "X_std_num": X_std_num,
        "X_mm_num": X_mm_num,
        "X_student_prepared": X_student_prepared,
        "std_scaler": std_scaler,
        "mm_scaler": mm_scaler,
        "ohe_encoder": ohe,
    }


def load_full_pipeline_data(data_dir: str = None, n_students: int = 600, seed: int = 42) -> dict:
    """
    Convenience loader returning raw data, cleaned data, cleaning audit report,
    and engineered/encoded/scaled feature artifacts in one call.
    """
    if data_dir is None:
        data_dir = get_default_data_dir()
    raw_c, raw_s, raw_e = load_raw_data(data_dir=data_dir, n_students=n_students, seed=seed)
    c, s, e, report = clean_datasets(raw_c, raw_s, raw_e, save_dir=data_dir)
    prep = engineer_and_prepare_features(c, s, e, save_dir=data_dir)
    return {
        "raw_courses": raw_c,
        "raw_students": raw_s,
        "raw_enrollments": raw_e,
        "courses": c,
        "students": s,
        "enrollments": e,
        "cleaning_report": report,
        "prepared": prep,
    }


def parse_prerequisites(prereq_str: str) -> list:
    if not prereq_str or pd.isna(prereq_str):
        return []
    return [p.strip() for p in str(prereq_str).split(";") if p.strip()]


def build_user_item_matrix(
    enrollments_df: pd.DataFrame,
    value_col: str = "rating",
    all_courses: list = None,
) -> pd.DataFrame:
    df = enrollments_df.copy()
    if value_col == "composite_score":
        grade_scaled = 1.0 + 4.0 * np.clip((df["numeric_grade"] - 50.0) / 50.0, 0.0, 1.0)
        df["composite_score"] = 0.55 * df["rating"] + 0.45 * grade_scaled

    matrix = df.pivot_table(index="student_id", columns="course_id", values=value_col, aggfunc="mean")
    if all_courses is not None:
        matrix = matrix.reindex(columns=all_courses)
    return matrix


def build_transaction_basket(enrollments_df: pd.DataFrame, min_grade: float = 65.0) -> pd.DataFrame:
    filtered = enrollments_df[enrollments_df["numeric_grade"] >= min_grade]
    if filtered.empty:
        filtered = enrollments_df
    basket = filtered.groupby(["student_id", "course_id"])["completed"].count().unstack(fill_value=0)
    return basket > 0


def compute_dataset_summary(courses_df: pd.DataFrame, students_df: pd.DataFrame, enrollments_df: pd.DataFrame) -> dict:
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
