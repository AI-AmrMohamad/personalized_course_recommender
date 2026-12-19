"""
Synthetic University Dataset Generator (Raw Dirty Version for Data Mining Evaluation).

Generates 600 students, 30 courses across 5 tracks, and 6,000+ historical enrollments,
then intentionally injects realistic real-world data quality issues into the RAW CSVs
(`raw_courses.csv`, `raw_students.csv`, `raw_enrollments.csv`) so the cleaning &
preprocessing pipeline can be demonstrated and audited end-to-end:
  - Missing values (Nulls / NaNs) across behavioral, interest, grade, and rating columns
  - Exact duplicate rows + conflicting student-course retake duplicates
  - Out-of-range outliers (e.g., grades > 100 or < 0, ratings > 5, attendance > 1.0, negative study hours)
  - Inconsistent categorical casing & stray whitespace (e.g., " ai & ml ", "HANDS-ON")
"""

import os
import numpy as np
import pandas as pd


COURSES_CATALOG = [
    # Foundation / Core
    ("CS101", "Intro to Programming", "Core", 1, 3, "Beginner", "Hands-On", "programming;python;basics", ""),
    ("CS102", "Discrete Mathematics", "Core", 1, 3, "Intermediate", "Theoretical", "math;logic;foundations", ""),
    ("CS103", "Linear Algebra for CS", "Core", 1, 3, "Intermediate", "Theoretical", "math;matrices;ml-prep", ""),
    ("CS104", "Probability & Statistics", "Core", 1, 3, "Intermediate", "Analytical", "math;statistics;data", ""),
    ("CS105", "Data Structures", "Core", 2, 4, "Intermediate", "Hands-On", "algorithms;programming;core", "CS101"),
    ("CS106", "Database Systems", "Core", 2, 3, "Intermediate", "Project-Based", "sql;databases;data", "CS101"),
    ("CS107", "Algorithms Design", "Core", 2, 4, "Advanced", "Analytical", "algorithms;problem-solving;core", "CS102;CS105"),
    ("CS108", "Computer Networks", "Core", 2, 3, "Intermediate", "Theoretical", "networking;systems;security-prep", "CS101"),
    ("CS109", "Operating Systems", "Core", 2, 4, "Advanced", "Hands-On", "systems;linux;concurrency", "CS105"),
    ("CS110", "Software Engineering", "Core", 2, 3, "Intermediate", "Project-Based", "architecture;agile;testing", "CS105"),

    # Data Science & Data Mining Track
    ("DS201", "Data Wrangling & Visualization", "Data Science", 2, 3, "Beginner", "Hands-On", "data;visualization;python", "CS101;CS104"),
    ("DS202", "Data Mining", "Data Science", 3, 3, "Intermediate", "Analytical", "data-mining;patterns;clustering", "CS104;CS106"),
    ("DS203", "Big Data Analytics", "Data Science", 3, 3, "Advanced", "Hands-On", "spark;big-data;distributed", "CS106;DS202"),
    ("DS204", "Business Intelligence & Dashboards", "Data Science", 3, 3, "Beginner", "Project-Based", "bi;dashboards;analytics", "CS106;DS201"),
    ("DS205", "Time Series & Forecasting", "Data Science", 4, 3, "Advanced", "Analytical", "forecasting;statistics;finance", "CS104;DS202"),

    # AI & Machine Learning Track
    ("AI301", "Artificial Intelligence", "AI & ML", 3, 3, "Intermediate", "Analytical", "ai;search;reasoning", "CS105;CS102"),
    ("AI302", "Machine Learning", "AI & ML", 3, 4, "Advanced", "Analytical", "ml;scikit-learn;modeling", "CS103;CS104;CS105"),
    ("AI303", "Deep Learning", "AI & ML", 4, 4, "Advanced", "Hands-On", "neural-networks;pytorch;ai", "AI302"),
    ("AI304", "Natural Language Processing", "AI & ML", 4, 3, "Advanced", "Project-Based", "nlp;text-mining;llms", "AI302"),
    ("AI305", "Computer Vision", "AI & ML", 4, 3, "Advanced", "Hands-On", "vision;images;deep-learning", "AI302;CS103"),

    # Software & Web Engineering Track
    ("SE201", "Web Development Fundamentals", "Software Eng", 2, 3, "Beginner", "Project-Based", "web;html;javascript;frontend", "CS101"),
    ("SE202", "Full-Stack Web Engineering", "Software Eng", 3, 4, "Intermediate", "Project-Based", "web;backend;apis;react", "SE201;CS106"),
    ("SE203", "Mobile App Development", "Software Eng", 3, 3, "Intermediate", "Hands-On", "mobile;flutter;ui", "CS105;SE201"),
    ("SE204", "Cloud Computing & DevOps", "Software Eng", 4, 3, "Intermediate", "Hands-On", "cloud;docker;ci-cd;devops", "CS108;CS109;CS110"),
    ("SE205", "UI/UX Design Systems", "Software Eng", 3, 3, "Beginner", "Project-Based", "design;ux;prototyping", "SE201"),

    # Cybersecurity Track
    ("CY301", "Information Security Basics", "Cybersecurity", 3, 3, "Beginner", "Theoretical", "security;risk;compliance", "CS108"),
    ("CY302", "Applied Cryptography", "Cybersecurity", 3, 3, "Advanced", "Theoretical", "crypto;math;encryption", "CS102;CY301"),
    ("CY303", "Ethical Hacking & PenTesting", "Cybersecurity", 4, 3, "Advanced", "Hands-On", "pentesting;security;linux", "CS108;CS109;CY301"),
    ("CY304", "Network Defense & Forensics", "Cybersecurity", 4, 3, "Intermediate", "Analytical", "forensics;defense;networks", "CS108;CY301"),
    ("CY305", "Secure Software Development", "Cybersecurity", 4, 3, "Intermediate", "Project-Based", "appsec;coding;testing", "CS110;CY301"),
]

TRACKS = ["Data Science", "AI & ML", "Software Eng", "Cybersecurity"]
LEARNING_STYLES = ["Hands-On", "Analytical", "Project-Based", "Theoretical"]

TRACK_PATHWAYS = {
    "Data Science": ["CS101", "CS104", "CS106", "DS201", "DS202", "DS204", "DS203", "DS205", "AI302"],
    "AI & ML": ["CS101", "CS102", "CS103", "CS104", "CS105", "AI301", "AI302", "AI303", "AI304", "AI305", "DS202"],
    "Software Eng": ["CS101", "CS105", "CS106", "CS110", "SE201", "SE202", "SE203", "SE205", "SE204", "CS108"],
    "Cybersecurity": ["CS101", "CS102", "CS105", "CS108", "CS109", "CY301", "CY302", "CY303", "CY304", "CY305"],
}


def grade_to_letter_and_gpa(score: float):
    if score >= 93: return "A", 4.0
    if score >= 90: return "A-", 3.7
    if score >= 87: return "B+", 3.3
    if score >= 83: return "B", 3.0
    if score >= 80: return "B-", 2.7
    if score >= 77: return "C+", 2.3
    if score >= 73: return "C", 2.0
    if score >= 70: return "C-", 1.7
    if score >= 65: return "D+", 1.3
    if score >= 60: return "D", 1.0
    return "F", 0.0


def get_default_data_dir() -> str:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(project_root, "data")


def _inject_data_quality_issues(
    courses_df: pd.DataFrame,
    students_df: pd.DataFrame,
    enrollments_df: pd.DataFrame,
    rng: np.random.Generator,
):
    """
    Inject realistic nulls, exact/conflict duplicates, out-of-range outliers,
    and messy text formatting into the raw CSVs for the cleaning pipeline.
    """
    raw_courses = courses_df.copy()
    raw_students = students_df.copy()
    raw_enroll = enrollments_df.copy()

    # 1. Inject missing values (Nulls / NaNs) in raw_students (~5-7% per column)
    n_s = len(raw_students)
    for col, rate in [
        ("study_hours_per_week", 0.06),
        ("attendance_rate", 0.055),
        ("lms_engagement", 0.065),
        ("learning_style", 0.05),
        ("secondary_interest", 0.045),
        ("cumulative_gpa", 0.04),
    ]:
        null_idx = rng.choice(n_s, size=max(1, int(n_s * rate)), replace=False)
        raw_students.loc[null_idx, col] = np.nan

    # 2. Inject out-of-range outliers in raw_students (~2% per numeric column)
    bad_hrs = rng.choice(n_s, size=max(2, int(n_s * 0.02)), replace=False)
    raw_students.loc[bad_hrs[: len(bad_hrs) // 2], "study_hours_per_week"] = -4.5
    raw_students.loc[bad_hrs[len(bad_hrs) // 2 :], "study_hours_per_week"] = 85.0

    bad_att = rng.choice(n_s, size=max(2, int(n_s * 0.018)), replace=False)
    raw_students.loc[bad_att[: len(bad_att) // 2], "attendance_rate"] = 1.38
    raw_students.loc[bad_att[len(bad_att) // 2 :], "attendance_rate"] = -0.15

    bad_lms = rng.choice(n_s, size=max(2, int(n_s * 0.015)), replace=False)
    raw_students.loc[bad_lms, "lms_engagement"] = 1.45

    bad_gpa = rng.choice(n_s, size=max(2, int(n_s * 0.015)), replace=False)
    raw_students.loc[bad_gpa[: len(bad_gpa) // 2], "cumulative_gpa"] = 4.85
    raw_students.loc[bad_gpa[len(bad_gpa) // 2 :], "cumulative_gpa"] = -0.5

    # 3. Inject messy casing / trailing spaces in categorical columns
    messy_idx = rng.choice(n_s, size=max(4, int(n_s * 0.07)), replace=False)
    for idx in messy_idx:
        if pd.notna(raw_students.loc[idx, "primary_interest"]):
            val = str(raw_students.loc[idx, "primary_interest"])
            raw_students.loc[idx, "primary_interest"] = f"  {val.lower()} " if idx % 2 == 0 else f"{val.upper()}  "
        if pd.notna(raw_students.loc[idx, "learning_style"]):
            val = str(raw_students.loc[idx, "learning_style"])
            raw_students.loc[idx, "learning_style"] = f" {val.lower()} "

    # 4. Inject exact duplicate rows in raw_students (~3.5%)
    dup_s = raw_students.sample(n=max(2, int(n_s * 0.035)), random_state=int(rng.integers(1, 9999)))
    raw_students = pd.concat([raw_students, dup_s], ignore_index=True)

    # 5. Inject missing values in raw_enrollments (~4-5%)
    n_e = len(raw_enroll)
    for col, rate in [
        ("numeric_grade", 0.045),
        ("rating", 0.055),
        ("semester", 0.03),
        ("letter_grade", 0.035),
    ]:
        null_idx = rng.choice(n_e, size=max(1, int(n_e * rate)), replace=False)
        raw_enroll.loc[null_idx, col] = np.nan

    # 6. Inject impossible grade & rating outliers in raw_enrollments (~1.5%)
    bad_g = rng.choice(n_e, size=max(4, int(n_e * 0.015)), replace=False)
    raw_enroll.loc[bad_g[: len(bad_g) // 2], "numeric_grade"] = 118.5
    raw_enroll.loc[bad_g[len(bad_g) // 2 :], "numeric_grade"] = -12.0

    bad_r = rng.choice(n_e, size=max(4, int(n_e * 0.015)), replace=False)
    raw_enroll.loc[bad_r[: len(bad_r) // 2], "rating"] = 6.5
    raw_enroll.loc[bad_r[len(bad_r) // 2 :], "rating"] = 0.0

    # 7. Inject exact duplicates (~3%) AND conflicting retake duplicates (~2%) in raw_enrollments
    exact_dups = raw_enroll.sample(n=max(5, int(n_e * 0.03)), random_state=int(rng.integers(1, 9999)))
    retake_dups = raw_enroll.dropna(subset=["numeric_grade"]).sample(
        n=max(5, int(n_e * 0.02)), random_state=int(rng.integers(1, 9999))
    ).copy()
    retake_dups["numeric_grade"] = np.clip(retake_dups["numeric_grade"] - 9.0, 48.0, 95.0).round(1)
    raw_enroll = pd.concat([raw_enroll, exact_dups, retake_dups], ignore_index=True)

    # 8. Inject 2 duplicate rows and minor messy casing in raw_courses
    dup_c = raw_courses.iloc[[0, 4]].copy()
    raw_courses = pd.concat([raw_courses, dup_c], ignore_index=True)
    raw_courses.loc[2, "difficulty"] = " intermediate "
    raw_courses.loc[5, "track"] = " core "

    return raw_courses, raw_students, raw_enroll


def generate_raw_datasets(
    output_dir: str = None,
    n_students: int = 600,
    seed: int = 42,
    inject_dirty: bool = True,
):
    """
    Generate raw university CSV files (`raw_courses.csv`, `raw_students.csv`, `raw_enrollments.csv`)
    for `n_students` (default 600). When `inject_dirty=True`, realistic nulls, duplicates,
    outliers, and messy text formatting are injected so Step 1 (Cleaning) is genuine.
    """
    if output_dir is None:
        output_dir = get_default_data_dir()
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    courses_df = pd.DataFrame(
        COURSES_CATALOG,
        columns=[
            "course_id", "course_name", "track", "level", "credits",
            "difficulty", "teaching_style", "tags", "prerequisites",
        ],
    )
    course_lookup = courses_df.set_index("course_id").to_dict(orient="index")

    students_rows, enrollment_rows = [], []
    first_names = [
        "Omar", "Salma", "Youssef", "Nour", "Karim", "Mariam", "Ahmed", "Laila",
        "Tarek", "Hana", "Ziad", "Farah", "Mostafa", "Jana", "Hassan", "Dina",
        "Ali", "Rana", "Seif", "Maya", "Adam", "Yasmin", "Khaled", "Amina",
        "Fares", "Malak", "Eyad", "habiba", "Yassin", "Nadine",
    ]
    last_names = [
        "Hassan", "Ibrahim", "El-Sayed", "Mahmoud", "Mansour", "Nabil", "Fathy",
        "Adel", "Samir", "Tawfik", "Gamal", "Rashad", "Shaker", "Kamel", "Zaki",
        "Saeed", "Reda", "Hafez", "Fouad", "Lotfy",
    ]
    semesters = ["Fall 2024", "Spring 2025", "Fall 2025", "Spring 2026", "Fall 2026"]

    for i in range(1, n_students + 1):
        student_id = f"STU{i:03d}"
        name = f"{rng.choice(first_names).title()} {rng.choice(last_names)}"
        primary_track = rng.choice(TRACKS, p=[0.28, 0.30, 0.24, 0.18])
        secondary_track = rng.choice([t for t in TRACKS if t != primary_track])

        base_ability = np.clip(rng.normal(78, 9.5), 55, 97)
        study_hours = round(float(np.clip(rng.normal(14, 4.5), 4, 30)), 1)
        attendance_rate = round(float(np.clip(rng.normal(0.84, 0.10), 0.50, 1.0)), 2)
        lms_engagement = round(float(np.clip(rng.normal(0.75, 0.15), 0.25, 1.0)), 2)

        style_probs = {
            "Data Science": [0.35, 0.35, 0.20, 0.10],
            "AI & ML": [0.30, 0.40, 0.15, 0.15],
            "Software Eng": [0.35, 0.10, 0.45, 0.10],
            "Cybersecurity": [0.35, 0.25, 0.10, 0.30],
        }[primary_track]
        learning_style = rng.choice(LEARNING_STYLES, p=style_probs)

        n_courses = int(rng.integers(7, 16))
        taken = []
        for cid in TRACK_PATHWAYS[primary_track]:
            if len(taken) >= n_courses:
                break
            prob = 0.88 if course_lookup[cid]["level"] <= 2 else 0.72
            if rng.random() < prob:
                taken.append(cid)
        for cid in TRACK_PATHWAYS[secondary_track]:
            if len(taken) >= n_courses:
                break
            if cid not in taken and rng.random() < 0.40:
                taken.append(cid)
        all_cids = list(courses_df["course_id"])
        rng.shuffle(all_cids)
        for cid in all_cids:
            if len(taken) >= n_courses:
                break
            if cid not in taken:
                taken.append(cid)

        taken.sort(key=lambda c: (course_lookup[c]["level"], c))
        student_gpa_points, student_credits = [], []

        for idx, cid in enumerate(taken):
            cinfo = course_lookup[cid]
            semester = semesters[min(idx // 3, len(semesters) - 1)]
            diff_penalty = {"Beginner": 3.0, "Intermediate": 0.0, "Advanced": -4.0}[cinfo["difficulty"]]
            track_bonus = 4.0 if cinfo["track"] == primary_track else (1.5 if cinfo["track"] == secondary_track else 0.0)
            style_bonus = 3.0 if cinfo["teaching_style"] == learning_style else 0.0
            behavior_bonus = (
                (study_hours - 14.0) * 0.45
                + (attendance_rate - 0.80) * 12.0
                + (lms_engagement - 0.70) * 8.0
            )

            raw_grade = base_ability + diff_penalty + track_bonus + style_bonus + behavior_bonus + rng.normal(0, 4.5)
            numeric_grade = round(float(np.clip(raw_grade, 48, 100)), 1)
            letter_grade, gpa_pts = grade_to_letter_and_gpa(numeric_grade)

            raw_rating = (
                2.0 + (numeric_grade - 60) / 18.0
                + (0.55 if cinfo["track"] == primary_track else 0.0)
                + (0.35 if cinfo["teaching_style"] == learning_style else 0.0)
                + rng.normal(0, 0.35)
            )
            rating = round(float(np.clip(raw_rating, 1.0, 5.0)), 1)

            student_gpa_points.append(gpa_pts * cinfo["credits"])
            student_credits.append(cinfo["credits"])
            enrollment_rows.append(
                {
                    "student_id": student_id,
                    "course_id": cid,
                    "semester": semester,
                    "numeric_grade": numeric_grade,
                    "letter_grade": letter_grade,
                    "gpa_points": gpa_pts,
                    "rating": rating,
                    "completed": 1 if numeric_grade >= 60 else 0,
                }
            )

        cum_gpa = round(sum(student_gpa_points) / max(sum(student_credits), 1), 2)
        students_rows.append(
            {
                "student_id": student_id,
                "student_name": name,
                "year_level": min(4, max(1, (len(taken) // 4) + 1)),
                "primary_interest": primary_track,
                "secondary_interest": secondary_track,
                "learning_style": learning_style,
                "study_hours_per_week": study_hours,
                "attendance_rate": attendance_rate,
                "lms_engagement": lms_engagement,
                "cumulative_gpa": cum_gpa,
            }
        )

    students_df = pd.DataFrame(students_rows)
    enrollments_df = pd.DataFrame(enrollment_rows)

    if inject_dirty:
        raw_courses, raw_students, raw_enroll = _inject_data_quality_issues(
            courses_df, students_df, enrollments_df, rng
        )
    else:
        raw_courses, raw_students, raw_enroll = courses_df, students_df, enrollments_df

    raw_courses.to_csv(os.path.join(output_dir, "raw_courses.csv"), index=False)
    raw_students.to_csv(os.path.join(output_dir, "raw_students.csv"), index=False)
    raw_enroll.to_csv(os.path.join(output_dir, "raw_enrollments.csv"), index=False)

    return raw_courses, raw_students, raw_enroll


if __name__ == "__main__":
    rc, rs, re_df = generate_raw_datasets(n_students=600, seed=42, inject_dirty=True)
    print(f"Generated RAW dirty datasets: courses={rc.shape}, students={rs.shape}, enrollments={re_df.shape}")
    print(f"Raw Nulls -> students: {rs.isna().sum().sum()}, enrollments: {re_df.isna().sum().sum()}")
