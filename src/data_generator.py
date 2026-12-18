"""
Synthetic University Dataset Generator for Personalized Course Recommendation.

Generates three relational CSV files in `data/`:
  - courses.csv: 30 university courses across 5 tracks with prerequisites, credits, and tags.
  - students.csv: 300 student profiles with interests, learning styles, study habits, and GPAs.
  - enrollments.csv: Historical student-course grades, ratings, and completion flags.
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


def generate_datasets(output_dir: str = None, n_students: int = 300, seed: int = 42):
    """Generate and save courses.csv, students.csv, and enrollments.csv."""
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
    ]
    last_names = [
        "Hassan", "Ibrahim", "El-Sayed", "Mahmoud", "Mansour", "Nabil", "Fathy",
        "Adel", "Samir", "Tawfik", "Gamal", "Rashad", "Shaker", "Kamel", "Zaki",
    ]
    semesters = ["Fall 2024", "Spring 2025", "Fall 2025", "Spring 2026", "Fall 2026"]

    for i in range(1, n_students + 1):
        student_id = f"STU{i:03d}"
        name = f"{rng.choice(first_names)} {rng.choice(last_names)}"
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

    courses_df.to_csv(os.path.join(output_dir, "courses.csv"), index=False)
    students_df.to_csv(os.path.join(output_dir, "students.csv"), index=False)
    enrollments_df.to_csv(os.path.join(output_dir, "enrollments.csv"), index=False)

    return courses_df, students_df, enrollments_df


if __name__ == "__main__":
    c, s, e = generate_datasets()
    print(f"Generated {len(c)} courses, {len(s)} students, {len(e)} enrollments.")
