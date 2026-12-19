"""
Hybrid Personalized Course Recommender, Multi-Semester Learning Path Planner,
and Offline Evaluation Suite — strictly using Project 2 algorithms:
  - Association Rule Mining (Apriori & FP-Growth)
  - Collaborative Filtering (User-Based CF, Item-Based CF, SVD Matrix Factorization)
  - Student Profile & Prepared Behavioral Fit (interests, learning style, GPA, engagement_index)
"""

import numpy as np
import pandas as pd

from src.preprocessing import (
    parse_prerequisites,
    build_user_item_matrix,
    build_transaction_basket,
)
from src.association_mining import (
    mine_association_rules,
    recommend_from_association_rules,
)
from src.collaborative_filtering import UserBasedCF, ItemBasedCF, SVDRecommender


class HybridCourseRecommender:
    """
    Combines Collaborative Filtering (SVD / User-CF / Item-CF) +
    Association Rule Mining (FP-Growth / Apriori) +
    Prepared Student Profile Fit (interests, learning style, GPA, engagement_index).
    """

    def __init__(
        self,
        courses_df: pd.DataFrame,
        cf_model,
        rules_df: pd.DataFrame,
        w_cf: float = 0.45,
        w_rules: float = 0.25,
        w_profile: float = 0.30,
    ):
        self.courses_df = courses_df.copy()
        self.course_lookup = self.courses_df.set_index("course_id").to_dict(orient="index")
        self.cf_model = cf_model
        self.rules_df = rules_df
        self.w_cf = w_cf
        self.w_rules = w_rules
        self.w_profile = w_profile

    def _compute_profile_fit(self, course_info: dict, student_profile: dict) -> tuple:
        score, reasons = 0.0, []
        primary = student_profile.get("primary_interest", "")
        secondary = student_profile.get("secondary_interest", "")
        style = student_profile.get("learning_style", "")
        gpa = float(student_profile.get("cumulative_gpa", 3.0))
        study_hours = float(student_profile.get("study_hours_per_week", 14.0))
        att = float(student_profile.get("attendance_rate", 0.85))
        lms = float(student_profile.get("lms_engagement", 0.75))

        # Use engineered engagement_index (0..100) if provided, else compute from behavior inputs
        engagement_idx = float(
            student_profile.get(
                "engagement_index",
                min(1.0, max(0.0, 0.35 * (study_hours / 30.0) + 0.35 * att + 0.30 * lms)) * 100.0,
            )
        )

        # 1. Track / Interest match (up to 0.50)
        if course_info["track"] == primary:
            score += 0.50
            reasons.append(f"Matches your primary interest ({primary})")
        elif course_info["track"] == secondary:
            score += 0.32
            reasons.append(f"Aligns with your secondary interest ({secondary})")
        elif course_info["track"] == "Core":
            score += 0.25
            reasons.append("Essential core foundation course")

        # 2. Learning style match (up to 0.25)
        if course_info["teaching_style"] == style:
            score += 0.25
            reasons.append(f"Fits your {style} learning style")
        else:
            score += 0.08

        # 3. Difficulty readiness using GPA & engineered engagement_index (up to 0.25)
        diff = course_info["difficulty"]
        if diff == "Advanced":
            if gpa >= 3.1 or engagement_idx >= 70.0:
                score += 0.25
                reasons.append("Well-matched to your GPA & engagement index")
            elif gpa >= 2.5:
                score += 0.15
            else:
                score += 0.05
        elif diff == "Intermediate":
            score += 0.22
        else:
            score += 0.24 if gpa < 3.0 else 0.18

        return min(score, 1.0), reasons

    def _check_prereqs(self, course_id: str, completed_courses: set):
        prereqs = parse_prerequisites(self.course_lookup[course_id].get("prerequisites", ""))
        missing = [p for p in prereqs if p not in completed_courses]
        return len(missing) == 0, missing

    def recommend(
        self,
        student_profile: dict,
        completed_courses: set,
        student_id: str = None,
        course_ratings: dict = None,
        top_k: int = 8,
        enforce_prereqs: bool = True,
        mode: str = "hybrid",
    ) -> pd.DataFrame:
        completed = set(completed_courses or [])
        cf_preds = (
            self.cf_model.predict_for_student(student_id)
            if student_id is not None and course_ratings is None
            else self.cf_model.predict_for_new_profile(course_ratings or {})
        )
        rule_recs = recommend_from_association_rules(completed, self.rules_df, top_k=len(self.courses_df))
        rule_map = {r["course_id"]: r for r in rule_recs}
        max_rule_score = max((r["score"] for r in rule_recs), default=1.0)

        rows = []
        for cid, cinfo in self.course_lookup.items():
            if cid in completed:
                continue

            prereq_met, missing_prereqs = self._check_prereqs(cid, completed)
            if enforce_prereqs and not prereq_met:
                continue

            pred_rating = float(cf_preds.get(cid, 3.2))
            cf_norm = float(np.clip((pred_rating - 1.0) / 4.0, 0.0, 1.0))

            r_info = rule_map.get(cid)
            rule_norm = (r_info["score"] / max_rule_score) if r_info else 0.0
            profile_norm, reasons = self._compute_profile_fit(cinfo, student_profile)

            if mode == "cf_only":
                final_score = cf_norm
            elif mode == "rules_only":
                final_score = rule_norm
            elif mode == "profile_only":
                final_score = profile_norm
            else:
                total_w = max(self.w_cf + self.w_rules + self.w_profile, 1e-9)
                final_score = (
                    self.w_cf * cf_norm
                    + self.w_rules * rule_norm
                    + self.w_profile * profile_norm
                ) / total_w

            if not prereq_met:
                final_score *= 0.80

            explanations = []
            if r_info:
                ants_str = ", ".join(r_info["triggered_by"])
                explanations.append(
                    f"Association Rule: Students taking [{ants_str}] also took this "
                    f"(Conf: {r_info['confidence']:.0%}, Lift: {r_info['lift']:.2f})"
                )
            if cf_norm >= 0.68:
                explanations.append(
                    f"Collaborative Filtering: High predicted satisfaction ({pred_rating:.2f}/5.0) among similar peers"
                )
            explanations.extend(reasons[:2])
            if not prereq_met:
                explanations.append(f"Missing prerequisites: {', '.join(missing_prereqs)}")

            gpa = float(student_profile.get("cumulative_gpa", 3.0))
            est_grade = round(float(np.clip(58.0 + pred_rating * 6.5 + (gpa - 2.5) * 4.5, 60.0, 99.0)), 1)

            rows.append({
                "course_id": cid,
                "course_name": cinfo["course_name"],
                "track": cinfo["track"],
                "level": int(cinfo["level"]),
                "credits": int(cinfo["credits"]),
                "difficulty": cinfo["difficulty"],
                "teaching_style": cinfo["teaching_style"],
                "prereq_status": "Ready" if prereq_met else f"Needs: {', '.join(missing_prereqs)}",
                "match_score": round(final_score * 100.0, 1),
                "cf_score": round(cf_norm * 100.0, 1),
                "rule_score": round(rule_norm * 100.0, 1),
                "profile_score": round(profile_norm * 100.0, 1),
                "pred_rating": round(pred_rating, 2),
                "est_grade": est_grade,
                "explanation": " • ".join(explanations) if explanations else "Recommended based on overall catalog fit",
            })

        if not rows:
            return pd.DataFrame()
        return (
            pd.DataFrame(rows)
            .sort_values(["match_score", "pred_rating"], ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )

    def build_learning_path(
        self,
        student_profile: dict,
        completed_courses: set,
        student_id: str = None,
        course_ratings: dict = None,
        n_semesters: int = 3,
        max_credits_per_semester: int = 12,
    ) -> list:
        """Build a prerequisite-aware multi-semester personalized learning path."""
        simulated_completed = set(completed_courses or [])
        plan = []
        for sem_num in range(1, n_semesters + 1):
            candidates = self.recommend(
                student_profile=student_profile,
                completed_courses=simulated_completed,
                student_id=student_id,
                course_ratings=course_ratings,
                top_k=15,
                enforce_prereqs=True,
                mode="hybrid",
            )
            if candidates.empty:
                break
            sem_courses, sem_credits = [], 0
            for _, row in candidates.iterrows():
                c_credits = int(row["credits"])
                if sem_credits + c_credits <= max_credits_per_semester:
                    sem_courses.append(row.to_dict())
                    sem_credits += c_credits
                    simulated_completed.add(row["course_id"])
                if sem_credits >= max_credits_per_semester:
                    break
            if not sem_courses:
                break
            plan.append({
                "semester": f"Planned Semester {sem_num}",
                "total_credits": sem_credits,
                "courses": sem_courses,
            })
        return plan


def train_test_split_by_student(enrollments_df: pd.DataFrame, test_ratio: float = 0.25, min_student_records: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for _, group in enrollments_df.groupby("student_id"):
        if len(group) < min_student_records:
            train_parts.append(group)
            continue
        n_test = max(1, int(round(len(group) * test_ratio)))
        test_idx = rng.choice(group.index.to_numpy(), size=n_test, replace=False)
        test_mask = group.index.isin(test_idx)
        test_parts.append(group[test_mask])
        train_parts.append(group[~test_mask])
    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=enrollments_df.columns)
    return train_df, test_df


def _ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(recommended[:k]) if item in relevant)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_all_models(
    courses_df: pd.DataFrame,
    students_df: pd.DataFrame,
    enrollments_df: pd.DataFrame,
    k: int = 5,
    test_ratio: float = 0.25,
    seed: int = 42,
):
    """
    Offline evaluation for Association Rule Mining (Apriori & FP-Growth) and
    Collaborative Filtering (User-CF, Item-CF, SVD) + Hybrid Recommender.
    Returns (cf_rating_metrics_df, ranking_metrics_df).
    """
    train_df, test_df = train_test_split_by_student(enrollments_df, test_ratio=test_ratio, seed=seed)
    all_courses = list(courses_df["course_id"])
    train_matrix = build_user_item_matrix(train_df, value_col="rating", all_courses=all_courses)
    train_basket = build_transaction_basket(train_df, min_grade=65.0)

    user_cf = UserBasedCF(k_neighbors=20).fit(train_matrix)
    item_cf = ItemBasedCF(k_neighbors=10).fit(train_matrix)
    svd_cf = SVDRecommender(n_factors=8).fit(train_matrix)

    arm_fp = mine_association_rules(train_basket, algorithm="fpgrowth", min_support=0.08, min_confidence=0.40, min_lift=1.02, max_len=3)
    arm_ap = mine_association_rules(train_basket, algorithm="apriori", min_support=0.08, min_confidence=0.40, min_lift=1.02, max_len=3)
    rules_fp = arm_fp["rules"]
    rules_ap = arm_ap["rules"]

    hybrid = HybridCourseRecommender(
        courses_df=courses_df, cf_model=svd_cf, rules_df=rules_fp,
        w_cf=0.45, w_rules=0.25, w_profile=0.30,
    )

    # 1. Rating prediction metrics (RMSE, MAE) for CF models
    cf_models = {"User-Based CF": user_cf, "Item-Based CF": item_cf, "SVD Matrix Factorization": svd_cf}
    rating_rows = []
    for name, model in cf_models.items():
        sq_errors, abs_errors = [], []
        for sid, grp in test_df.groupby("student_id"):
            preds = model.predict_for_student(sid)
            for cid, actual in zip(grp["course_id"], grp["rating"]):
                err = float(preds.get(cid, 3.5)) - float(actual)
                sq_errors.append(err ** 2)
                abs_errors.append(abs(err))
        rating_rows.append({
            "Model": name,
            "RMSE": round(float(np.sqrt(np.mean(sq_errors))) if sq_errors else 0.0, 4),
            "MAE": round(float(np.mean(abs_errors)) if abs_errors else 0.0, 4),
        })
    rating_metrics_df = pd.DataFrame(rating_rows).sort_values("RMSE").reset_index(drop=True)

    # 2. Top-K Ranking Metrics
    student_profiles = students_df.set_index("student_id").to_dict(orient="index")
    train_completed_map = train_df.groupby("student_id")["course_id"].apply(set).to_dict()
    test_relevant_map = test_df.groupby("student_id")["course_id"].apply(set).to_dict()

    ranking_models = [
        "Hybrid (CF + ARM + Profile)",
        "Association Rules (FP-Growth)",
        "Association Rules (Apriori)",
        "SVD Matrix Factorization",
        "Item-Based CF",
        "User-Based CF",
    ]
    accum = {m: {"prec": [], "rec": [], "hit": [], "ndcg": []} for m in ranking_models}

    for sid in sorted(test_df["student_id"].unique()):
        relevant = test_relevant_map.get(sid, set())
        completed = train_completed_map.get(sid, set())
        if not relevant:
            continue

        fp_recs = [r["course_id"] for r in recommend_from_association_rules(completed, rules_fp, top_k=k)]
        ap_recs = [r["course_id"] for r in recommend_from_association_rules(completed, rules_ap, top_k=k)]
        ucf_recs = list(user_cf.recommend(student_id=sid, completed_courses=completed, top_k=k).index)
        icf_recs = list(item_cf.recommend(student_id=sid, completed_courses=completed, top_k=k).index)
        svd_recs = list(svd_cf.recommend(student_id=sid, completed_courses=completed, top_k=k).index)

        hyb_df = hybrid.recommend(
            student_profile=student_profiles.get(sid, {}), completed_courses=completed,
            student_id=sid, top_k=k, enforce_prereqs=False, mode="hybrid",
        )
        hyb_recs = list(hyb_df["course_id"]) if not hyb_df.empty else []

        for m, rec_list in {
            "Hybrid (CF + ARM + Profile)": hyb_recs,
            "Association Rules (FP-Growth)": fp_recs,
            "Association Rules (Apriori)": ap_recs,
            "SVD Matrix Factorization": svd_recs,
            "Item-Based CF": icf_recs,
            "User-Based CF": ucf_recs,
        }.items():
            hits = len(set(rec_list[:k]) & relevant)
            accum[m]["prec"].append(hits / k)
            accum[m]["rec"].append(hits / len(relevant))
            accum[m]["hit"].append(1.0 if hits > 0 else 0.0)
            accum[m]["ndcg"].append(_ndcg_at_k(rec_list, relevant, k))

    ranking_rows = []
    for m in ranking_models:
        p = float(np.mean(accum[m]["prec"]))
        r = float(np.mean(accum[m]["rec"]))
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        ranking_rows.append({
            "Model": m,
            f"Precision@{k}": round(p, 4),
            f"Recall@{k}": round(r, 4),
            f"F1@{k}": round(f1, 4),
            f"HitRate@{k}": round(float(np.mean(accum[m]["hit"])), 4),
            f"NDCG@{k}": round(float(np.mean(accum[m]["ndcg"])), 4),
        })
    ranking_metrics_df = pd.DataFrame(ranking_rows).sort_values(f"NDCG@{k}", ascending=False).reset_index(drop=True)
    return rating_metrics_df, ranking_metrics_df
