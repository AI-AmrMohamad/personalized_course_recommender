"""
Combined Data Mining & Machine Learning Recommender Module.

Integrates:
  1. Unsupervised ML (`StudentBehaviorClusterer`): K-Means + PCA on scaled/encoded student profiles
     to segment learners into interpretable academic personas (evaluated with Silhouette Score).
  2. Supervised ML (`CourseGradePredictor`): Trains & compares Ridge Regression vs. Random Forest Regressor
     on engineered (student + course) features to predict expected numeric grades (0-100) per course.
  3. Hybrid Recommender (`HybridCourseRecommender`): Combines Collaborative Filtering (SVD/CF) +
     Association Rules (FP-Growth/Apriori) + ML Predicted Grade + Student Profile Fit, enforces
     prerequisites, explains recommendations, and generates multi-semester learning paths.
  4. Offline Evaluation (`evaluate_all_models`): Holdout benchmarks for CF, Mining, ML, and Hybrid.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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


class StudentBehaviorClusterer:
    """Unsupervised K-Means + PCA clustering on scaled & encoded student behavioral profiles."""

    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.pca = None
        self.silhouette = 0.0
        self.cluster_labels_map = {}
        self.student_clusters_df = None
        self.cluster_summary_df = None

    def fit(self, X_student_prepared: pd.DataFrame, students_engineered: pd.DataFrame):
        X = X_student_prepared.to_numpy(dtype=float)
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        raw_labels = self.kmeans.fit_predict(X)
        self.silhouette = round(float(silhouette_score(X, raw_labels)), 4)

        self.pca = PCA(n_components=2, random_state=self.random_state)
        coords = self.pca.fit_transform(X)

        df = students_engineered[["student_id", "student_name", "primary_interest", "learning_style", "cumulative_gpa", "study_hours_per_week", "attendance_rate", "lms_engagement", "engagement_index"]].copy()
        df["cluster_id"] = raw_labels
        df["pca_1"] = coords[:, 0]
        df["pca_2"] = coords[:, 1]

        # Rank clusters by mean GPA + engagement so persona names are deterministic & meaningful
        cluster_rank = (
            df.groupby("cluster_id")[["cumulative_gpa", "engagement_index"]]
            .mean()
            .assign(rank_score=lambda d: d["cumulative_gpa"] * 25.0 + d["engagement_index"])
            .sort_values("rank_score", ascending=False)
            .index.tolist()
        )
        persona_names = ["High-Engagement Achievers", "Balanced Steady Learners", "Needs Academic Support"]
        self.cluster_labels_map = {
            cid: persona_names[i] if i < len(persona_names) else f"Persona {i + 1}"
            for i, cid in enumerate(cluster_rank)
        }
        df["persona"] = df["cluster_id"].map(self.cluster_labels_map)

        self.student_clusters_df = df
        self.cluster_summary_df = (
            df.groupby("persona", as_index=False)
            .agg(
                students=("student_id", "count"),
                avg_gpa=("cumulative_gpa", "mean"),
                avg_study_hrs=("study_hours_per_week", "mean"),
                avg_attendance=("attendance_rate", "mean"),
                avg_engagement=("engagement_index", "mean"),
            )
            .sort_values("avg_gpa", ascending=False)
            .round(2)
            .reset_index(drop=True)
        )
        return self

    def get_persona(self, student_id: str) -> str:
        if self.student_clusters_df is None or student_id is None:
            return "Custom Profile"
        match = self.student_clusters_df[self.student_clusters_df["student_id"] == student_id]
        return str(match["persona"].iloc[0]) if not match.empty else "Custom Profile"


class CourseGradePredictor:
    """
    Supervised Machine Learning Grade Predictor.
    Trains both Ridge Regression (linear baseline) and Random Forest Regressor (non-linear ML)
    on scaled & engineered (student, course) interaction features to predict expected numeric grades.
    """

    FEATURE_COLS = [
        "cumulative_gpa",
        "study_hours_per_week",
        "attendance_rate",
        "lms_engagement",
        "engagement_index",
        "difficulty_num",
        "course_level",
        "course_credits",
        "primary_track_match",
        "secondary_track_match",
        "is_core_course",
        "style_match",
    ]

    DIFF_MAP = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.ridge_model = Ridge(alpha=1.0)
        self.rf_model = RandomForestRegressor(
            n_estimators=120, max_depth=8, min_samples_leaf=4, random_state=random_state, n_jobs=-1
        )
        self.metrics_df = None
        self.feature_importance_df = None
        self.is_fitted = False

    def _build_pair_features(self, df_pairs: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df_pairs.index)
        out["cumulative_gpa"] = df_pairs["cumulative_gpa"].astype(float)
        out["study_hours_per_week"] = df_pairs["study_hours_per_week"].astype(float)
        out["attendance_rate"] = df_pairs["attendance_rate"].astype(float)
        out["lms_engagement"] = df_pairs["lms_engagement"].astype(float)
        out["engagement_index"] = (
            0.35 * (out["study_hours_per_week"] / 30.0)
            + 0.35 * out["attendance_rate"]
            + 0.30 * out["lms_engagement"]
        ).clip(0, 1) * 100.0
        out["difficulty_num"] = df_pairs["difficulty"].map(self.DIFF_MAP).fillna(1).astype(float)
        out["course_level"] = df_pairs["level"].astype(float)
        out["course_credits"] = df_pairs["credits"].astype(float)
        out["primary_track_match"] = (df_pairs["track"] == df_pairs["primary_interest"]).astype(float)
        out["secondary_track_match"] = (df_pairs["track"] == df_pairs["secondary_interest"]).astype(float)
        out["is_core_course"] = (df_pairs["track"] == "Core").astype(float)
        out["style_match"] = (df_pairs["teaching_style"] == df_pairs["learning_style"]).astype(float)
        return out[self.FEATURE_COLS]

    def fit(self, courses_df: pd.DataFrame, students_df: pd.DataFrame, enrollments_df: pd.DataFrame):
        merged = (
            enrollments_df[["student_id", "course_id", "numeric_grade"]]
            .merge(students_df, on="student_id", how="inner")
            .merge(courses_df, on="course_id", how="inner")
        )
        X = self._build_pair_features(merged)
        y = merged["numeric_grade"].to_numpy(dtype=float)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=self.random_state
        )

        # Fit Ridge on StandardScaled features
        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc = self.scaler.transform(X_test)
        self.ridge_model.fit(X_train_sc, y_train)
        ridge_preds = np.clip(self.ridge_model.predict(X_test_sc), 45.0, 100.0)

        # Fit Random Forest Regressor
        self.rf_model.fit(X_train, y_train)
        rf_preds = np.clip(self.rf_model.predict(X_test), 45.0, 100.0)

        self.metrics_df = pd.DataFrame([
            {
                "ML Model": "Random Forest Regressor",
                "Test RMSE (Grade)": round(float(np.sqrt(mean_squared_error(y_test, rf_preds))), 3),
                "Test MAE (Grade)": round(float(mean_absolute_error(y_test, rf_preds)), 3),
                "Test R²": round(float(r2_score(y_test, rf_preds)), 4),
            },
            {
                "ML Model": "Ridge Regression (Scaled)",
                "Test RMSE (Grade)": round(float(np.sqrt(mean_squared_error(y_test, ridge_preds))), 3),
                "Test MAE (Grade)": round(float(mean_absolute_error(y_test, ridge_preds)), 3),
                "Test R²": round(float(r2_score(y_test, ridge_preds)), 4),
            },
        ]).sort_values("Test RMSE (Grade)").reset_index(drop=True)

        self.feature_importance_df = (
            pd.DataFrame({
                "Feature": self.FEATURE_COLS,
                "Importance": self.rf_model.feature_importances_,
            })
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

        # Refit final RF on full dataset for best inference predictions
        self.rf_model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_grades_for_student(self, student_profile: dict, courses_df: pd.DataFrame) -> dict:
        """Predict expected numeric grade (0-100) for every course in `courses_df`."""
        if not self.is_fitted:
            return {cid: 80.0 for cid in courses_df["course_id"]}

        pairs = courses_df[["course_id", "track", "level", "credits", "difficulty", "teaching_style"]].copy()
        pairs["cumulative_gpa"] = float(student_profile.get("cumulative_gpa", 3.0))
        pairs["study_hours_per_week"] = float(student_profile.get("study_hours_per_week", 14.0))
        pairs["attendance_rate"] = float(student_profile.get("attendance_rate", 0.85))
        pairs["lms_engagement"] = float(student_profile.get("lms_engagement", 0.75))
        pairs["primary_interest"] = str(student_profile.get("primary_interest", ""))
        pairs["secondary_interest"] = str(student_profile.get("secondary_interest", ""))
        pairs["learning_style"] = str(student_profile.get("learning_style", ""))

        X_pred = self._build_pair_features(pairs)
        preds = np.clip(self.rf_model.predict(X_pred), 50.0, 99.5)
        return {cid: round(float(g), 1) for cid, g in zip(pairs["course_id"], preds)}


class HybridCourseRecommender:
    """
    Hybrid Recommender combining:
      - Collaborative Filtering (SVD / User-CF / Item-CF)
      - Association Rule Mining (FP-Growth / Apriori)
      - Supervised ML Grade Prediction (Random Forest)
      - Student Profile & Learning Behavior Fit
    """

    def __init__(
        self,
        courses_df: pd.DataFrame,
        cf_model,
        rules_df: pd.DataFrame,
        grade_predictor: CourseGradePredictor = None,
        w_cf: float = 0.40,
        w_rules: float = 0.25,
        w_profile: float = 0.25,
        w_ml: float = 0.10,
    ):
        self.courses_df = courses_df.copy()
        self.course_lookup = self.courses_df.set_index("course_id").to_dict(orient="index")
        self.cf_model = cf_model
        self.rules_df = rules_df
        self.grade_predictor = grade_predictor
        self.w_cf = w_cf
        self.w_rules = w_rules
        self.w_profile = w_profile
        self.w_ml = w_ml

    def _compute_profile_fit(self, course_info: dict, student_profile: dict) -> tuple:
        score, reasons = 0.0, []
        primary = student_profile.get("primary_interest", "")
        secondary = student_profile.get("secondary_interest", "")
        style = student_profile.get("learning_style", "")
        gpa = float(student_profile.get("cumulative_gpa", 3.0))
        study_hours = float(student_profile.get("study_hours_per_week", 14.0))

        if course_info["track"] == primary:
            score += 0.50
            reasons.append(f"Matches your primary interest ({primary})")
        elif course_info["track"] == secondary:
            score += 0.32
            reasons.append(f"Aligns with your secondary interest ({secondary})")
        elif course_info["track"] == "Core":
            score += 0.25
            reasons.append("Essential core foundation course")

        if course_info["teaching_style"] == style:
            score += 0.25
            reasons.append(f"Fits your {style} learning style")
        else:
            score += 0.08

        diff = course_info["difficulty"]
        if diff == "Advanced":
            if gpa >= 3.1 or study_hours >= 15:
                score += 0.25
                reasons.append("Well-matched to your GPA & study habits")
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

        ml_grades = (
            self.grade_predictor.predict_grades_for_student(student_profile, self.courses_df)
            if self.grade_predictor is not None and self.grade_predictor.is_fitted
            else {}
        )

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

            if cid in ml_grades:
                est_grade = ml_grades[cid]
                ml_norm = float(np.clip((est_grade - 55.0) / 45.0, 0.0, 1.0))
            else:
                gpa = float(student_profile.get("cumulative_gpa", 3.0))
                est_grade = round(float(np.clip(58.0 + pred_rating * 6.5 + (gpa - 2.5) * 4.5, 60.0, 99.0)), 1)
                ml_norm = float(np.clip((est_grade - 55.0) / 45.0, 0.0, 1.0))

            if mode == "cf_only":
                final_score = cf_norm
            elif mode == "rules_only":
                final_score = rule_norm
            elif mode == "ml_only":
                final_score = ml_norm
            else:
                total_w = max(self.w_cf + self.w_rules + self.w_profile + self.w_ml, 1e-9)
                final_score = (
                    self.w_cf * cf_norm
                    + self.w_rules * rule_norm
                    + self.w_profile * profile_norm
                    + self.w_ml * ml_norm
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
                explanations.append(f"Collaborative Filtering: High peer satisfaction ({pred_rating:.2f}/5.0)")
            if cid in ml_grades:
                explanations.append(f"ML Grade Predictor: Expected grade {est_grade:.1f}%")
            explanations.extend(reasons[:2])
            if not prereq_met:
                explanations.append(f"Missing prerequisites: {', '.join(missing_prereqs)}")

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
                "ml_score": round(ml_norm * 100.0, 1),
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
    Evaluate all recommenders (Mining, CF, Hybrid) + ML Grade Predictor on holdout splits.
    Returns (cf_rating_df, ranking_df, ml_metrics_df).
    """
    train_df, test_df = train_test_split_by_student(enrollments_df, test_ratio=test_ratio, seed=seed)
    all_courses = list(courses_df["course_id"])
    train_matrix = build_user_item_matrix(train_df, value_col="rating", all_courses=all_courses)
    train_basket = build_transaction_basket(train_df, min_grade=65.0)

    user_cf = UserBasedCF(k_neighbors=20).fit(train_matrix)
    item_cf = ItemBasedCF(k_neighbors=10).fit(train_matrix)
    svd_cf = SVDRecommender(n_factors=8).fit(train_matrix)

    arm_res = mine_association_rules(train_basket, algorithm="fpgrowth", min_support=0.08, min_confidence=0.40, min_lift=1.02, max_len=3)
    rules_df = arm_res["rules"]

    grade_pred = CourseGradePredictor(random_state=seed).fit(courses_df, students_df, train_df)
    hybrid = HybridCourseRecommender(
        courses_df=courses_df, cf_model=svd_cf, rules_df=rules_df, grade_predictor=grade_pred,
        w_cf=0.40, w_rules=0.25, w_profile=0.25, w_ml=0.10,
    )

    # 1. Rating prediction metrics (RMSE, MAE)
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
        "Association Rules (FP-Growth)",
        "User-Based CF",
        "Item-Based CF",
        "SVD Matrix Factorization",
        "Hybrid (Mining + CF + ML)",
    ]
    accum = {m: {"prec": [], "rec": [], "hit": [], "ndcg": []} for m in ranking_models}

    for sid in sorted(test_df["student_id"].unique()):
        relevant = test_relevant_map.get(sid, set())
        completed = train_completed_map.get(sid, set())
        if not relevant:
            continue

        arm_recs = [r["course_id"] for r in recommend_from_association_rules(completed, rules_df, top_k=k)]
        ucf_recs = list(user_cf.recommend(student_id=sid, completed_courses=completed, top_k=k).index)
        icf_recs = list(item_cf.recommend(student_id=sid, completed_courses=completed, top_k=k).index)
        svd_recs = list(svd_cf.recommend(student_id=sid, completed_courses=completed, top_k=k).index)
        hyb_df = hybrid.recommend(
            student_profile=student_profiles.get(sid, {}), completed_courses=completed,
            student_id=sid, top_k=k, enforce_prereqs=False, mode="hybrid",
        )
        hyb_recs = list(hyb_df["course_id"]) if not hyb_df.empty else []

        for m, rec_list in {
            "Association Rules (FP-Growth)": arm_recs,
            "User-Based CF": ucf_recs,
            "Item-Based CF": icf_recs,
            "SVD Matrix Factorization": svd_recs,
            "Hybrid (Mining + CF + ML)": hyb_recs,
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
    return rating_metrics_df, ranking_metrics_df, grade_pred.metrics_df
