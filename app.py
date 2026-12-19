"""
Personalized Course Recommendation Application (Streamlit Interface)
Data Mining Final Project (2026/2027) — 600 Students, Full Cleaning, Feature Engineering,
Association Rule Mining (Apriori & FP-Growth), Collaborative Filtering, K-Means & ML Grade Prediction.
"""

import streamlit as st
import pandas as pd

from src.data_generator import generate_raw_datasets, get_default_data_dir, TRACKS, LEARNING_STYLES
from src.preprocessing import (
    load_full_pipeline_data,
    build_user_item_matrix,
    build_transaction_basket,
    compute_dataset_summary,
)
from src.association_mining import (
    mine_association_rules,
    benchmark_apriori_vs_fpgrowth,
    format_rules_for_display,
)
from src.collaborative_filtering import UserBasedCF, ItemBasedCF, SVDRecommender
from src.recommender import (
    StudentBehaviorClusterer,
    CourseGradePredictor,
    HybridCourseRecommender,
    evaluate_all_models,
)
from src.visualizations import (
    plot_missing_values_plotly,
    plot_cleaning_audit_plotly,
    plot_raw_vs_clean_outliers_plotly,
    plot_scaling_comparison_plotly,
    plot_kmeans_pca_plotly,
    plot_engineered_corr_plotly,
    plot_top_courses_plotly,
    plot_grade_distribution_plotly,
    plot_coenrollment_heatmap_plotly,
    plot_association_rules_plotly,
    plot_apriori_vs_fpgrowth_plotly,
    plot_ml_feature_importance_plotly,
    plot_evaluation_metrics_plotly,
)

st.set_page_config(
    page_title="Personalized Course Recommender",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .course-card {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
        border-left: 5px solid #4f46e5;
        border-radius: 10px;
        padding: 15px 18px;
        margin-bottom: 12px;
        color: #1e293b;
    }
    .course-title { font-size: 1.06rem; font-weight: 700; color: #1e1b4b; margin-bottom: 4px; }
    .course-meta { font-size: 0.87rem; color: #475569; margin-bottom: 8px; }
    .course-reason {
        font-size: 0.86rem; color: #312e81; background: #ffffff;
        padding: 8px 10px; border-radius: 6px; border: 1px solid #e0e7ff;
    }
    .badge { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.77rem; font-weight: 600; margin-right: 6px; }
    .badge-score { background: #4f46e5; color: #ffffff; }
    .badge-track { background: #dbeafe; color: #1e40af; }
    .badge-diff  { background: #fef3c7; color: #92400e; }
    .badge-ready { background: #dcfce7; color: #166534; }
    .badge-warn  { background: #fee2e2; color: #991b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Running full cleaning, feature engineering, mining & ML pipeline...")
def load_and_train_pipeline():
    pipe = load_full_pipeline_data()
    courses_df = pipe["courses"]
    students_df = pipe["students"]
    enrollments_df = pipe["enrollments"]
    prep = pipe["prepared"]

    all_courses = list(courses_df["course_id"])
    ui_matrix = build_user_item_matrix(enrollments_df, value_col="rating", all_courses=all_courses)
    basket_df = build_transaction_basket(enrollments_df, min_grade=65.0)

    user_cf = UserBasedCF(k_neighbors=20).fit(ui_matrix)
    item_cf = ItemBasedCF(k_neighbors=10).fit(ui_matrix)
    svd_cf = SVDRecommender(n_factors=8).fit(ui_matrix)

    arm_fp = mine_association_rules(basket_df, algorithm="fpgrowth", min_support=0.10, min_confidence=0.45, min_lift=1.05, max_len=3)
    clusterer = StudentBehaviorClusterer(n_clusters=3, random_state=42).fit(prep["X_student_prepared"], prep["students_engineered"])
    grade_pred = CourseGradePredictor(random_state=42).fit(courses_df, students_df, enrollments_df)

    return {
        **pipe,
        "ui_matrix": ui_matrix,
        "basket_df": basket_df,
        "user_cf": user_cf,
        "item_cf": item_cf,
        "svd_cf": svd_cf,
        "arm_fp": arm_fp,
        "clusterer": clusterer,
        "grade_pred": grade_pred,
    }


state = load_and_train_pipeline()
raw_courses, raw_students, raw_enrollments = state["raw_courses"], state["raw_students"], state["raw_enrollments"]
courses_df, students_df, enrollments_df = state["courses"], state["students"], state["enrollments"]
cleaning_report = state["cleaning_report"]
prep = state["prepared"]
basket_df = state["basket_df"]
user_cf, item_cf, svd_cf = state["user_cf"], state["item_cf"], state["svd_cf"]
default_arm = state["arm_fp"]
clusterer = state["clusterer"]
grade_pred = state["grade_pred"]
course_name_map = dict(zip(courses_df["course_id"], courses_df["course_name"]))

st.title("🎓 Personalized Course Recommendation System")
st.caption(
    "Data Mining Final Project (2026/2027) • Raw Data Cleaning → Feature Engineering & Scaling → "
    "Association Rules (Apriori & FP-Growth) + Collaborative Filtering + K-Means + ML Grade Prediction"
)

with st.sidebar:
    st.header("⚙️ Recommender Controls")
    engine_choice = st.selectbox(
        "Recommendation Engine",
        [
            "Hybrid (SVD + FP-Growth + ML + Profile)",
            "SVD Matrix Factorization",
            "User-Based Collaborative Filtering",
            "Item-Based Collaborative Filtering",
            "Association Rules (FP-Growth)",
            "ML Grade Predictor Only (Random Forest)",
        ],
    )
    top_k = st.slider("Top-K Recommendations", 3, 12, 6)
    enforce_prereqs = st.checkbox("Enforce Course Prerequisites", value=True)

    st.divider()
    st.subheader("Hybrid Weights")
    w_cf = st.slider("Collaborative Filtering (SVD)", 0.0, 1.0, 0.40, 0.05)
    w_rules = st.slider("Association Rules (FP-Growth)", 0.0, 1.0, 0.25, 0.05)
    w_profile = st.slider("Interests & Behavior Fit", 0.0, 1.0, 0.25, 0.05)
    w_ml = st.slider("ML Expected Grade (RF)", 0.0, 1.0, 0.10, 0.05)

    st.divider()
    summary = compute_dataset_summary(courses_df, students_df, enrollments_df)
    st.markdown(
        f"""
        **Cleaned Dataset Snapshot**
        - Students: `{summary['n_students']}` (Raw: `{len(raw_students)}`)
        - Courses: `{summary['n_courses']}`
        - Enrollments: `{summary['n_enrollments']}` (Raw: `{len(raw_enrollments)}`)
        - Matrix Sparsity: `{summary['sparsity_pct']}%`
        - K-Means Silhouette: `{clusterer.silhouette}`
        - ARM Backend: `{default_arm['backend']}`
        """
    )

    with st.expander("Regenerate Raw Dirty Dataset"):
        new_n = st.number_input("Students", 500, 1200, 600, 100)
        new_seed = st.number_input("Seed", 1, 9999, 42, 1)
        if st.button("Regenerate & Re-Clean", use_container_width=True):
            generate_raw_datasets(output_dir=get_default_data_dir(), n_students=int(new_n), seed=int(new_seed), inject_dirty=True)
            st.cache_resource.clear()
            st.rerun()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🎯 Recommender & Learning Path",
    "🧹 1. Raw Data & Cleaning Audit",
    "⚙️ 2. Feature Eng., Scaling & Personas",
    "📊 3. Exploration vs. Post-Prep EDA",
    "🔗 4. Association Rules (Apriori vs FP-Growth)",
    "📈 5. Evaluation (Mining + CF + ML)",
])

# ---------------------------------------------------------
# TAB 1: Personalized Course Recommender & Learning Path
# ---------------------------------------------------------
with tab1:
    profile_mode = st.radio(
        "Choose Student Input Mode:",
        ["Select Existing Student (600 Students)", "Create Custom / New Student Profile"],
        horizontal=True,
    )

    student_id, course_ratings, completed_courses, student_profile = None, None, set(), {}

    if profile_mode.startswith("Select Existing"):
        col_sel, col_info = st.columns([1.15, 2.15])
        with col_sel:
            student_options = [
                f"{r['student_id']} — {r['student_name']} ({r['primary_interest']})"
                for _, r in students_df.iterrows()
            ]
            selected_label = st.selectbox("Select Student", student_options)
            student_id = selected_label.split(" — ")[0]
            student_profile = students_df[students_df["student_id"] == student_id].iloc[0].to_dict()
            s_enroll = enrollments_df[enrollments_df["student_id"] == student_id].merge(
                courses_df[["course_id", "course_name", "track", "credits"]], on="course_id", how="left"
            )
            completed_courses = set(s_enroll["course_id"])
            persona = clusterer.get_persona(student_id)

        with col_info:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cumulative GPA", f"{student_profile['cumulative_gpa']:.2f} / 4.0")
            m2.metric("Primary Track", student_profile["primary_interest"])
            m3.metric("Learning Style", student_profile["learning_style"])
            m4.metric("K-Means Persona", persona)

            with st.expander(f"View Completed Courses ({len(s_enroll)} courses)", expanded=False):
                st.dataframe(
                    s_enroll[["semester", "course_id", "course_name", "track", "numeric_grade", "letter_grade", "rating"]],
                    use_container_width=True, hide_index=True,
                )
    else:
        st.subheader("Build Custom Student Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            p_interest = st.selectbox("Primary Interest Track", TRACKS, index=1)
            s_interest = st.selectbox("Secondary Interest Track", [t for t in TRACKS if t != p_interest], index=0)
            l_style = st.selectbox("Preferred Learning Style", LEARNING_STYLES, index=0)
        with c2:
            gpa_input = st.slider("Current Cumulative GPA", 1.5, 4.0, 3.4, 0.05)
            study_hrs = st.slider("Weekly Study Hours", 4, 30, 16)
            att_rate = st.slider("Attendance Rate", 0.50, 1.00, 0.88, 0.02)
        with c3:
            lms_eng = st.slider("LMS Engagement", 0.25, 1.00, 0.80, 0.05)
            default_taken = ["CS101", "CS102", "CS103", "CS104", "CS105"]
            selected_courses = st.multiselect(
                "Completed Courses",
                options=list(courses_df["course_id"]),
                default=default_taken,
                format_func=lambda c: f"{c} — {course_name_map.get(c, c)}",
            )

        course_ratings = {}
        if selected_courses:
            st.caption("Rate your satisfaction/performance (1–5) for completed courses:")
            cols = st.columns(min(5, len(selected_courses)))
            for idx, cid in enumerate(selected_courses):
                with cols[idx % len(cols)]:
                    course_ratings[cid] = st.slider(f"{cid}", 1.0, 5.0, 4.3, 0.5, key=f"rate_{cid}")

        completed_courses = set(selected_courses)
        student_profile = {
            "primary_interest": p_interest,
            "secondary_interest": s_interest,
            "learning_style": l_style,
            "cumulative_gpa": gpa_input,
            "study_hours_per_week": study_hrs,
            "attendance_rate": att_rate,
            "lms_engagement": lms_eng,
        }

    engine_map = {
        "User-Based Collaborative Filtering": (user_cf, "cf_only"),
        "Item-Based Collaborative Filtering": (item_cf, "cf_only"),
        "SVD Matrix Factorization": (svd_cf, "cf_only"),
        "Association Rules (FP-Growth)": (svd_cf, "rules_only"),
        "ML Grade Predictor Only (Random Forest)": (svd_cf, "ml_only"),
        "Hybrid (SVD + FP-Growth + ML + Profile)": (svd_cf, "hybrid"),
    }
    active_cf, mode = engine_map[engine_choice]

    recommender = HybridCourseRecommender(
        courses_df=courses_df, cf_model=active_cf, rules_df=default_arm["rules"], grade_predictor=grade_pred,
        w_cf=w_cf, w_rules=w_rules, w_profile=w_profile, w_ml=w_ml,
    )
    recs_df = recommender.recommend(
        student_profile=student_profile, completed_courses=completed_courses,
        student_id=student_id, course_ratings=course_ratings, top_k=top_k,
        enforce_prereqs=enforce_prereqs, mode=mode,
    )

    st.divider()
    col_rec, col_path = st.columns([1.45, 1.05])

    with col_rec:
        st.subheader(f"Top {top_k} Recommended Courses")
        if recs_df.empty:
            st.warning("No candidate courses matched the current prerequisite filter.")
        else:
            for rank, row in recs_df.iterrows():
                badge_cls = "badge-ready" if row["prereq_status"] == "Ready" else "badge-warn"
                st.markdown(
                    f"""
                    <div class="course-card">
                        <div class="course-title">#{rank + 1} • {row['course_id']} — {row['course_name']}</div>
                        <div class="course-meta">
                            <span class="badge badge-score">Match: {row['match_score']}%</span>
                            <span class="badge badge-track">{row['track']}</span>
                            <span class="badge badge-diff">{row['difficulty']} • {row['credits']} Cr</span>
                            <span class="badge {badge_cls}">{row['prereq_status']}</span>
                            &nbsp; CF Rating: <b>{row['pred_rating']}/5.0</b> | ML Expected Grade: <b>{row['est_grade']}%</b>
                        </div>
                        <div class="course-reason"><b>Why recommended:</b> {row['explanation']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with st.expander("Score Decomposition Table"):
                st.dataframe(
                    recs_df[["course_id", "course_name", "match_score", "cf_score", "rule_score", "profile_score", "ml_score", "pred_rating", "est_grade"]],
                    use_container_width=True, hide_index=True,
                )

    with col_path:
        st.subheader("🗺️ Multi-Semester Learning Path")
        c_sem, c_cred = st.columns(2)
        n_sem = c_sem.slider("Semesters Ahead", 1, 4, 3)
        max_cr = c_cred.slider("Max Credits / Sem", 6, 18, 12, step=3)
        path = recommender.build_learning_path(
            student_profile=student_profile, completed_courses=completed_courses,
            student_id=student_id, course_ratings=course_ratings,
            n_semesters=n_sem, max_credits_per_semester=max_cr,
        )
        if not path:
            st.info("No remaining prerequisite-eligible courses to schedule.")
        else:
            for sem in path:
                st.markdown(f"#### {sem['semester']} ({sem['total_credits']} Credits)")
                t = pd.DataFrame(sem["courses"])[["course_id", "course_name", "track", "credits", "est_grade", "match_score"]]
                t.columns = ["Code", "Course", "Track", "Cr", "ML Grade %", "Match %"]
                st.dataframe(t, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 2: Step 1 — Raw Data & Cleaning Audit
# ---------------------------------------------------------
with tab2:
    st.subheader("Step 1 — Data Cleaning Audit (Nulls, Duplicates, Outliers & Messy Strings)")
    b = cleaning_report["before"]
    a = cleaning_report["after"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw Null Cells Removed", b["students_nulls"] + b["enrollments_nulls"], delta=f"After: {a['students_nulls'] + a['enrollments_nulls']}")
    k2.metric("Exact Duplicates Dropped", b["courses_exact_dups"] + b["students_exact_dups"] + b["enrollments_exact_dups"], delta="After: 0")
    k3.metric("Retake Conflicts Resolved", b["enrollments_key_dups"], delta=f"After: {a['enrollments_key_dups']}")
    k4.metric("Invalid Outliers Fixed", b["students_outliers"] + b["enrollments_outliers"], delta=f"After: {a['students_outliers'] + a['enrollments_outliers']}")

    st.dataframe(cleaning_report["summary_table"], use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_missing_values_plotly(raw_students, raw_enrollments), use_container_width=True)
    with c2:
        st.plotly_chart(plot_cleaning_audit_plotly(cleaning_report["summary_table"]), use_container_width=True)

    st.plotly_chart(plot_raw_vs_clean_outliers_plotly(raw_enrollments, enrollments_df), use_container_width=True)

    with st.expander("Inspect Raw Dirty CSVs vs. Cleaned CSVs"):
        rt1, rt2, ct1, ct2 = st.tabs(["Raw Students (Dirty)", "Raw Enrollments (Dirty)", "Cleaned Students", "Cleaned Enrollments"])
        with rt1: st.dataframe(raw_students.head(100), use_container_width=True, hide_index=True)
        with rt2: st.dataframe(raw_enrollments.head(100), use_container_width=True, hide_index=True)
        with ct1: st.dataframe(students_df.head(100), use_container_width=True, hide_index=True)
        with ct2: st.dataframe(enrollments_df.head(100), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 3: Step 2 — Feature Engineering, Encoding, Scaling & Personas
# ---------------------------------------------------------
with tab3:
    st.subheader("Step 2 — Feature Engineering, Encoding, Scaling & K-Means Personas")
    st.markdown(
        """
        - **Derived Features:** `engagement_index`, `academic_standing` (binned GPA tiers), `courses_taken`, `avg_course_grade`, `grade_std`, `pass_rate`, `avg_rating_given`, `prereq_count`.
        - **Encoding:** `OrdinalEncoder` for ordered levels (`difficulty`, `academic_standing`) + `OneHotEncoder` for nominal categories (`primary_interest`, `secondary_interest`, `learning_style`).
        - **Scaling:** `StandardScaler` (Z-score, mean=0, std=1) and `MinMaxScaler` ([0, 1]) applied to all numeric behavioral features.
        """
    )

    st.plotly_chart(
        plot_scaling_comparison_plotly(prep["X_raw_num"], prep["X_std_num"], prep["X_mm_num"]),
        use_container_width=True,
    )

    col_p1, col_p2 = st.columns([1.35, 1.0])
    with col_p1:
        st.plotly_chart(plot_kmeans_pca_plotly(clusterer.student_clusters_df, clusterer.silhouette), use_container_width=True)
    with col_p2:
        st.markdown("#### K-Means Behavioral Persona Summary")
        st.dataframe(clusterer.cluster_summary_df, use_container_width=True, hide_index=True)
        st.markdown("#### Scaled + One-Hot Matrix Shape")
        st.info(
            f"`X_student_prepared`: **{prep['X_student_prepared'].shape[0]} students × {prep['X_student_prepared'].shape[1]} features** "
            f"({len(prep['numeric_feature_names'])} StandardScaled numeric + {len(prep['ohe_feature_names'])} One-Hot encoded)"
        )

    with st.expander("Preview Prepared (Scaled + Encoded) Student Matrix"):
        st.dataframe(prep["X_student_prepared"].round(3).head(25), use_container_width=True)

# ---------------------------------------------------------
# TAB 4: Step 3 — Exploration & Post-Preparation Visuals
# ---------------------------------------------------------
with tab4:
    st.subheader("Step 3 — Post-Preparation Exploratory Data Analysis")
    merged = enrollments_df.merge(courses_df, on="course_id", how="left").merge(students_df, on="student_id", how="left")

    c1, c2 = st.columns(2)
    with c1:
        fig_pop, pop_df = plot_top_courses_plotly(merged, top_n=15)
        st.plotly_chart(fig_pop, use_container_width=True)
    with c2:
        st.plotly_chart(plot_engineered_corr_plotly(prep["students_engineered"]), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_grade_distribution_plotly(merged), use_container_width=True)
    with c4:
        st.plotly_chart(plot_coenrollment_heatmap_plotly(basket_df, list(pop_df["course_id"])), use_container_width=True)

# ---------------------------------------------------------
# TAB 5: Step 4 — Association Rules (Apriori vs FP-Growth)
# ---------------------------------------------------------
with tab5:
    st.subheader("Step 4A — Association Rule Mining: Apriori vs. FP-Growth")
    c1, c2, c3, c4 = st.columns(4)
    alg_choice = c1.selectbox("Algorithm", ["FP-Growth", "Apriori"])
    min_supp = c2.slider("Minimum Support", 0.05, 0.35, 0.12, 0.01)
    min_conf = c3.slider("Minimum Confidence", 0.25, 0.90, 0.50, 0.05)
    min_lift = c4.slider("Minimum Lift", 1.00, 2.50, 1.10, 0.05)

    arm_res = mine_association_rules(
        basket_df, algorithm="apriori" if alg_choice == "Apriori" else "fpgrowth",
        min_support=min_supp, min_confidence=min_conf, min_lift=min_lift, max_len=3,
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Algorithm", alg_choice)
    k2.metric("Frequent Itemsets", len(arm_res["frequent_itemsets"]))
    k3.metric("Discovered Rules", len(arm_res["rules"]))
    k4.metric("Execution Time", f"{arm_res['runtime_sec'] * 1000:.2f} ms")

    if arm_res["rules"].empty:
        st.warning("No rules found at these thresholds.")
    else:
        col_pl, col_bm = st.columns([1.35, 1.0])
        with col_pl:
            st.plotly_chart(plot_association_rules_plotly(arm_res["rules"]), use_container_width=True)
        with col_bm:
            bench_df = benchmark_apriori_vs_fpgrowth(basket_df)
            st.plotly_chart(plot_apriori_vs_fpgrowth_plotly(bench_df), use_container_width=True)
        st.markdown("#### Top Discovered Course Association Rules")
        st.dataframe(format_rules_for_display(arm_res["rules"], course_name_map).head(40), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 6: Step 4B — Full Model Evaluation (Mining + CF + ML)
# ---------------------------------------------------------
with tab6:
    st.subheader("Step 4B — Combined Evaluation: Data Mining, Collaborative Filtering & ML")

    col_ml1, col_ml2 = st.columns([1.0, 1.35])
    with col_ml1:
        st.markdown("#### Supervised ML Grade Predictor (20% Holdout Test)")
        st.dataframe(grade_pred.metrics_df, use_container_width=True, hide_index=True)
    with col_ml2:
        st.plotly_chart(plot_ml_feature_importance_plotly(grade_pred.feature_importance_df), use_container_width=True)

    st.divider()
    ec1, ec2, ec3 = st.columns([1, 1, 1.5])
    eval_k = ec1.slider("Evaluation Cutoff (K)", 3, 10, 5)
    test_ratio = ec2.slider("Holdout Test Ratio", 0.15, 0.35, 0.25, 0.05)

    if ec3.button("🚀 Run Full Recommender Benchmark", type="primary", use_container_width=True):
        with st.spinner("Evaluating Mining, CF, ML & Hybrid models on holdout split..."):
            rating_df, ranking_df, ml_df = evaluate_all_models(courses_df, students_df, enrollments_df, k=eval_k, test_ratio=test_ratio, seed=42)
            st.session_state["eval_rating_df"] = rating_df
            st.session_state["eval_ranking_df"] = ranking_df
            st.session_state["eval_k"] = eval_k

    if "eval_ranking_df" in st.session_state:
        rating_df = st.session_state["eval_rating_df"]
        ranking_df = st.session_state["eval_ranking_df"]
        k_used = st.session_state["eval_k"]
        fig_err, fig_rank = plot_evaluation_metrics_plotly(rating_df, ranking_df, k=k_used)

        col_r1, col_r2 = st.columns([1.0, 1.5])
        with col_r1:
            st.markdown("#### CF Rating Prediction Error (Lower is Better)")
            st.dataframe(rating_df, use_container_width=True, hide_index=True)
            st.plotly_chart(fig_err, use_container_width=True)
        with col_r2:
            st.markdown(f"#### Top-{k_used} Ranking Performance (Higher is Better)")
            st.dataframe(ranking_df, use_container_width=True, hide_index=True)
            st.plotly_chart(fig_rank, use_container_width=True)
    else:
        st.info("Click **Run Full Recommender Benchmark** above to compute live holdout evaluation metrics.")
