"""
Personalized Course Recommendation Application (Streamlit Web Interface)
Data Mining Final Project — Association Rule Mining (Apriori & FP-Growth) + Collaborative Filtering
"""

import streamlit as st
import pandas as pd

from src.data_generator import generate_datasets, get_default_data_dir, TRACKS, LEARNING_STYLES
from src.preprocessing import (
    load_data,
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
from src.recommender import HybridCourseRecommender, evaluate_all_models
from src.visualizations import (
    plot_association_rules_plotly,
    plot_apriori_vs_fpgrowth_plotly,
    plot_top_courses_plotly,
    plot_learning_behavior_plotly,
    plot_grade_distribution_plotly,
    plot_coenrollment_heatmap_plotly,
    plot_evaluation_metrics_plotly,
)

# =========================================================
# Page Config & Custom CSS
# =========================================================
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
        padding: 16px 18px;
        margin-bottom: 12px;
        color: #1e293b;
    }
    .course-title { font-size: 1.08rem; font-weight: 700; color: #1e1b4b; margin-bottom: 4px; }
    .course-meta { font-size: 0.88rem; color: #475569; margin-bottom: 8px; }
    .course-reason {
        font-size: 0.87rem; color: #312e81; background: #ffffff;
        padding: 8px 10px; border-radius: 6px; border: 1px solid #e0e7ff;
    }
    .badge {
        display: inline-block; padding: 2px 9px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 6px;
    }
    .badge-score { background: #4f46e5; color: #ffffff; }
    .badge-track { background: #dbeafe; color: #1e40af; }
    .badge-diff  { background: #fef3c7; color: #92400e; }
    .badge-ready { background: #dcfce7; color: #166534; }
    .badge-warn  { background: #fee2e2; color: #991b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_datasets():
    return load_data()


@st.cache_resource(show_spinner=False)
def train_core_models(courses_df, enrollments_df):
    all_courses = list(courses_df["course_id"])
    ui_matrix = build_user_item_matrix(enrollments_df, value_col="rating", all_courses=all_courses)
    basket = build_transaction_basket(enrollments_df, min_grade=65.0)

    user_cf = UserBasedCF(k_neighbors=20).fit(ui_matrix)
    item_cf = ItemBasedCF(k_neighbors=10).fit(ui_matrix)
    svd_cf = SVDRecommender(n_factors=8).fit(ui_matrix)

    arm_fp = mine_association_rules(
        basket, algorithm="fpgrowth", min_support=0.10, min_confidence=0.45, min_lift=1.05, max_len=3
    )
    return ui_matrix, basket, user_cf, item_cf, svd_cf, arm_fp


courses_df, students_df, enrollments_df = get_datasets()
course_name_map = dict(zip(courses_df["course_id"], courses_df["course_name"]))
ui_matrix, basket_df, user_cf, item_cf, svd_cf, default_arm = train_core_models(courses_df, enrollments_df)

# =========================================================
# Header & Sidebar
# =========================================================
st.title("🎓 Personalized Course Recommendation System")
st.caption(
    "Data Mining Final Project • Association Rule Mining (Apriori & FP-Growth) + "
    "Collaborative Filtering (User-CF, Item-CF, SVD) + Personalized Learning Paths"
)

with st.sidebar:
    st.header("⚙️ Recommender Settings")
    engine_choice = st.selectbox(
        "Recommendation Engine",
        [
            "Hybrid (SVD + FP-Growth + Profile)",
            "SVD Matrix Factorization",
            "User-Based Collaborative Filtering",
            "Item-Based Collaborative Filtering",
            "Association Rules (FP-Growth)",
        ],
    )
    top_k = st.slider("Number of Recommendations (Top-K)", 3, 12, 6)
    enforce_prereqs = st.checkbox("Enforce Course Prerequisites", value=True)

    st.divider()
    st.subheader("Hybrid Weights")
    w_cf = st.slider("Collaborative Filtering Weight", 0.0, 1.0, 0.45, 0.05)
    w_rules = st.slider("Association Rules Weight", 0.0, 1.0, 0.25, 0.05)
    w_profile = st.slider("Interests & Behavior Weight", 0.0, 1.0, 0.30, 0.05)

    st.divider()
    summary = compute_dataset_summary(courses_df, students_df, enrollments_df)
    st.markdown(
        f"""
        **Dataset Snapshot**
        - Students: `{summary['n_students']}`
        - Courses: `{summary['n_courses']}`
        - Enrollments: `{summary['n_enrollments']}`
        - Matrix Sparsity: `{summary['sparsity_pct']}%`
        - Rule Mining Engine: `{default_arm['backend']}`
        """
    )

# =========================================================
# Main Tabs
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎯 Course Recommender & Learning Path",
        "🔗 Association Rules (Apriori vs FP-Growth)",
        "📊 Exploratory Data Analysis",
        "📈 Model Evaluation & Benchmarks",
        "📂 Dataset Explorer",
    ]
)

with tab1:
    profile_mode = st.radio(
        "Choose Student Input Mode:",
        ["Select Existing Student", "Create Custom / New Student Profile"],
        horizontal=True,
    )

    student_id, course_ratings, completed_courses, student_profile = None, None, set(), {}

    if profile_mode == "Select Existing Student":
        col_sel, col_info = st.columns([1.1, 2.2])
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

        with col_info:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cumulative GPA", f"{student_profile['cumulative_gpa']:.2f} / 4.0")
            m2.metric("Primary Track", student_profile["primary_interest"])
            m3.metric("Learning Style", student_profile["learning_style"])
            m4.metric("Study Hours / Wk", f"{student_profile['study_hours_per_week']} hrs")

            with st.expander(f"View Completed Courses ({len(s_enroll)} courses)", expanded=False):
                st.dataframe(
                    s_enroll[["semester", "course_id", "course_name", "track", "numeric_grade", "letter_grade", "rating"]],
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.subheader("Build Your Student Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            p_interest = st.selectbox("Primary Interest Track", TRACKS, index=1)
            s_interest = st.selectbox("Secondary Interest Track", [t for t in TRACKS if t != p_interest], index=0)
        with c2:
            l_style = st.selectbox("Preferred Learning Style", LEARNING_STYLES, index=0)
            gpa_input = st.slider("Current Cumulative GPA", 1.5, 4.0, 3.3, 0.05)
        with c3:
            study_hrs = st.slider("Weekly Study Hours", 4, 30, 15)
            default_taken = ["CS101", "CS104", "CS105", "CS106"]
            selected_courses = st.multiselect(
                "Completed Courses",
                options=list(courses_df["course_id"]),
                default=[c for c in default_taken if c in list(courses_df["course_id"])],
                format_func=lambda c: f"{c} — {course_name_map.get(c, c)}",
            )

        course_ratings = {}
        if selected_courses:
            st.caption("Rate your satisfaction/performance (1–5) for completed courses:")
            cols = st.columns(min(4, len(selected_courses)))
            for idx, cid in enumerate(selected_courses):
                with cols[idx % len(cols)]:
                    course_ratings[cid] = st.slider(f"{cid}", 1.0, 5.0, 4.2, 0.5, key=f"rate_{cid}")

        completed_courses = set(selected_courses)
        student_profile = {
            "primary_interest": p_interest,
            "secondary_interest": s_interest,
            "learning_style": l_style,
            "cumulative_gpa": gpa_input,
            "study_hours_per_week": study_hrs,
        }

    engine_map = {
        "User-Based Collaborative Filtering": (user_cf, "cf_only"),
        "Item-Based Collaborative Filtering": (item_cf, "cf_only"),
        "SVD Matrix Factorization": (svd_cf, "cf_only"),
        "Association Rules (FP-Growth)": (svd_cf, "rules_only"),
        "Hybrid (SVD + FP-Growth + Profile)": (svd_cf, "hybrid"),
    }
    active_cf, mode = engine_map[engine_choice]

    recommender = HybridCourseRecommender(
        courses_df=courses_df, cf_model=active_cf, rules_df=default_arm["rules"],
        w_cf=w_cf, w_rules=w_rules, w_profile=w_profile,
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
            st.warning("No courses matched the current prerequisite filter.")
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
                            &nbsp; Pred. Rating: <b>{row['pred_rating']}/5.0</b> | Est. Grade: <b>{row['est_grade']}%</b>
                        </div>
                        <div class="course-reason"><b>Why recommended:</b> {row['explanation']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with st.expander("Score Breakdown Table"):
                st.dataframe(
                    recs_df[["course_id", "course_name", "track", "match_score", "cf_score", "rule_score", "profile_score", "pred_rating", "est_grade"]],
                    use_container_width=True,
                    hide_index=True,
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
                sem_table = pd.DataFrame(sem["courses"])[["course_id", "course_name", "track", "credits", "match_score"]]
                sem_table.columns = ["Code", "Course", "Track", "Cr", "Match %"]
                st.dataframe(sem_table, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Association Rule Mining: Apriori vs. FP-Growth")
    c1, c2, c3, c4 = st.columns(4)
    alg_choice = c1.selectbox("Algorithm", ["FP-Growth", "Apriori"])
    min_supp = c2.slider("Minimum Support", 0.05, 0.35, 0.12, 0.01)
    min_conf = c3.slider("Minimum Confidence", 0.25, 0.90, 0.50, 0.05)
    min_lift = c4.slider("Minimum Lift", 1.00, 2.50, 1.10, 0.05)

    arm_result = mine_association_rules(
        basket_df,
        algorithm="apriori" if alg_choice == "Apriori" else "fpgrowth",
        min_support=min_supp,
        min_confidence=min_conf,
        min_lift=min_lift,
        max_len=3,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Algorithm", alg_choice)
    k2.metric("Frequent Itemsets", len(arm_result["frequent_itemsets"]))
    k3.metric("Discovered Rules", len(arm_result["rules"]))
    k4.metric("Execution Time", f"{arm_result['runtime_sec'] * 1000:.2f} ms")

    rules_df = arm_result["rules"]
    if rules_df.empty:
        st.warning("No rules found at these thresholds. Try lowering Minimum Support or Confidence.")
    else:
        col_plot, col_bench = st.columns([1.35, 1.0])
        with col_plot:
            st.plotly_chart(plot_association_rules_plotly(rules_df), use_container_width=True)
        with col_bench:
            bench_df = benchmark_apriori_vs_fpgrowth(basket_df)
            st.plotly_chart(plot_apriori_vs_fpgrowth_plotly(bench_df), use_container_width=True)
        st.markdown("#### Top Discovered Course Association Rules")
        st.dataframe(format_rules_for_display(rules_df, course_name_map).head(40), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Exploratory Data Analysis (EDA)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Students", summary["n_students"])
    m2.metric("Total Courses", summary["n_courses"])
    m3.metric("Avg Numeric Grade", f"{summary['avg_grade']}%")
    m4.metric("Avg Student Rating", f"{summary['avg_rating']} / 5.0")

    merged = enrollments_df.merge(courses_df, on="course_id", how="left").merge(students_df, on="student_id", how="left")
    c1, c2 = st.columns(2)
    with c1:
        fig_pop, pop_df = plot_top_courses_plotly(merged, top_n=15)
        st.plotly_chart(fig_pop, use_container_width=True)
    with c2:
        st.plotly_chart(plot_learning_behavior_plotly(students_df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_grade_distribution_plotly(merged), use_container_width=True)
    with c4:
        st.plotly_chart(plot_coenrollment_heatmap_plotly(basket_df, list(pop_df["course_id"])), use_container_width=True)

with tab4:
    st.subheader("Offline Evaluation & Algorithm Comparison")
    st.write(
        "Evaluates all models on a per-student stratified holdout split using "
        "**RMSE & MAE** (rating prediction) and **Precision@K, Recall@K, F1@K, HitRate@K, NDCG@K**."
    )
    ec1, ec2, ec3 = st.columns([1, 1, 1.5])
    eval_k = ec1.slider("Evaluation Cutoff (K)", 3, 10, 5)
    test_ratio = ec2.slider("Holdout Test Ratio", 0.15, 0.35, 0.25, 0.05)

    if ec3.button("🚀 Run Full Evaluation Benchmark", type="primary", use_container_width=True):
        with st.spinner("Training models on split and computing metrics..."):
            rating_df, ranking_df = evaluate_all_models(courses_df, students_df, enrollments_df, k=eval_k, test_ratio=test_ratio, seed=42)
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
            st.markdown("#### 1. Rating Prediction Error (Lower is Better)")
            st.dataframe(rating_df, use_container_width=True, hide_index=True)
            st.plotly_chart(fig_err, use_container_width=True)
        with col_r2:
            st.markdown(f"#### 2. Top-{k_used} Ranking Performance (Higher is Better)")
            st.dataframe(ranking_df, use_container_width=True, hide_index=True)
            st.plotly_chart(fig_rank, use_container_width=True)
    else:
        st.info("Click **Run Full Evaluation Benchmark** above to compute live train/test metrics.")

with tab5:
    st.subheader("Dataset Explorer & Synthetic Data Generator")
    with st.expander("Regenerate Synthetic Dataset", expanded=False):
        gc1, gc2, gc3 = st.columns([1, 1, 1.5])
        new_n = gc1.number_input("Number of Students", 100, 1000, 300, 50)
        new_seed = gc2.number_input("Random Seed", 1, 9999, 42, 1)
        if gc3.button("Regenerate CSV Files", use_container_width=True):
            generate_datasets(output_dir=get_default_data_dir(), n_students=int(new_n), seed=int(new_seed))
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success(f"Regenerated dataset with {int(new_n)} students!")
            st.rerun()

    dtab1, dtab2, dtab3 = st.tabs(["Courses Catalog", "Students Profiles", "Enrollments History"])
    with dtab1: st.dataframe(courses_df, use_container_width=True, hide_index=True)
    with dtab2: st.dataframe(students_df, use_container_width=True, hide_index=True)
    with dtab3: st.dataframe(enrollments_df.head(500), use_container_width=True, hide_index=True)
