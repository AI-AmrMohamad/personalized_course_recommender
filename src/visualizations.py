"""
Visualization Module for BOTH Streamlit (Plotly) and Jupyter Notebooks (Matplotlib / Seaborn).

Explicitly separated into:
  1. Exploration Phase (Before Cleaning): missing value bars, raw outlier boxplots, messy raw distributions.
  2. After Preparation Phase: Before-vs-After Cleaning audit, Before-vs-After Scaling comparison,
     Engineered Feature Correlation Heatmap, K-Means PCA Student Personas, Post-Clean EDA & Co-Enrollment Heatmap.
  3. Modeling & Evaluation Phase: Association Rules + Apriori/FP-Growth benchmark, SVD Scree Plot,
     ML Feature Importances, Hybrid Score Decomposition, and Model Evaluation comparisons.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# 1. PLOTLY FIGURES (Streamlit app.py)
# =========================================================

def plot_missing_values_plotly(raw_students: pd.DataFrame, raw_enrollments: pd.DataFrame):
    s_nulls = raw_students.isna().sum()
    e_nulls = raw_enrollments.isna().sum()
    rows = []
    for col, cnt in s_nulls.items():
        if cnt > 0:
            rows.append({"Table": "raw_students.csv", "Column": col, "Missing Count": int(cnt), "Missing %": round(cnt / len(raw_students) * 100, 2)})
    for col, cnt in e_nulls.items():
        if cnt > 0:
            rows.append({"Table": "raw_enrollments.csv", "Column": col, "Missing Count": int(cnt), "Missing %": round(cnt / len(raw_enrollments) * 100, 2)})
    df = pd.DataFrame(rows).sort_values("Missing Count", ascending=False)
    return px.bar(
        df, x="Column", y="Missing Count", color="Table", text="Missing %",
        title="Raw Data Exploration: Missing Values (Nulls) Before Cleaning",
        labels={"Missing Count": "Null Cells"},
    )


def plot_cleaning_audit_plotly(summary_table: pd.DataFrame):
    issues = summary_table[summary_table["Check"].str.contains("Missing|Duplicate|Outlier", case=False)]
    melted = issues.melt(id_vars="Check", var_name="Stage", value_name="Issue Count")
    return px.bar(
        melted, x="Check", y="Issue Count", color="Stage", barmode="group",
        color_discrete_map={"Before Cleaning": "#ef4444", "After Cleaning": "#10b981"},
        title="Data Quality Audit: Issues Before vs. After Cleaning",
    )


def plot_raw_vs_clean_outliers_plotly(raw_enrollments: pd.DataFrame, clean_enrollments: pd.DataFrame):
    df = pd.concat([
        pd.DataFrame({"Stage": "Raw (Before Cleaning)", "Numeric Grade": raw_enrollments["numeric_grade"].dropna()}),
        pd.DataFrame({"Stage": "Cleaned (After Cleaning)", "Numeric Grade": clean_enrollments["numeric_grade"]}),
    ], ignore_index=True)
    return px.box(
        df, x="Stage", y="Numeric Grade", color="Stage",
        color_discrete_map={"Raw (Before Cleaning)": "#ef4444", "Cleaned (After Cleaning)": "#10b981"},
        title="Outlier Removal Check: Numeric Grade Distribution (Raw vs. Cleaned)",
    )


def plot_scaling_comparison_plotly(X_raw_num: pd.DataFrame, X_std_num: pd.DataFrame, X_mm_num: pd.DataFrame):
    cols = ["study_hours_per_week", "attendance_rate", "cumulative_gpa", "engagement_index"]
    raw_m = X_raw_num[cols].melt(var_name="Feature", value_name="Value").assign(Scale="1. Unscaled (Original)")
    std_m = X_std_num[cols].melt(var_name="Feature", value_name="Value").assign(Scale="2. StandardScaler (Z-Score)")
    mm_m = X_mm_num[cols].melt(var_name="Feature", value_name="Value").assign(Scale="3. MinMaxScaler ([0, 1])")
    combined = pd.concat([raw_m, std_m, mm_m], ignore_index=True)
    return px.box(
        combined, x="Feature", y="Value", color="Feature", facet_col="Scale",
        title="Feature Scaling Comparison: Original vs. StandardScaler vs. MinMaxScaler",
    ).update_yaxes(matches=None)


def plot_kmeans_pca_plotly(student_clusters_df: pd.DataFrame, silhouette: float):
    return px.scatter(
        student_clusters_df, x="pca_1", y="pca_2", color="persona",
        hover_data=["student_id", "student_name", "primary_interest", "cumulative_gpa", "engagement_index"],
        title=f"K-Means Student Personas (PCA 2D Projection | Silhouette Score = {silhouette:.3f})",
        labels={"pca_1": "Principal Component 1", "pca_2": "Principal Component 2"},
    )


def plot_engineered_corr_plotly(students_engineered: pd.DataFrame):
    cols = ["study_hours_per_week", "attendance_rate", "lms_engagement", "engagement_index", "cumulative_gpa", "avg_course_grade", "pass_rate", "avg_rating_given"]
    corr = students_engineered[cols].corr().round(2)
    return px.imshow(
        corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title="Post-Preparation Correlation Matrix (Engineered Behavioral & Academic Features)",
    )


def plot_top_courses_plotly(merged_df: pd.DataFrame, top_n: int = 15):
    pop_df = (
        merged_df.groupby(["course_id", "course_name", "track"], as_index=False)
        .agg(enrollments=("student_id", "count"), avg_grade=("numeric_grade", "mean"))
        .sort_values("enrollments", ascending=False)
        .head(top_n)
    )
    fig = px.bar(
        pop_df, x="course_id", y="enrollments", color="track", hover_data=["course_name", "avg_grade"],
        title=f"Top {top_n} Most Enrolled Courses by Track",
    )
    return fig, pop_df


def plot_grade_distribution_plotly(merged_df: pd.DataFrame):
    return px.box(merged_df, x="track", y="numeric_grade", color="difficulty", title="Cleaned Grade Distribution by Track & Difficulty")


def plot_coenrollment_heatmap_plotly(basket_df: pd.DataFrame, course_ids: list):
    return px.imshow(
        basket_df[course_ids].astype(int).corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title=f"Course Co-Enrollment Correlation Heatmap (Top {len(course_ids)} Courses)",
    )


def plot_association_rules_plotly(rules_df: pd.DataFrame):
    plot_df = rules_df.head(150).copy()
    plot_df["Rule"] = plot_df["antecedents"].apply(lambda x: ", ".join(sorted(x))) + " → " + plot_df["consequents"].apply(lambda x: ", ".join(sorted(x)))
    return px.scatter(
        plot_df, x="support", y="confidence", size="lift", color="lift",
        hover_name="Rule", color_continuous_scale="Viridis",
        title="Association Rules: Support vs. Confidence (Size & Color = Lift)",
    )


def plot_apriori_vs_fpgrowth_plotly(bench_df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bench_df["min_support"], y=bench_df["apriori_time_ms"], mode="lines+markers", name="Apriori (ms)"))
    fig.add_trace(go.Scatter(x=bench_df["min_support"], y=bench_df["fpgrowth_time_ms"], mode="lines+markers", name="FP-Growth (ms)"))
    fig.update_layout(
        title="Runtime Benchmark: Apriori vs. FP-Growth",
        xaxis_title="Minimum Support", yaxis_title="Execution Time (ms)",
        xaxis=dict(autorange="reversed"),
    )
    return fig


def plot_ml_feature_importance_plotly(feature_importance_df: pd.DataFrame):
    df = feature_importance_df.sort_values("Importance", ascending=True)
    return px.bar(
        df, x="Importance", y="Feature", orientation="h",
        title="Random Forest Grade Predictor — Feature Importances",
        color="Importance", color_continuous_scale="Blues",
    )


def plot_evaluation_metrics_plotly(rating_df: pd.DataFrame, ranking_df: pd.DataFrame, k: int):
    fig_err = px.bar(
        rating_df.melt(id_vars="Model", var_name="Metric", value_name="Error"),
        x="Model", y="Error", color="Metric", barmode="group",
        title="CF Rating Prediction Error (Lower is Better)",
    )
    fig_rank = px.bar(
        ranking_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
        x="Model", y="Score", color="Metric", barmode="group",
        title=f"Top-{k} Ranking Performance Across All Models (Higher is Better)",
    )
    return fig_err, fig_rank


# =========================================================
# 2. MATPLOTLIB / SEABORN FIGURES (Jupyter Notebook)
# =========================================================

def plot_raw_exploration_mpl(raw_students: pd.DataFrame, raw_enrollments: pd.DataFrame):
    """PHASE 1 VISUALS — Exploration BEFORE Cleaning (Nulls, Outliers & Messy Categories)."""
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    fig.suptitle("Phase 1 — Raw Data Exploration (BEFORE Cleaning)", fontsize=15, fontweight="bold", y=1.01)

    # 1. Missing values per column across raw tables
    nulls = pd.concat([
        raw_students.isna().sum().rename(lambda x: f"stu.{x}"),
        raw_enrollments.isna().sum().rename(lambda x: f"enr.{x}"),
    ])
    nulls = nulls[nulls > 0].sort_values(ascending=True)
    axes[0, 0].barh(nulls.index, nulls.values, color="#ef4444", alpha=0.85)
    axes[0, 0].set_title("Missing Values (Null Count) in Raw Tables")
    axes[0, 0].set_xlabel("Number of Null Cells")
    for idx, val in enumerate(nulls.values):
        axes[0, 0].text(val + 3, idx, str(val), va="center", fontsize=8.5, fontweight="bold")

    # 2. Raw study_hours_per_week showing impossible negative & >40 outliers
    sns.boxplot(x=raw_students["study_hours_per_week"].dropna(), color="#f97316", ax=axes[0, 1])
    axes[0, 1].axvline(0, color="crimson", linestyle="--", linewidth=1.3, label="Valid Min (0)")
    axes[0, 1].axvline(40, color="crimson", linestyle="--", linewidth=1.3, label="Valid Max (40)")
    axes[0, 1].set_title("Raw Study Hours / Week (Notice Outliers < 0 and > 40)")
    axes[0, 1].legend(fontsize=8)

    # 3. Raw numeric_grade showing impossible < 0 and > 100 outliers
    sns.histplot(raw_enrollments["numeric_grade"].dropna(), bins=35, color="#e11d48", kde=False, ax=axes[1, 0])
    axes[1, 0].axvline(0, color="black", linestyle="--", linewidth=1.3)
    axes[1, 0].axvline(100, color="black", linestyle="--", linewidth=1.3)
    axes[1, 0].set_title("Raw Numeric Grades (Notice Impossible Values < 0 and > 100)")
    axes[1, 0].set_xlabel("Raw Numeric Grade")

    # 4. Raw messy categorical casing in primary_interest
    messy_counts = raw_students["primary_interest"].fillna("<NULL>").value_counts().head(10)
    axes[1, 1].barh(messy_counts.index[::-1], messy_counts.values[::-1], color="#8b5cf6")
    axes[1, 1].set_title("Raw primary_interest Labels (Inconsistent Casing & Spaces)")
    axes[1, 1].set_xlabel("Row Count")

    plt.tight_layout()
    return fig


def plot_cleaning_audit_mpl(summary_table: pd.DataFrame, raw_enrollments: pd.DataFrame, clean_enrollments: pd.DataFrame):
    """Before vs. After Cleaning Audit Visuals."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    issues = summary_table[summary_table["Check"].str.contains("Missing|Duplicate|Outlier", case=False)]
    x = np.arange(len(issues))
    w = 0.38
    axes[0].bar(x - w / 2, issues["Before Cleaning"], width=w, color="#ef4444", label="Before Cleaning")
    axes[0].bar(x + w / 2, issues["After Cleaning"], width=w, color="#10b981", label="After Cleaning")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(issues["Check"], rotation=25, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Count of Issues")
    axes[0].set_title("Data Quality Issues: Before vs. After Cleaning")
    axes[0].legend()

    comp = pd.concat([
        pd.DataFrame({"Stage": "Raw Grades", "Grade": raw_enrollments["numeric_grade"].dropna()}),
        pd.DataFrame({"Stage": "Cleaned Grades", "Grade": clean_enrollments["numeric_grade"]}),
    ], ignore_index=True)
    sns.boxplot(data=comp, x="Stage", y="Grade", palette=["#ef4444", "#10b981"], ax=axes[1])
    axes[1].set_title("Numeric Grade Range: Raw Outliers vs. Cleaned Valid [48–100]")
    plt.tight_layout()
    return fig


def plot_after_preparation_mpl(prep: dict, clusterer, courses_df: pd.DataFrame, enrollments_df: pd.DataFrame):
    """PHASE 2 VISUALS — After Feature Engineering, Encoding & Scaling."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Phase 2 — After Feature Engineering, Encoding & Scaling", fontsize=15, fontweight="bold", y=1.01)

    # 1. Scaling comparison: Original vs StandardScaler vs MinMaxScaler
    cols = ["study_hours_per_week", "attendance_rate", "cumulative_gpa", "engagement_index"]
    raw_m = prep["X_raw_num"][cols].melt(var_name="Feature", value_name="Original")
    std_m = prep["X_std_num"][cols].melt(var_name="Feature", value_name="StandardScaled")
    mm_m = prep["X_mm_num"][cols].melt(var_name="Feature", value_name="MinMaxScaled")

    sns.boxplot(data=raw_m, x="Feature", y="Original", color="#94a3b8", ax=axes[0, 0])
    axes[0, 0].set_title("Before Scaling: Unscaled Numeric Features (Different Units)")
    axes[0, 0].tick_params(axis="x", rotation=18)

    scaled_both = pd.concat([
        std_m.rename(columns={"StandardScaled": "Value"}).assign(Scaler="StandardScaler (Z)"),
        mm_m.rename(columns={"MinMaxScaled": "Value"}).assign(Scaler="MinMaxScaler [0,1]"),
    ], ignore_index=True)
    sns.boxplot(data=scaled_both, x="Feature", y="Value", hue="Scaler", palette=["#4f46e5", "#10b981"], ax=axes[0, 1])
    axes[0, 1].set_title("After Scaling: StandardScaler (Mean=0, Std=1) vs. MinMaxScaler ([0,1])")
    axes[0, 1].tick_params(axis="x", rotation=18)

    # 2. Correlation Heatmap of Engineered Numerical Features
    corr_cols = ["study_hours_per_week", "attendance_rate", "lms_engagement", "engagement_index", "cumulative_gpa", "avg_course_grade", "pass_rate", "avg_rating_given"]
    corr = prep["students_engineered"][corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, annot_kws={"size": 7.5}, ax=axes[1, 0])
    axes[1, 0].set_title("Correlation Matrix of Engineered Student Features")
    axes[1, 0].tick_params(axis="x", rotation=35, labelsize=8)
    axes[1, 0].tick_params(axis="y", labelsize=8)

    # 3. K-Means Student Personas in 2D PCA Space
    sns.scatterplot(
        data=clusterer.student_clusters_df, x="pca_1", y="pca_2", hue="persona",
        palette="Set1", alpha=0.75, s=45, ax=axes[1, 1],
    )
    axes[1, 1].set_title(f"K-Means Student Personas on Scaled/Encoded Features (Silhouette={clusterer.silhouette:.3f})")
    axes[1, 1].set_xlabel("PCA Component 1")
    axes[1, 1].set_ylabel("PCA Component 2")
    axes[1, 1].legend(title="Persona", fontsize=8)

    plt.tight_layout()
    return fig


def plot_post_clean_curriculum_mpl(courses_df: pd.DataFrame, students_df: pd.DataFrame, enrollments_df: pd.DataFrame, basket_df: pd.DataFrame):
    """Post-cleaning curriculum EDA: Top Courses, Grade Distributions & Co-Enrollment Heatmap."""
    merged = enrollments_df.merge(courses_df, on="course_id", how="left").merge(students_df, on="student_id", how="left")
    pop_df = (
        merged.groupby(["course_id", "course_name", "track"], as_index=False)
        .agg(enrollments=("student_id", "count"), avg_grade=("numeric_grade", "mean"))
        .sort_values("enrollments", ascending=False)
        .head(15)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    sns.barplot(data=pop_df, x="course_id", y="enrollments", hue="track", dodge=False, ax=axes[0])
    axes[0].set_title("Top 15 Most Enrolled Courses (Cleaned Dataset, N=600 Students)")
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].legend(title="Track", fontsize=8)

    track_order = ["Core", "Data Science", "AI & ML", "Software Eng", "Cybersecurity"]
    sns.boxplot(
        data=merged, x="track", y="numeric_grade", hue="difficulty",
        order=track_order, hue_order=["Beginner", "Intermediate", "Advanced"], ax=axes[1],
    )
    axes[1].set_title("Cleaned Grade Distribution by Track & Difficulty")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(title="Difficulty", fontsize=8)
    plt.tight_layout()

    top15_ids = list(pop_df["course_id"])
    fig_heat, ax_h = plt.subplots(figsize=(10.2, 7.2))
    sns.heatmap(
        basket_df[top15_ids].astype(int).corr(), cmap="RdBu_r", vmin=-1, vmax=1,
        center=0, annot=True, fmt=".2f", annot_kws={"size": 7.5}, square=True, linewidths=0.4, ax=ax_h,
    )
    ax_h.set_title("Course Co-Enrollment Correlation Heatmap (Top 15 Courses)")
    plt.tight_layout()
    return fig, fig_heat


def plot_association_rules_mpl(rules_df: pd.DataFrame, bench_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    sc = axes[0].scatter(
        rules_df["support"], rules_df["confidence"], c=rules_df["lift"],
        s=np.clip(rules_df["lift"] * 28, 25, 160), cmap="viridis", alpha=0.65,
    )
    plt.colorbar(sc, ax=axes[0], label="Lift")
    axes[0].set_title("Association Rules: Support vs. Confidence (Color & Size = Lift)")
    axes[0].set_xlabel("Support")
    axes[0].set_ylabel("Confidence")

    axes[1].plot(bench_df["min_support"], bench_df["apriori_time_ms"], marker="o", linewidth=2.2, label="Apriori (ms)")
    axes[1].plot(bench_df["min_support"], bench_df["fpgrowth_time_ms"], marker="s", linewidth=2.2, label="FP-Growth (ms)")
    axes[1].invert_xaxis()
    axes[1].set_title("Runtime Benchmark: Apriori vs. FP-Growth (600 Students)")
    axes[1].set_xlabel("Minimum Support (decreasing →)")
    axes[1].set_ylabel("Execution Time (ms)")
    axes[1].legend()
    plt.tight_layout()
    return fig


def plot_svd_and_ml_mpl(svd_model, feature_importance_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

    # Left: SVD Scree Plot
    sigma = svd_model.all_sigma
    var_ratio = (sigma ** 2) / np.sum(sigma ** 2)
    cum_var = np.cumsum(var_ratio)
    k = svd_model.n_factors
    x = np.arange(1, len(sigma) + 1)
    axes[0].bar(x, var_ratio * 100, alpha=0.65, color="steelblue", label="Individual Variance (%)")
    axes[0].axvline(k, color="crimson", linestyle="--", linewidth=1.6, label=f"Chosen k = {k}")
    axes[0].set_xlabel("Latent Factor Index")
    axes[0].set_ylabel("Variance Explained (%)", color="steelblue")
    ax2 = axes[0].twinx()
    ax2.plot(x, cum_var * 100, color="darkorange", marker="o", markersize=3.5, linewidth=2, label="Cumulative (%)")
    ax2.set_ylabel("Cumulative Variance (%)", color="darkorange")
    ax2.set_ylim(0, 105)
    axes[0].set_title(f"SVD Scree Plot — Top {k} Factors Capture {cum_var[k - 1] * 100:.1f}% Variance")
    l1, lb1 = axes[0].get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    axes[0].legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8)

    # Right: Random Forest Feature Importances
    fi = feature_importance_df.sort_values("Importance", ascending=True)
    axes[1].barh(fi["Feature"], fi["Importance"], color="#4f46e5", alpha=0.85)
    axes[1].set_title("ML Random Forest Grade Predictor — Feature Importances")
    axes[1].set_xlabel("Relative Importance")

    plt.tight_layout()
    return fig


def plot_hybrid_breakdown_mpl(recs_df: pd.DataFrame, w_cf: float = 0.40, w_rules: float = 0.25, w_profile: float = 0.25, w_ml: float = 0.10):
    contrib = pd.DataFrame({
        "Course": recs_df["course_id"] + " — " + recs_df["course_name"].str.slice(0, 22),
        "CF": recs_df["cf_score"] * w_cf,
        "Rules": recs_df["rule_score"] * w_rules,
        "Profile": recs_df["profile_score"] * w_profile,
        "ML": recs_df["ml_score"] * w_ml,
    }).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.barh(contrib["Course"], contrib["CF"], label=f"SVD CF ({int(w_cf*100)}%)", color="#4f46e5")
    ax.barh(contrib["Course"], contrib["Rules"], left=contrib["CF"], label=f"FP-Growth Rules ({int(w_rules*100)}%)", color="#0ea5e9")
    ax.barh(contrib["Course"], contrib["Profile"], left=contrib["CF"] + contrib["Rules"], label=f"Profile Fit ({int(w_profile*100)}%)", color="#10b981")
    ax.barh(contrib["Course"], contrib["ML"], left=contrib["CF"] + contrib["Rules"] + contrib["Profile"], label=f"ML Grade ({int(w_ml*100)}%)", color="#f59e0b")
    ax.set_xlabel("Weighted Hybrid Match Score (0–100)")
    ax.set_title("Hybrid Recommendation Score Decomposition (Mining + CF + ML + Profile)")
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    return fig


def plot_evaluation_mpl(rating_df: pd.DataFrame, ranking_df: pd.DataFrame, k: int = 5):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    err_melt = rating_df.melt(id_vars="Model", var_name="Metric", value_name="Error")
    sns.barplot(data=err_melt, x="Model", y="Error", hue="Metric", ax=axes[0], palette=["#ef4444", "#f59e0b"])
    axes[0].set_title("CF Rating Prediction Error (Lower is Better)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Error (1–5 Rating Scale)")
    axes[0].tick_params(axis="x", rotation=15)
    for cont in axes[0].containers:
        axes[0].bar_label(cont, fmt="%.3f", fontsize=8.5, padding=2)

    rank_melt = ranking_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    sns.barplot(data=rank_melt, x="Model", y="Score", hue="Metric", ax=axes[1])
    axes[1].set_title(f"Top-{k} Ranking Performance Across All Models (Higher is Better)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Metric Score (0–1)")
    axes[1].set_ylim(0, 1.08)
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].legend(title="Metric", fontsize=8, ncol=3, loc="upper right")
    plt.tight_layout()
    return fig
