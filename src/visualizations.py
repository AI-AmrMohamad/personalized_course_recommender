"""
Visualization Utilities for both Streamlit (Plotly) and Jupyter Notebooks (Matplotlib/Seaborn).
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# Plotly Figures (Used in Streamlit app.py)
# =========================================================

def plot_association_rules_plotly(rules_df: pd.DataFrame):
    plot_df = rules_df.head(150).copy()
    plot_df["Rule"] = (
        plot_df["antecedents"].apply(lambda x: ", ".join(sorted(x)))
        + " → "
        + plot_df["consequents"].apply(lambda x: ", ".join(sorted(x)))
    )
    return px.scatter(
        plot_df,
        x="support",
        y="confidence",
        size="lift",
        color="lift",
        hover_name="Rule",
        color_continuous_scale="Viridis",
        title="Association Rules: Support vs. Confidence (Size & Color = Lift)",
        labels={"support": "Support", "confidence": "Confidence", "lift": "Lift"},
    )


def plot_apriori_vs_fpgrowth_plotly(bench_df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bench_df["min_support"], y=bench_df["apriori_time_ms"], mode="lines+markers", name="Apriori (ms)"
    ))
    fig.add_trace(go.Scatter(
        x=bench_df["min_support"], y=bench_df["fpgrowth_time_ms"], mode="lines+markers", name="FP-Growth (ms)"
    ))
    fig.update_layout(
        title="Runtime Benchmark: Apriori vs. FP-Growth",
        xaxis_title="Minimum Support",
        yaxis_title="Execution Time (ms)",
        xaxis=dict(autorange="reversed"),
    )
    return fig


def plot_top_courses_plotly(merged_df: pd.DataFrame, top_n: int = 15):
    pop_df = (
        merged_df.groupby(["course_id", "course_name", "track"], as_index=False)
        .agg(enrollments=("student_id", "count"), avg_grade=("numeric_grade", "mean"))
        .sort_values("enrollments", ascending=False)
        .head(top_n)
    )
    fig = px.bar(
        pop_df,
        x="course_id",
        y="enrollments",
        color="track",
        hover_data=["course_name", "avg_grade"],
        title=f"Top {top_n} Most Enrolled Courses by Track",
    )
    return fig, pop_df


def plot_learning_behavior_plotly(students_df: pd.DataFrame):
    return px.scatter(
        students_df,
        x="study_hours_per_week",
        y="cumulative_gpa",
        color="primary_interest",
        size="lms_engagement",
        hover_data=["student_name", "learning_style", "attendance_rate"],
        title="Learning Behavior: Study Hours & LMS Engagement vs. Cumulative GPA",
    )


def plot_grade_distribution_plotly(merged_df: pd.DataFrame):
    return px.box(
        merged_df,
        x="track",
        y="numeric_grade",
        color="difficulty",
        title="Grade Distribution by Track & Difficulty Level",
    )


def plot_coenrollment_heatmap_plotly(basket_df: pd.DataFrame, course_ids: list):
    co_mat = basket_df[course_ids].astype(int).corr()
    return px.imshow(
        co_mat,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"Course Co-Enrollment Correlation Heatmap (Top {len(course_ids)} Courses)",
    )


def plot_evaluation_metrics_plotly(rating_df: pd.DataFrame, ranking_df: pd.DataFrame, k: int):
    fig_err = px.bar(
        rating_df.melt(id_vars="Model", var_name="Metric", value_name="Error"),
        x="Model",
        y="Error",
        color="Metric",
        barmode="group",
        title="RMSE & MAE Comparison (CF Models — Lower is Better)",
    )
    fig_rank = px.bar(
        ranking_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title=f"Top-{k} Ranking Performance Across All Models (Higher is Better)",
    )
    return fig_err, fig_rank


# =========================================================
# Matplotlib / Seaborn Figures (Used in Jupyter Notebook)
# =========================================================

def plot_eda_dashboard_mpl(courses_df: pd.DataFrame, students_df: pd.DataFrame, enrollments_df: pd.DataFrame):
    sns.set_theme(style="whitegrid", palette="deep")
    merged_df = enrollments_df.merge(courses_df, on="course_id", how="left").merge(students_df, on="student_id", how="left")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Exploratory Data Analysis — University Course Dataset", fontsize=15, fontweight="bold", y=1.01)

    pop_df = (
        merged_df.groupby(["course_id", "course_name", "track"], as_index=False)
        .agg(enrollments=("student_id", "count"), avg_grade=("numeric_grade", "mean"))
        .sort_values("enrollments", ascending=False)
        .head(15)
    )
    sns.barplot(data=pop_df, x="course_id", y="enrollments", hue="track", dodge=False, ax=axes[0, 0])
    axes[0, 0].set_title("Top 15 Most Enrolled Courses by Track")
    axes[0, 0].tick_params(axis="x", rotation=40)
    axes[0, 0].legend(title="Track", fontsize=8, loc="upper right")

    axes[0, 1].scatter(
        students_df["study_hours_per_week"],
        students_df["cumulative_gpa"],
        c=pd.Categorical(students_df["primary_interest"]).codes,
        s=students_df["lms_engagement"] * 90,
        alpha=0.72,
        cmap="tab10",
        edgecolors="white",
        linewidth=0.5,
    )
    axes[0, 1].set_title("Study Hours vs. Cumulative GPA (Size = LMS Engagement)")
    axes[0, 1].set_xlabel("Study Hours / Week")
    axes[0, 1].set_ylabel("Cumulative GPA (0–4.0)")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=trk, markerfacecolor=plt.cm.tab10(i / 10), markersize=8)
        for i, trk in enumerate(sorted(students_df["primary_interest"].unique()))
    ]
    axes[0, 1].legend(handles=handles, title="Primary Track", fontsize=8)

    track_order = ["Core", "Data Science", "AI & ML", "Software Eng", "Cybersecurity"]
    sns.boxplot(
        data=merged_df, x="track", y="numeric_grade", hue="difficulty",
        order=track_order, hue_order=["Beginner", "Intermediate", "Advanced"], ax=axes[1, 0],
    )
    axes[1, 0].set_title("Grade Distribution by Track & Difficulty")
    axes[1, 0].tick_params(axis="x", rotation=18)
    axes[1, 0].legend(title="Difficulty", fontsize=8)

    style_summary = students_df.groupby("learning_style", as_index=False).agg(
        count=("student_id", "count"), avg_gpa=("cumulative_gpa", "mean")
    )
    bars = axes[1, 1].bar(style_summary["learning_style"], style_summary["avg_gpa"], color=sns.color_palette("muted", 4))
    axes[1, 1].set_ylim(0, 4.0)
    axes[1, 1].set_title("Average Cumulative GPA by Learning Style")
    axes[1, 1].set_ylabel("Average GPA")
    for bar, cnt, gpa in zip(bars, style_summary["count"], style_summary["avg_gpa"]):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, gpa + 0.08, f"{gpa:.2f}\n(n={cnt})", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    return fig, list(pop_df["course_id"])


def plot_coenrollment_heatmap_mpl(basket_df: pd.DataFrame, course_ids: list):
    co_corr = basket_df[course_ids].astype(int).corr()
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    sns.heatmap(
        co_corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7.5}, square=True, linewidths=0.4, ax=ax,
    )
    ax.set_title(f"Course Co-Enrollment Correlation Heatmap (Top {len(course_ids)} Courses)")
    plt.tight_layout()
    return fig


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
    axes[1].set_title("Runtime Benchmark: Apriori vs. FP-Growth")
    axes[1].set_xlabel("Minimum Support (decreasing →)")
    axes[1].set_ylabel("Execution Time (ms)")
    axes[1].legend()
    plt.tight_layout()
    return fig


def plot_svd_scree_mpl(svd_model):
    sigma = svd_model.all_sigma
    var_ratio = (sigma ** 2) / np.sum(sigma ** 2)
    cum_var = np.cumsum(var_ratio)
    k = svd_model.n_factors

    fig, ax1 = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(1, len(sigma) + 1)
    ax1.bar(x, var_ratio * 100, alpha=0.65, color="steelblue", label="Individual Variance (%)")
    ax1.axvline(k, color="crimson", linestyle="--", linewidth=1.6, label=f"Chosen k = {k}")
    ax1.set_xlabel("Latent Factor Index")
    ax1.set_ylabel("Variance Explained (%)", color="steelblue")
    ax2 = ax1.twinx()
    ax2.plot(x, cum_var * 100, color="darkorange", marker="o", markersize=4, linewidth=2, label="Cumulative Variance (%)")
    ax2.set_ylabel("Cumulative Variance (%)", color="darkorange")
    ax2.set_ylim(0, 105)
    ax1.set_title(f"SVD Scree Plot — First {k} Latent Factors Explain {cum_var[k - 1] * 100:.1f}% of Variance")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center right")
    plt.tight_layout()
    return fig


def plot_hybrid_breakdown_mpl(recs_df: pd.DataFrame, w_cf: float = 0.45, w_rules: float = 0.25, w_profile: float = 0.30):
    contrib = pd.DataFrame({
        "Course": recs_df["course_id"] + " — " + recs_df["course_name"].str.slice(0, 24),
        "CF": recs_df["cf_score"] * w_cf,
        "Rules": recs_df["rule_score"] * w_rules,
        "Profile": recs_df["profile_score"] * w_profile,
    }).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.barh(contrib["Course"], contrib["CF"], label=f"Collaborative Filtering ({int(w_cf*100)}%)", color="#4f46e5")
    ax.barh(contrib["Course"], contrib["Rules"], left=contrib["CF"], label=f"Association Rules ({int(w_rules*100)}%)", color="#0ea5e9")
    ax.barh(contrib["Course"], contrib["Profile"], left=contrib["CF"] + contrib["Rules"], label=f"Profile Fit ({int(w_profile*100)}%)", color="#10b981")
    ax.set_xlabel("Weighted Hybrid Match Score (0–100)")
    ax.set_title("Hybrid Score Decomposition — Top Recommended Courses")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


def plot_evaluation_mpl(rating_df: pd.DataFrame, ranking_df: pd.DataFrame, k: int = 5):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    err_melt = rating_df.melt(id_vars="Model", var_name="Metric", value_name="Error")
    sns.barplot(data=err_melt, x="Model", y="Error", hue="Metric", ax=axes[0], palette=["#ef4444", "#f59e0b"])
    axes[0].set_title("Rating Prediction Error — CF Models (Lower is Better)")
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
