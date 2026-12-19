# Personalized Course Recommendation Application

**Data Mining Final Project (2026/2027) — Project 2**  
A focused, end-to-end Data Mining application built on a **600-student university dataset** covering every grading requirement using **only the requested Project 2 algorithms**: **Association Rule Mining (Apriori & FP-Growth)** and **Collaborative Filtering (User-Based CF, Item-Based CF, SVD Matrix Factorization)**.

---

## Grading Rubric Coverage

1. **Step 1 — Raw Data & Cleaning (Nulls, Duplicates, Outliers & Messy Strings):**  
   `src/data_generator.py` generates realistic **raw dirty CSVs** (`raw_courses.csv`, `raw_students.csv`, `raw_enrollments.csv`) with nulls, exact & retake duplicates, impossible outliers (grades > 100 / < 0, ratings > 5, negative study hours), and messy text casing. `src/preprocessing.py` (`clean_datasets`) fixes every issue and outputs a full Before-vs-After audit report.
2. **Step 2 — Feature Engineering, Encoding & Scaling:**  
   `engineer_and_prepare_features` creates derived features (`engagement_index`, `academic_standing`, per-student `avg_course_grade`, `grade_std`, `pass_rate`, `prereq_count`), applies **Ordinal Encoding** (`difficulty`, `academic_standing`) + **One-Hot Encoding** (`primary_interest`, `secondary_interest`, `learning_style`), and compares **StandardScaler** (Z-score) vs. **MinMaxScaler** (`[0, 1]`).
3. **Step 3 — Visuals Before & After Preparation:**  
   `src/visualizations.py` provides Phase 1 (raw nulls, outliers, messy labels) and Phase 2 (cleaning audit, before-vs-after scaling, engineered correlations, standing vs. engagement, cleaned grade distributions, and co-enrollment heatmap) charts in both Plotly (Streamlit) and Matplotlib/Seaborn (Notebook).
4. **Step 4 — Requested Project 2 Algorithms Only (Zero Unnecessary ML Bloat):**
   - **Association Rule Mining (`src/association_mining.py`):** **Apriori** and **FP-Growth** (`mlxtend` with verified pure-Python fallback) + Support, Confidence, Lift, Leverage, Conviction, and runtime benchmark.
   - **Collaborative Filtering (`src/collaborative_filtering.py`):** Vectorized **User-Based CF**, **Item-Based CF**, and **SVD Matrix Factorization** (with cold-start folding-in).
   - **Hybrid Recommender & 3-Semester Learning Path (`src/recommender.py`):** Combines CF (45%) + Association Rules (25%) + Prepared Profile Fit (30%) with prerequisite validation, *"Why recommended?"* explanations, and holdout evaluation (`RMSE`, `MAE`, `Precision@K`, `Recall@K`, `F1@K`, `HitRate@K`, `NDCG@K`).

---

## Quick Start

```bash
conda activate course-rec
pip install -r requirements.txt

# 1. Run unit tests
pytest

# 2. Launch the 6-tab Streamlit app
streamlit run app.py

# 3. Open the pre-executed Jupyter Notebook
jupyter notebook notebooks/course_recommendation_analysis.ipynb
```
