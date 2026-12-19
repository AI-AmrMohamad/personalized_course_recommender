# Personalized Course Recommendation Application

**Data Mining Final Project (2026/2027)**  
A complete, end-to-end Data Mining & Machine Learning application built on a **600-student university dataset** covering all four evaluation stages: **Raw Data Cleaning**, **Feature Engineering (Encoding & Scaling)**, **Before/After Exploration Visuals**, and **Combined Mining + CF + ML Algorithms**, delivered through both a **Streamlit Web App** and a **pre-executed Jupyter Notebook**.

---

## Grading Rubric Coverage

1. **Step 1 — Data Cleaning (Nulls, Duplicates, Outliers & Messy Strings):**  
   `src/data_generator.py` generates realistic **raw dirty CSVs** (`data/raw_courses.csv`, `data/raw_students.csv`, `data/raw_enrollments.csv`) containing missing values, exact duplicates, conflicting retake duplicates, out-of-range outliers (grades > 100 / < 0, ratings > 5, negative study hours), and inconsistent string casing. `src/preprocessing.py` (`clean_datasets`) cleans every issue and logs a full Before-vs-After audit report.
2. **Step 2 — Feature Engineering, Encoding & Scaling:**  
   `engineer_and_prepare_features` derives domain features (`engagement_index`, `academic_standing`, per-student `avg_course_grade`, `grade_std`, `pass_rate`, `prereq_count`), applies **Ordinal Encoding** + **One-Hot Encoding**, and compares **StandardScaler** (Z-score) vs. **MinMaxScaler** (`[0, 1]`).
3. **Step 3 — Visuals Before & After Preparation:**  
   `src/visualizations.py` provides both **Phase 1 (Raw Exploration)** charts (null counts, raw outlier boxplots, messy labels) and **Phase 2 (Post-Preparation)** charts (Before/After cleaning audit, Scaling comparison, engineered correlation matrix, K-Means PCA clusters, and course co-enrollment heatmap).
4. **Step 4 — Combined Data Mining + Machine Learning + Recommender Algorithms:**
   - **Data Mining:** Apriori & FP-Growth Association Rules + runtime benchmark (`src/association_mining.py`)
   - **Unsupervised ML:** K-Means Student Behavioral Clustering + PCA + Silhouette Score (`src/recommender.py`)
   - **Collaborative Filtering:** Vectorized User-Based CF, Item-Based CF & SVD Matrix Factorization (`src/collaborative_filtering.py`)
   - **Supervised ML:** Random Forest Regressor vs. Ridge Regression predicting expected course grades (`RMSE`, `MAE`, `R²`, Feature Importances)
   - **Hybrid Recommender & 3-Semester Learning Path:** Combines SVD + FP-Growth + Random Forest ML Grade + Profile Fit with prerequisite validation and explainable recommendation cards.

---

## Folder Structure

```text
personalized_course_recommender/
├── data/
│   ├── raw_courses.csv / raw_students.csv / raw_enrollments.csv  # Raw dirty inputs (600+ rows / 6,700+ rows)
│   ├── courses.csv / students.csv / enrollments.csv              # Cleaned outputs
│   ├── students_engineered.csv                                   # Derived behavioral & academic features
│   └── students_scaled_encoded.csv                               # StandardScaled + One-Hot model-ready matrix
├── notebooks/
│   └── course_recommendation_analysis.ipynb                      # Pre-executed end-to-end notebook (all 4 steps)
├── src/
│   ├── __init__.py
│   ├── association_mining.py
│   ├── collaborative_filtering.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── recommender.py
│   └── visualizations.py
├── tests/
│   ├── __init__.py
│   ├── test_association_mining.py
│   ├── test_collaborative_filtering.py
│   ├── test_data_pipeline.py
│   └── test_recommender.py
├── .gitignore
├── README.md
├── app.py                                                        # 6-tab Streamlit application
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

```bash
conda activate course-rec
pip install -r requirements.txt

# 1. Run all unit tests
pytest

# 2. Launch the 6-tab Streamlit app
streamlit run app.py

# 3. Open the pre-executed Jupyter Notebook
jupyter notebook notebooks/course_recommendation_analysis.ipynb
```
