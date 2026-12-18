# Personalized Course Recommendation Application

**Data Mining Final Project (2026/2027)**  
A modular Python & Streamlit application that recommends personalized university courses and multi-semester learning paths based on previous grades, interests, completed courses, and learning behavior.

---

## Project Structure

```text
personalized_course_recommender/
├── data/
│   ├── courses.csv                     # 30 university courses across 5 tracks with prerequisites
│   ├── students.csv                    # 300 student profiles (GPA, interests, learning style, habits)
│   └── enrollments.csv                 # 3,214 historical enrollments with grades & ratings
├── notebooks/
│   └── course_recommendation_analysis.ipynb  # Complete pre-executed analysis & evaluation notebook
├── src/
│   ├── __init__.py
│   ├── association_mining.py           # Apriori & FP-Growth + runtime benchmark
│   ├── collaborative_filtering.py      # User-Based CF, Item-Based CF, and SVD Matrix Factorization
│   ├── data_generator.py               # Reproducible synthetic university dataset generator
│   ├── preprocessing.py                # Loading, cleaning, user-item matrix & basket builder
│   ├── recommender.py                  # Hybrid recommender, learning path planner & evaluation suite
│   └── visualizations.py               # Plotly (Streamlit) & Matplotlib/Seaborn (Notebook) charts
├── tests/
│   ├── __init__.py
│   ├── test_association_mining.py
│   ├── test_collaborative_filtering.py
│   ├── test_data_pipeline.py
│   └── test_recommender.py
├── .gitignore
├── README.md
├── app.py                              # 5-tab interactive Streamlit web interface
├── pyproject.toml                      # Project metadata & pytest pythonpath config
└── requirements.txt                    # Python dependencies
```

---

## Algorithms & Deliverables

1. **Association Rule Mining (`src/association_mining.py`)**: Compares **Apriori** and **FP-Growth** (`mlxtend` with an automatic pure-Python fallback) on Support, Confidence, Lift, Leverage, Conviction, and execution time.
2. **Collaborative Filtering (`src/collaborative_filtering.py`)**: Implements vectorized **User-Based CF**, **Item-Based CF**, and **SVD Matrix Factorization** (including cold-start folding-in for brand-new students).
3. **Hybrid Recommender & Learning Path (`src/recommender.py`)**: Blends CF + Association Rules + Student Profile Fit (interests, learning style, study hours, GPA), enforces prerequisites, generates *"Why recommended?"* explanations, and plans multi-semester schedules.
4. **Offline Evaluation (`src/recommender.py`)**: Per-student 25% holdout evaluation reporting **RMSE, MAE, Precision@K, Recall@K, F1@K, HitRate@K, and NDCG@K**.

---

## Quick Start

### 1. Install dependencies (recommended inside a Conda or virtual environment)
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit web application
```bash
streamlit run app.py
```

### 3. Open the Jupyter Notebook
```bash
jupyter notebook notebooks/course_recommendation_analysis.ipynb
```

### 4. Run the test suite
```bash
pytest
```
*(Pytest automatically discovers `src/` via `pythonpath = ["."]` in `pyproject.toml`.)*
