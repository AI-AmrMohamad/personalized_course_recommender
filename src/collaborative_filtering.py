"""
Collaborative Filtering Module.

Implements three classic Collaborative Filtering models:
  1. UserBasedCF (Mean-Centered Cosine Similarity, Top-K Neighbors)
  2. ItemBasedCF (Adjusted Item-Item Cosine Similarity, Top-K Neighbors)
  3. SVDRecommender (Truncated SVD Matrix Factorization with new-student folding-in)
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def _keep_top_k_positive(sim_matrix: np.ndarray, k: int) -> np.ndarray:
    """Retain only the top-k strictly positive similarity weights per row."""
    mat = np.where(sim_matrix > 0, sim_matrix, 0.0)
    n_cols = mat.shape[1]
    if k >= n_cols:
        return mat
    part_idx = np.argpartition(mat, -k, axis=1)[:, :-k]
    rows = np.arange(mat.shape[0])[:, None]
    mat[rows, part_idx] = 0.0
    return mat


class UserBasedCF:
    """User-Based Collaborative Filtering with mean-centering and top-K neighbors."""

    def __init__(self, k_neighbors: int = 20):
        self.k_neighbors = k_neighbors
        self.user_item = None
        self.user_means = None
        self.item_means = None
        self.centered_np = None
        self.rated_mask_np = None
        self.pred_matrix = None
        self.global_mean = 3.5

    def fit(self, user_item_matrix: pd.DataFrame):
        self.user_item = user_item_matrix.copy()
        arr = self.user_item.to_numpy(dtype=float)
        self.global_mean = float(np.nanmean(arr)) if not np.isnan(arr).all() else 3.5
        self.user_means = self.user_item.mean(axis=1).fillna(self.global_mean)
        self.item_means = self.user_item.mean(axis=0).fillna(self.global_mean)

        self.rated_mask_np = (~np.isnan(arr)).astype(float)
        self.centered_np = np.where(np.isnan(arr), 0.0, arr - self.user_means.to_numpy()[:, None])

        sim = cosine_similarity(self.centered_np)
        np.fill_diagonal(sim, 0.0)
        top_sim = _keep_top_k_positive(sim, self.k_neighbors)

        numer = top_sim @ self.centered_np
        denom = top_sim @ self.rated_mask_np
        fallback = np.broadcast_to(self.item_means.to_numpy()[None, :], arr.shape)
        preds = np.where(
            denom > 1e-9,
            self.user_means.to_numpy()[:, None] + (numer / np.maximum(denom, 1e-9)),
            fallback,
        )
        self.pred_matrix = pd.DataFrame(
            np.clip(preds, 1.0, 5.0), index=self.user_item.index, columns=self.user_item.columns
        )
        return self

    def predict_for_student(self, student_id: str) -> pd.Series:
        if student_id not in self.pred_matrix.index:
            return self.item_means.copy()
        return self.pred_matrix.loc[student_id]

    def predict_for_new_profile(self, course_ratings: dict) -> pd.Series:
        if not course_ratings:
            return self.item_means.copy()
        vec = pd.Series(0.0, index=self.user_item.columns)
        valid = {c: r for c, r in course_ratings.items() if c in vec.index}
        if not valid:
            return self.item_means.copy()
        user_mean = float(np.mean(list(valid.values())))
        for c, r in valid.items():
            vec[c] = r - user_mean

        sims = cosine_similarity(vec.to_numpy().reshape(1, -1), self.centered_np)
        top_sim = _keep_top_k_positive(sims, self.k_neighbors)
        numer = (top_sim @ self.centered_np)[0]
        denom = (top_sim @ self.rated_mask_np)[0]
        preds = np.where(denom > 1e-9, user_mean + numer / np.maximum(denom, 1e-9), self.item_means.to_numpy())
        return pd.Series(np.clip(preds, 1.0, 5.0), index=self.user_item.columns)

    def recommend(self, student_id: str = None, course_ratings: dict = None, completed_courses: set = None, top_k: int = 10):
        if student_id is not None and student_id in self.pred_matrix.index and course_ratings is None:
            scores = self.predict_for_student(student_id)
            taken = set(self.user_item.loc[student_id].dropna().index)
        else:
            scores = self.predict_for_new_profile(course_ratings or {})
            taken = set((course_ratings or {}).keys())
        if completed_courses is not None:
            taken = taken | set(completed_courses)
        candidates = scores.drop(index=[c for c in taken if c in scores.index], errors="ignore")
        return candidates.sort_values(ascending=False).head(top_k)


class ItemBasedCF:
    """Item-Based Collaborative Filtering using adjusted item-item cosine similarity."""

    def __init__(self, k_neighbors: int = 10):
        self.k_neighbors = k_neighbors
        self.user_item = None
        self.item_means = None
        self.top_sim_T = None
        self.pred_matrix = None
        self.global_mean = 3.5

    def fit(self, user_item_matrix: pd.DataFrame):
        self.user_item = user_item_matrix.copy()
        arr = self.user_item.to_numpy(dtype=float)
        self.global_mean = float(np.nanmean(arr)) if not np.isnan(arr).all() else 3.5
        self.item_means = self.user_item.mean(axis=0).fillna(self.global_mean)
        user_means = self.user_item.mean(axis=1).fillna(self.global_mean).to_numpy()

        rated_mask = (~np.isnan(arr)).astype(float)
        filled = np.where(np.isnan(arr), 0.0, arr)
        centered = np.where(np.isnan(arr), 0.0, arr - user_means[:, None])

        sim = cosine_similarity(centered.T)
        np.fill_diagonal(sim, 0.0)
        self.top_sim_T = _keep_top_k_positive(sim, self.k_neighbors).T

        numer = filled @ self.top_sim_T
        denom = rated_mask @ self.top_sim_T
        fallback = np.broadcast_to(self.item_means.to_numpy()[None, :], arr.shape)
        preds = np.where(denom > 1e-9, numer / np.maximum(denom, 1e-9), fallback)
        self.pred_matrix = pd.DataFrame(
            np.clip(preds, 1.0, 5.0), index=self.user_item.index, columns=self.user_item.columns
        )
        return self

    def predict_for_student(self, student_id: str) -> pd.Series:
        if student_id not in self.pred_matrix.index:
            return self.item_means.copy()
        return self.pred_matrix.loc[student_id]

    def predict_for_new_profile(self, course_ratings: dict) -> pd.Series:
        if not course_ratings:
            return self.item_means.copy()
        r_vec = np.zeros(len(self.user_item.columns), dtype=float)
        m_vec = np.zeros(len(self.user_item.columns), dtype=float)
        col_idx = {c: i for i, c in enumerate(self.user_item.columns)}
        for c, r in course_ratings.items():
            if c in col_idx:
                r_vec[col_idx[c]] = float(r)
                m_vec[col_idx[c]] = 1.0
        numer = r_vec @ self.top_sim_T
        denom = m_vec @ self.top_sim_T
        preds = np.where(denom > 1e-9, numer / np.maximum(denom, 1e-9), self.item_means.to_numpy())
        return pd.Series(np.clip(preds, 1.0, 5.0), index=self.user_item.columns)

    def recommend(self, student_id: str = None, course_ratings: dict = None, completed_courses: set = None, top_k: int = 10):
        if student_id is not None and student_id in self.pred_matrix.index and course_ratings is None:
            scores = self.predict_for_student(student_id)
            taken = set(self.user_item.loc[student_id].dropna().index)
        else:
            scores = self.predict_for_new_profile(course_ratings or {})
            taken = set((course_ratings or {}).keys())
        if completed_courses is not None:
            taken = taken | set(completed_courses)
        candidates = scores.drop(index=[c for c in taken if c in scores.index], errors="ignore")
        return candidates.sort_values(ascending=False).head(top_k)


class SVDRecommender:
    """Matrix Factorization Collaborative Filtering using Truncated SVD."""

    def __init__(self, n_factors: int = 8):
        self.n_factors = n_factors
        self.user_item = None
        self.user_means = None
        self.global_mean = 3.5
        self.pred_matrix = None
        self.Vt = None
        self.sigma = None
        self.all_sigma = None

    def fit(self, user_item_matrix: pd.DataFrame):
        self.user_item = user_item_matrix.copy()
        arr = self.user_item.to_numpy(dtype=float)
        self.global_mean = float(np.nanmean(arr)) if not np.isnan(arr).all() else 3.5
        self.user_means = self.user_item.mean(axis=1).fillna(self.global_mean)

        centered = np.where(np.isnan(arr), 0.0, arr - self.user_means.to_numpy()[:, None])
        U, s, Vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.n_factors, len(s))
        reconstructed = np.clip((U[:, :k] * s[:k]) @ Vt[:k, :] + self.user_means.to_numpy()[:, None], 1.0, 5.0)

        self.all_sigma = s
        self.sigma = s[:k]
        self.Vt = Vt[:k, :]
        self.pred_matrix = pd.DataFrame(reconstructed, index=self.user_item.index, columns=self.user_item.columns)
        return self

    def predict_for_student(self, student_id: str) -> pd.Series:
        if student_id not in self.pred_matrix.index:
            return self.user_item.mean(axis=0).fillna(self.global_mean)
        return self.pred_matrix.loc[student_id]

    def predict_for_new_profile(self, course_ratings: dict) -> pd.Series:
        if not course_ratings:
            return self.user_item.mean(axis=0).fillna(self.global_mean)
        vec = pd.Series(0.0, index=self.user_item.columns)
        valid = {c: r for c, r in course_ratings.items() if c in vec.index}
        if not valid:
            return self.user_item.mean(axis=0).fillna(self.global_mean)
        user_mean = float(np.mean(list(valid.values())))
        for c, r in valid.items():
            vec[c] = r - user_mean
        reconstructed = np.clip(user_mean + ((vec.to_numpy() @ self.Vt.T) @ self.Vt), 1.0, 5.0)
        return pd.Series(reconstructed, index=self.user_item.columns)

    def recommend(self, student_id: str = None, course_ratings: dict = None, completed_courses: set = None, top_k: int = 10):
        if student_id is not None and student_id in self.pred_matrix.index and course_ratings is None:
            scores = self.predict_for_student(student_id)
            taken = set(self.user_item.loc[student_id].dropna().index)
        else:
            scores = self.predict_for_new_profile(course_ratings or {})
            taken = set((course_ratings or {}).keys())
        if completed_courses is not None:
            taken = taken | set(completed_courses)
        candidates = scores.drop(index=[c for c in taken if c in scores.index], errors="ignore")
        return candidates.sort_values(ascending=False).head(top_k)
