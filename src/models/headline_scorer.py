"""
Headline Scoring Model for Hacker News.

Predicts a composite score for HN headlines based on:
  1. total_votes  – predicted final point count (regression)
  2. velocity     – predicted points-per-hour in the first 48 h

Both sub-scores are normalised to [0, 1] and combined into a single
headline_score (0–100).  The model is trained on Algolia historical data
and validated with time-based train/test splitting and k-fold CV.
"""

from __future__ import annotations

import re
import string
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from xgboost import XGBRegressor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TECH_KEYWORDS = {
    "ai", "ml", "llm", "gpt", "python", "rust", "go", "java", "javascript",
    "typescript", "react", "linux", "kubernetes", "docker", "api", "gpu",
    "open", "source", "database", "cloud", "startup", "github", "openai",
    "google", "apple", "microsoft", "meta", "amazon", "aws", "data",
    "neural", "model", "algorithm", "software", "hardware", "crypto",
    "blockchain", "web", "mobile", "ios", "android", "security", "privacy",
}

VELOCITY_WINDOW_HOURS = 48   # proxy velocity window
SCORE_WEIGHTS = {"votes": 0.6, "velocity": 0.4}   # composite blend


# ---------------------------------------------------------------------------
# Title feature extraction
# ---------------------------------------------------------------------------

def extract_title_features(titles: pd.Series) -> pd.DataFrame:
    """Convert raw title strings into a numeric feature matrix."""
    features: dict[str, list] = {
        "word_count": [],
        "char_count": [],
        "avg_word_len": [],
        "has_question": [],
        "has_exclamation": [],
        "has_colon": [],
        "has_number": [],
        "has_year": [],
        "has_quotes": [],
        "has_parens": [],
        "has_percent": [],
        "is_show_hn": [],
        "is_ask_hn": [],
        "is_tell_hn": [],
        "starts_with_verb_keyword": [],
        "tech_keyword_count": [],
        "uppercase_ratio": [],
        "title_case_ratio": [],
        "first_word_len": [],
        "ends_with_punctuation": [],
        "has_hyphen": [],
        "num_commas": [],
        "has_dollar": [],
        "word_count_bracket": [],  # 0: 1-4, 1: 5-8, 2: 9-12, 3: 13+
        "num_unique_words_ratio": [],
    }

    verb_starts = {
        "show", "ask", "tell", "how", "why", "what", "who", "when", "where",
        "announcing", "introducing", "building", "launching", "releasing",
        "we", "i", "our",
    }

    for title in titles:
        if not isinstance(title, str):
            title = ""

        words = title.split()
        word_count = len(words)
        char_count = len(title)
        lower = title.lower()
        lower_words = set(lower.split())

        features["word_count"].append(word_count)
        features["char_count"].append(char_count)
        avg_wl = np.mean([len(w.strip(string.punctuation)) for w in words]) if words else 0
        features["avg_word_len"].append(avg_wl)
        features["has_question"].append(int("?" in title))
        features["has_exclamation"].append(int("!" in title))
        features["has_colon"].append(int(":" in title))
        features["has_number"].append(int(bool(re.search(r"\d", title))))
        features["has_year"].append(int(bool(re.search(r"\b(19|20)\d{2}\b", title))))
        features["has_quotes"].append(int('"' in title or "'" in title or "\u2018" in title or "\u201c" in title))
        features["has_parens"].append(int("(" in title or "[" in title))
        features["has_percent"].append(int("%" in title))
        features["is_show_hn"].append(int(lower.startswith("show hn")))
        features["is_ask_hn"].append(int(lower.startswith("ask hn")))
        features["is_tell_hn"].append(int(lower.startswith("tell hn")))
        first_word = words[0].lower().strip(string.punctuation) if words else ""
        features["starts_with_verb_keyword"].append(int(first_word in verb_starts))
        tech_count = len(lower_words & TECH_KEYWORDS)
        features["tech_keyword_count"].append(tech_count)

        # uppercase ratio among alpha chars
        alpha_chars = [c for c in title if c.isalpha()]
        up_ratio = sum(c.isupper() for c in alpha_chars) / len(alpha_chars) if alpha_chars else 0
        features["uppercase_ratio"].append(up_ratio)

        # title case: fraction of words starting with uppercase
        if words:
            tc = sum(w[0].isupper() for w in words if w) / word_count
        else:
            tc = 0
        features["title_case_ratio"].append(tc)

        features["first_word_len"].append(len(first_word))
        features["ends_with_punctuation"].append(int(title.endswith((".", "!", "?", ")"))))
        features["has_hyphen"].append(int("-" in title))
        features["num_commas"].append(title.count(","))
        features["has_dollar"].append(int("$" in title))

        # word count bracket
        if word_count <= 4:
            bracket = 0
        elif word_count <= 8:
            bracket = 1
        elif word_count <= 12:
            bracket = 2
        else:
            bracket = 3
        features["word_count_bracket"].append(bracket)

        unique_ratio = len(set(w.lower() for w in words)) / word_count if word_count else 0
        features["num_unique_words_ratio"].append(unique_ratio)

    return pd.DataFrame(features)


# ---------------------------------------------------------------------------
# Target engineering
# ---------------------------------------------------------------------------

def compute_velocity(df: pd.DataFrame, window_hours: int = VELOCITY_WINDOW_HOURS) -> pd.Series:
    """
    Velocity proxy: points / min(age_hours, window_hours).

    For posts older than `window_hours`, this is points per hour over the
    window.  For newer posts the denominator is the actual age so we don't
    inflate the metric.
    """
    now_ts = pd.Timestamp.utcnow().timestamp()
    age_hours = (now_ts - df["created_at_i"]) / 3600
    denom = age_hours.clip(lower=1, upper=window_hours)
    return df["points"] / denom


def build_composite_score(
    votes_norm: np.ndarray,
    velocity_norm: np.ndarray,
    w_votes: float = SCORE_WEIGHTS["votes"],
    w_vel: float = SCORE_WEIGHTS["velocity"],
) -> np.ndarray:
    """Weighted combination mapped to 0-100."""
    return (w_votes * votes_norm + w_vel * velocity_norm) * 100


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def _pct_rank_norm(series: pd.Series) -> np.ndarray:
    """Percentile rank normalisation → [0, 1]."""
    return series.rank(pct=True).values


# ---------------------------------------------------------------------------
# Model classes
# ---------------------------------------------------------------------------

class HeadlineScorer:
    """
    Trains two XGBoost regressors (vote_model, velocity_model) on title
    features and merges predictions into a headline_score (0–100).

    Usage
    -----
    scorer = HeadlineScorer()
    scorer.fit(df)               # df must have 'title', 'points', 'created_at_i'
    report = scorer.evaluate()   # dict of metrics
    scores = scorer.predict_titles(["Show HN: My cool project"])
    """

    def __init__(
        self,
        xgb_params: dict | None = None,
        test_size: float = 0.2,
        n_cv_folds: int = 5,
        velocity_window_hours: int = VELOCITY_WINDOW_HOURS,
    ):
        self.test_size = test_size
        self.n_cv_folds = n_cv_folds
        self.velocity_window_hours = velocity_window_hours
        self._xgb_params = xgb_params or {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbosity": 0,
        }

        # set after fit()
        self.vote_model: XGBRegressor | None = None
        self.velocity_model: XGBRegressor | None = None
        self.ridge_vote: Pipeline | None = None
        self.ridge_velocity: Pipeline | None = None
        self.feature_names_: list[str] = []
        self._train_vote_95: float = 0.0
        self._train_vel_95: float = 0.0
        self._metrics: dict = {}

    # ------------------------------------------------------------------
    # Feature & target preparation
    # ------------------------------------------------------------------

    def _prepare(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        X = extract_title_features(df["title"])
        y_votes = df["points"].clip(upper=1000).values
        y_vel = compute_velocity(df, self.velocity_window_hours).clip(upper=200).values
        return X, pd.Series(y_votes), pd.Series(y_vel)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "HeadlineScorer":
        """Train on Algolia dataframe (requires 'title', 'points', 'created_at_i')."""
        df = df.dropna(subset=["title", "points", "created_at_i"]).copy()
        df = df[df["points"] > 0].reset_index(drop=True)

        X, y_votes, y_vel = self._prepare(df)
        self.feature_names_ = list(X.columns)

        # ---- time-based train / test split (older posts = train) --------
        split_idx = int(len(df) * (1 - self.test_size))
        df_sorted = df.sort_values("created_at_i").reset_index(drop=True)
        X_sorted, _, _ = self._prepare(df_sorted)
        y_votes_sorted = pd.Series(df_sorted["points"].clip(upper=1000).values)
        y_vel_sorted = compute_velocity(df_sorted, self.velocity_window_hours).clip(upper=200)

        X_tr, X_te = X_sorted.iloc[:split_idx], X_sorted.iloc[split_idx:]
        yv_tr, yv_te = y_votes_sorted.iloc[:split_idx], y_votes_sorted.iloc[split_idx:]
        yvel_tr, yvel_te = y_vel_sorted.iloc[:split_idx], y_vel_sorted.iloc[split_idx:]

        # store 95th-percentile of training targets for normalisation
        self._train_vote_95 = float(np.percentile(yv_tr, 95))
        self._train_vel_95 = float(np.percentile(yvel_tr, 95))

        # ---- XGBoost models ----
        self.vote_model = XGBRegressor(**self._xgb_params)
        self.vote_model.fit(X_tr, yv_tr)

        self.velocity_model = XGBRegressor(**self._xgb_params)
        self.velocity_model.fit(X_tr, yvel_tr)

        # ---- Ridge baselines ----
        self.ridge_vote = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=1.0))])
        self.ridge_vote.fit(X_tr, yv_tr)

        self.ridge_velocity = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=1.0))])
        self.ridge_velocity.fit(X_tr, yvel_tr)

        # ---- evaluate ----
        self._metrics = self._compute_metrics(X_te, yv_te, yvel_te)

        # ---- cross-validation on full training set ----
        self._metrics["cv"] = self._cross_validate(X_sorted, y_votes_sorted, y_vel_sorted)

        return self

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _compute_metrics(
        self,
        X_te: pd.DataFrame,
        yv_te: pd.Series,
        yvel_te: pd.Series,
    ) -> dict:
        pv_xgb = np.clip(self.vote_model.predict(X_te), 0, None)
        pvel_xgb = np.clip(self.velocity_model.predict(X_te), 0, None)
        pv_ridge = np.clip(self.ridge_vote.predict(X_te), 0, None)
        pvel_ridge = np.clip(self.ridge_velocity.predict(X_te), 0, None)

        def metrics(y_true, y_pred, label):
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            rho, _ = spearmanr(y_true, y_pred)
            return {f"{label}_mae": mae, f"{label}_rmse": rmse,
                    f"{label}_r2": r2, f"{label}_spearman": rho}

        m = {}
        m.update(metrics(yv_te, pv_xgb, "xgb_votes"))
        m.update(metrics(yvel_te, pvel_xgb, "xgb_velocity"))
        m.update(metrics(yv_te, pv_ridge, "ridge_votes"))
        m.update(metrics(yvel_te, pvel_ridge, "ridge_velocity"))
        m["n_test"] = len(yv_te)
        return m

    def _cross_validate(
        self,
        X: pd.DataFrame,
        y_votes: pd.Series,
        y_vel: pd.Series,
        n_folds: int | None = None,
    ) -> dict:
        n_folds = n_folds or self.n_cv_folds
        kf = KFold(n_splits=n_folds, shuffle=False)
        fold_r2_votes, fold_r2_vel, fold_spear_votes, fold_spear_vel = [], [], [], []

        for tr_idx, te_idx in kf.split(X):
            Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
            yvtr, yvte = y_votes.iloc[tr_idx], y_votes.iloc[te_idx]
            yvltr, yvlte = y_vel.iloc[tr_idx], y_vel.iloc[te_idx]

            m = XGBRegressor(**self._xgb_params)
            m.fit(Xtr, yvtr)
            pred_v = np.clip(m.predict(Xte), 0, None)
            fold_r2_votes.append(r2_score(yvte, pred_v))
            rho, _ = spearmanr(yvte, pred_v)
            fold_spear_votes.append(rho)

            m2 = XGBRegressor(**self._xgb_params)
            m2.fit(Xtr, yvltr)
            pred_vel = np.clip(m2.predict(Xte), 0, None)
            fold_r2_vel.append(r2_score(yvlte, pred_vel))
            rho2, _ = spearmanr(yvlte, pred_vel)
            fold_spear_vel.append(rho2)

        return {
            "cv_r2_votes_mean": float(np.mean(fold_r2_votes)),
            "cv_r2_votes_std": float(np.std(fold_r2_votes)),
            "cv_r2_velocity_mean": float(np.mean(fold_r2_vel)),
            "cv_r2_velocity_std": float(np.std(fold_r2_vel)),
            "cv_spearman_votes_mean": float(np.mean(fold_spear_votes)),
            "cv_spearman_velocity_mean": float(np.mean(fold_spear_vel)),
            "n_folds": n_folds,
        }

    def evaluate(self) -> dict:
        """Return the metrics dict produced during fit()."""
        if not self._metrics:
            raise RuntimeError("Call fit() before evaluate().")
        return self._metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score rows in df (must have 'title').

        Returns a DataFrame with columns:
          pred_votes, pred_velocity, votes_norm, velocity_norm, headline_score
        """
        if self.vote_model is None:
            raise RuntimeError("Call fit() first.")
        X = extract_title_features(df["title"])
        pred_v = np.clip(self.vote_model.predict(X), 0, None)
        pred_vel = np.clip(self.velocity_model.predict(X), 0, None)

        votes_norm = np.clip(pred_v / max(self._train_vote_95, 1), 0, 1)
        vel_norm = np.clip(pred_vel / max(self._train_vel_95, 1), 0, 1)
        score = build_composite_score(votes_norm, vel_norm)

        return pd.DataFrame({
            "title": df["title"].values,
            "pred_votes": pred_v.round(1),
            "pred_velocity": pred_vel.round(3),
            "votes_norm": votes_norm.round(4),
            "velocity_norm": vel_norm.round(4),
            "headline_score": score.round(1),
        })

    def predict_titles(self, titles: list[str]) -> pd.DataFrame:
        """Convenience wrapper for a list of raw title strings."""
        return self.predict(pd.DataFrame({"title": titles}))

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def feature_importance(self) -> pd.DataFrame:
        """Return XGBoost vote-model feature importance."""
        if self.vote_model is None:
            raise RuntimeError("Call fit() first.")
        imp = self.vote_model.feature_importances_
        return (
            pd.DataFrame({"feature": self.feature_names_, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
