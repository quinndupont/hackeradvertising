"""
run_headline_scorer.py
======================
Train and validate the HN headline scoring model.

Steps:
  1. Load (or fetch) Algolia historical story data
  2. Extract linguistic features from titles
  3. Train XGBoost regressors for votes and velocity
  4. Evaluate on held-out test set (time-based split)
  5. Run k-fold cross-validation
  6. Print metrics and feature importance
  7. Demo-score a set of example headlines

Usage:
  python run_headline_scorer.py [--months 12] [--fetch]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ensure repo root is on sys.path
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DATA_DIR
from src.models.headline_scorer import HeadlineScorer, compute_velocity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_or_fetch(months: int, force_fetch: bool) -> pd.DataFrame:
    cache = DATA_DIR / "algolia_stories.parquet"
    if cache.exists() and not force_fetch:
        print(f"Loading cached data from {cache}")
        return pd.read_parquet(cache)
    print(f"Fetching {months} months of Algolia data …")
    from src.data.algolia import pull_algolia_stories
    return pull_algolia_stories(months=months, output_path=cache)


def print_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_metrics(metrics: dict) -> None:
    print_section("Test-set metrics (time-based 80/20 split)")
    rows = []
    for model_tag in ("xgb", "ridge"):
        for target in ("votes", "velocity"):
            prefix = f"{model_tag}_{target}"
            rows.append({
                "Model": f"{model_tag.upper()} – {target}",
                "MAE": f"{metrics[f'{prefix}_mae']:.3f}",
                "RMSE": f"{metrics[f'{prefix}_rmse']:.3f}",
                "R²": f"{metrics[f'{prefix}_r2']:.4f}",
                "Spearman ρ": f"{metrics[f'{prefix}_spearman']:.4f}",
            })
    df_m = pd.DataFrame(rows)
    print(df_m.to_string(index=False))
    print(f"\nTest-set size: {metrics['n_test']:,} stories")


def print_cv(cv: dict) -> None:
    print_section(f"Cross-validation ({cv['n_folds']}-fold, no shuffle – chronological)")
    print(f"  Votes    R²: {cv['cv_r2_votes_mean']:.4f} ± {cv['cv_r2_votes_std']:.4f}")
    print(f"  Velocity R²: {cv['cv_r2_velocity_mean']:.4f} ± {cv['cv_r2_velocity_std']:.4f}")
    print(f"  Votes    Spearman: {cv['cv_spearman_votes_mean']:.4f}")
    print(f"  Velocity Spearman: {cv['cv_spearman_velocity_mean']:.4f}")


def print_feature_importance(scorer: HeadlineScorer, top_n: int = 15) -> None:
    print_section(f"Top-{top_n} features (XGBoost vote model)")
    fi = scorer.feature_importance().head(top_n)
    fi["importance_pct"] = (fi["importance"] * 100).round(2)
    print(fi[["feature", "importance_pct"]].to_string(index=False))


def print_dataset_stats(df: pd.DataFrame) -> None:
    print_section("Dataset statistics")
    vel = compute_velocity(df)
    print(f"  Stories:          {len(df):,}")
    print(f"  Date range:       {df['created_at'].min().date()} → {df['created_at'].max().date()}")
    print(f"  Median points:    {df['points'].median():.0f}")
    print(f"  95th-pct points:  {df['points'].quantile(0.95):.0f}")
    print(f"  Front page (≥50): {(df['points'] >= 50).mean()*100:.1f}%")
    print(f"  Median velocity:  {vel.median():.2f} pts/hr")
    print(f"  95th-pct velocity:{vel.quantile(0.95):.2f} pts/hr")


def demo_score(scorer: HeadlineScorer) -> None:
    print_section("Demo: scoring example headlines")
    examples = [
        "Show HN: I built a terminal-based RSS reader in Rust",
        "Ask HN: What tools do you use for personal knowledge management?",
        "OpenAI releases GPT-5 with 10x fewer hallucinations",
        "A brief history of the Unix shell",
        "I quit my job to work on an indie game and here is what I learned",
        "My side project made $0 after 6 months – here is the post-mortem",
        "How we scaled our Postgres database to 1 billion rows",
        "The unreasonable effectiveness of just showing up every day",
        "New Python packaging tool is 100x faster",
        "Ask HN: Who is hiring? (March 2026)",
        "Introducing Llama 4: open weights, context length of 1M tokens",
        "Why I switched from React to plain HTML and CSS",
        "Startup idea: yet another todo app",
        "Google fires 1,000 engineers",
        "Show HN: Open-source alternative to Notion written in Go",
    ]
    results = scorer.predict_titles(examples)
    results = results.sort_values("headline_score", ascending=False).reset_index(drop=True)
    results.index += 1
    results.columns = ["Title", "Pred Votes", "Pred Vel (pts/hr)",
                        "Votes Norm", "Vel Norm", "Score (0-100)"]
    # truncate long titles for display
    results["Title"] = results["Title"].str[:65]
    print(results[["Title", "Pred Votes", "Pred Vel (pts/hr)", "Score (0-100)"]].to_string())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train & validate HN headline scorer")
    parser.add_argument("--months", type=int, default=12, help="Months of history to use")
    parser.add_argument("--fetch", action="store_true", help="Force re-fetch from Algolia")
    parser.add_argument("--min-points", type=int, default=1,
                        help="Minimum points filter (removes spam/dead posts)")
    args = parser.parse_args()

    # 1. Load data
    df = load_or_fetch(args.months, args.fetch)
    if df.empty:
        print("ERROR: No data loaded. Run with --fetch to pull from Algolia.")
        sys.exit(1)

    # 2. Basic filter
    df = df[df["points"] >= args.min_points].reset_index(drop=True)
    df = df.dropna(subset=["title", "points", "created_at_i"])

    print_dataset_stats(df)

    # 3. Train
    print_section("Training headline scorer")
    scorer = HeadlineScorer(test_size=0.2, n_cv_folds=5)
    print("  Fitting models …")
    scorer.fit(df)
    print("  Done.")

    # 4. Metrics
    metrics = scorer.evaluate()
    print_metrics(metrics)
    print_cv(metrics["cv"])

    # 5. Feature importance
    print_feature_importance(scorer, top_n=15)

    # 6. Demo
    demo_score(scorer)

    # 7. Summary
    print_section("Summary")
    cv = metrics["cv"]
    print(f"  XGBoost vote R²  (CV): {cv['cv_r2_votes_mean']:.4f}")
    print(f"  XGBoost vel  R²  (CV): {cv['cv_r2_velocity_mean']:.4f}")
    print(f"  XGBoost vote Spearman: {cv['cv_spearman_votes_mean']:.4f}")
    print()
    print("  Composite headline_score = 0.6 × votes_norm + 0.4 × velocity_norm (×100)")
    print("  A score of 60+ indicates likely strong front-page performance.")
    print()


if __name__ == "__main__":
    main()
