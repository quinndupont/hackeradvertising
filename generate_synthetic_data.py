"""
generate_synthetic_data.py
==========================
Creates a realistic synthetic HN dataset for testing when the Algolia API
is unreachable.  Generates ~50 000 stories with plausible distributions of
points, velocity, and title types.

Usage:
  python generate_synthetic_data.py [--n 50000]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

rng = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Title templates
# ---------------------------------------------------------------------------

SHOW_HN_TEMPLATES = [
    "Show HN: I built {adj} {noun} in {lang}",
    "Show HN: {adj} open-source {noun} written in {lang}",
    "Show HN: {noun} – {adj} alternative to {product}",
    "Show HN: We built {noun} and got {n}k users in {m} months",
    "Show HN: My side project – {adj} {noun} for {audience}",
]

ASK_HN_TEMPLATES = [
    "Ask HN: What {noun} do you use for {task}?",
    "Ask HN: How do you manage {task}?",
    "Ask HN: Who is hiring? ({month} {year})",
    "Ask HN: Is {product} still relevant in {year}?",
    "Ask HN: Best {noun} for {task}?",
]

NEWS_TEMPLATES = [
    "{company} releases {product} with {n}x fewer {flaw}s",
    "How we scaled {noun} to {n} {unit}",
    "Why I switched from {product} to {lang}",
    "{lang} {n}.{m} released",
    "The {adj} effectiveness of {noun}",
    "{company} fires {n}% of workforce",
    "{n} things I learned building {noun}",
    "A {adj} introduction to {noun}",
    "I quit my job to build {noun} – here is what happened",
    "{noun} considered harmful",
    "{adj} {noun} in {n} lines of {lang}",
    "How {product} works under the hood",
    "New {noun} achieves {adj} {metric}",
    "The death of {noun}",
    "{company} acquires {product} for ${n}B",
    "Open-sourcing our {noun}",
    "{n} years of {noun}: lessons learned",
    "The hidden cost of {noun}",
    "We are {n}x {metric} than {product}",
    "Announcing {noun}: {adj} {noun2}",
]

ADJS = ["simple", "fast", "tiny", "minimal", "powerful", "open-source", "free",
        "new", "better", "modern", "lightweight", "blazing-fast", "beautiful",
        "practical", "unreasonable", "surprising", "elegant"]
NOUNS = ["terminal", "editor", "database", "API", "library", "tool", "framework",
         "service", "platform", "interface", "parser", "compiler", "OS", "shell",
         "language", "RSS reader", "note-taking app", "analytics system",
         "knowledge base", "search engine", "queue", "cache", "proxy"]
NOUNS2 = ["automation", "productivity", "infrastructure", "tooling", "platform"]
LANGS = ["Rust", "Go", "Python", "TypeScript", "Zig", "Elixir", "Julia", "C"]
PRODUCTS = ["Notion", "Slack", "JIRA", "GitHub", "VSCode", "Docker", "React",
            "Kubernetes", "Postgres", "Redis", "MongoDB", "AWS", "Heroku"]
COMPANIES = ["Google", "Apple", "Meta", "Microsoft", "OpenAI", "Anthropic",
             "Amazon", "Stripe", "Cloudflare", "Vercel", "Linear", "Figma"]
TASKS = ["personal knowledge management", "time tracking", "code review",
         "documentation", "monitoring", "log aggregation", "secrets management"]
AUDIENCES = ["developers", "solo founders", "teams", "researchers", "students"]
FLAWS = ["hallucination", "latency", "error", "bug", "regression"]
METRICS = ["throughput", "accuracy", "speed", "reliability", "uptime"]
UNITS = ["rows", "requests/s", "users", "events/day", "tokens/s"]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


def _fill(template: str) -> str:
    return template.format(
        adj=rng.choice(ADJS),
        noun=rng.choice(NOUNS),
        noun2=rng.choice(NOUNS2),
        lang=rng.choice(LANGS),
        product=rng.choice(PRODUCTS),
        company=rng.choice(COMPANIES),
        task=rng.choice(TASKS),
        audience=rng.choice(AUDIENCES),
        flaw=rng.choice(FLAWS),
        metric=rng.choice(METRICS),
        unit=rng.choice(UNITS),
        n=rng.integers(2, 200),
        m=rng.integers(1, 6),
        month=rng.choice(MONTHS),
        year=rng.integers(2023, 2027),
    )


def generate_title(kind: str) -> str:
    if kind == "show":
        return _fill(rng.choice(SHOW_HN_TEMPLATES))
    if kind == "ask":
        return _fill(rng.choice(ASK_HN_TEMPLATES))
    return _fill(rng.choice(NEWS_TEMPLATES))


# ---------------------------------------------------------------------------
# Score distribution
# ---------------------------------------------------------------------------
# HN score follows a power law: most posts get <10 pts, few get 100+

def sample_score(kind: str, hour_of_day: int) -> int:
    """Sample a realistic HN score given post type and posting hour."""
    # Base log-normal
    mu, sigma = 1.8, 1.4

    # Modifiers
    if kind == "show":
        mu += 0.5
    elif kind == "ask":
        mu += 0.3

    # Peak hours bonus (13-22 UTC)
    if 13 <= hour_of_day <= 22:
        mu += 0.3

    raw = rng.lognormal(mu, sigma)
    return max(1, int(raw))


# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def generate(n: int = 50_000) -> pd.DataFrame:
    kinds = rng.choice(["show", "ask", "news"], size=n, p=[0.07, 0.06, 0.87])

    # Timestamps: last 12 months
    now = int(time.time())
    one_year_ago = now - 365 * 24 * 3600
    created_at_i = rng.integers(one_year_ago, now, size=n)
    created_at = pd.to_datetime(created_at_i, unit="s", utc=True)

    hour_of_day = created_at.hour
    day_of_week = created_at.dayofweek

    titles = [generate_title(k) for k in kinds]
    points = [sample_score(k, h) for k, h in zip(kinds, hour_of_day)]
    points = np.array(points)

    # Derived columns (mirror Algolia schema)
    df = pd.DataFrame({
        "objectID": [str(i + 100_000) for i in range(n)],
        "title": titles,
        "points": points,
        "num_comments": (points * rng.uniform(0.1, 0.5, n)).astype(int),
        "created_at_i": created_at_i,
        "created_at": created_at,
        "day_of_week": day_of_week,
        "hour_of_day": hour_of_day,
        "hour_of_week": day_of_week * 24 + hour_of_day,
        "has_url": rng.choice([True, False], size=n, p=[0.7, 0.3]),
        "is_show_hn": kinds == "show",
        "is_ask_hn": kinds == "ask",
        "title_word_count": [len(t.split()) for t in titles],
        "front_page": points >= 50,
        "strong_front_page": points >= 100,
        "url": [f"https://example.com/{i}" if k != "ask" else "" for i, k in enumerate(kinds)],
    })
    df = df.sort_values("created_at_i").reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50_000, help="Number of synthetic stories")
    args = parser.parse_args()

    out = DATA_DIR / "algolia_stories.parquet"
    print(f"Generating {args.n:,} synthetic HN stories …")
    df = generate(args.n)
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Points distribution – median: {df['points'].median():.0f}, "
          f"95th: {df['points'].quantile(0.95):.0f}, "
          f"front_page rate: {df['front_page'].mean()*100:.1f}%")


if __name__ == "__main__":
    main()
