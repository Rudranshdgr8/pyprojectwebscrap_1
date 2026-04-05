"""
exporter.py — Export processed review data to CSV, JSON, or Pandas DataFrame.

Produces clean, structured output files with original review data,
metadata, and LLM-generated analysis merged together.
"""

import json
import logging
import os
from datetime import datetime

import pandas as pd

from config import Config

logger = logging.getLogger("review_scraper.exporter")


# ── DataFrame Construction ────────────────────────────────────────────────

def to_dataframe(reviews: list[dict]) -> pd.DataFrame:
    """
    Convert processed reviews (with LLM analysis) into a flat Pandas DataFrame.

    Columns include original review fields and flattened LLM analysis fields.
    """
    rows = []
    for review in reviews:
        row = {
            "title": review.get("title", ""),
            "text": review.get("text", ""),
            "rating": review.get("rating"),
            "author": review.get("author", ""),
            "date": review.get("date", ""),
            "verified_purchase": review.get("verified_purchase", False),
            "helpful_votes": review.get("helpful_votes", 0),
            "source_url": review.get("source_url", ""),
            "token_count": review.get("token_count", 0),
            "num_chunks": review.get("num_chunks", 1),
        }

        # Flatten LLM analysis
        analysis = review.get("llm_analysis", {})
        row["sentiment"] = analysis.get("sentiment", "")
        row["confidence"] = analysis.get("confidence", 0.0)
        row["summary"] = analysis.get("summary", "")
        row["key_points"] = "; ".join(analysis.get("key_points", []))
        row["aspects"] = json.dumps(analysis.get("aspects", {}))

        rows.append(row)

    df = pd.DataFrame(rows)
    logger.info(f"Created DataFrame with {len(df)} rows and {len(df.columns)} columns")
    return df


# ── CSV Export ────────────────────────────────────────────────────────────

def to_csv(df: pd.DataFrame, filepath: str) -> str:
    """
    Export DataFrame to a CSV file.

    Returns the absolute path of the created file.
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    logger.info(f"Exported {len(df)} reviews to CSV: {filepath}")
    return os.path.abspath(filepath)


# ── JSON Export ───────────────────────────────────────────────────────────

def to_json(reviews: list[dict], filepath: str) -> str:
    """
    Export reviews to a JSON file with full nested structure.

    Preserves the nested LLM analysis structure (unlike the flattened CSV).
    Returns the absolute path of the created file.
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    # Clean up internal fields not needed in output
    export_data = []
    for review in reviews:
        entry = {
            "review": {
                "title": review.get("title", ""),
                "text": review.get("text", ""),
                "rating": review.get("rating"),
                "author": review.get("author", ""),
                "date": review.get("date", ""),
                "verified_purchase": review.get("verified_purchase", False),
                "helpful_votes": review.get("helpful_votes", 0),
                "source_url": review.get("source_url", ""),
            },
            "preprocessing": {
                "token_count": review.get("token_count", 0),
                "num_chunks": review.get("num_chunks", 1),
            },
            "analysis": review.get("llm_analysis", {}),
        }
        export_data.append(entry)

    output = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "total_reviews": len(export_data),
            "source": reviews[0].get("source_url", "unknown") if reviews else "unknown",
        },
        "reviews": export_data,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"Exported {len(export_data)} reviews to JSON: {filepath}")
    return os.path.abspath(filepath)


# ── Console Summary ──────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame) -> None:
    """Print a rich console summary of the analysis results."""
    if df.empty:
        print("\n  ⚠  No reviews to summarize.\n")
        return

    total = len(df)

    print("\n" + "=" * 70)
    print("  📊  REVIEW ANALYSIS SUMMARY")
    print("=" * 70)

    # Sentiment distribution
    print(f"\n  Total Reviews Analyzed: {total}")
    print(f"  {'─' * 40}")

    if "sentiment" in df.columns:
        sentiment_counts = df["sentiment"].value_counts()
        print(f"\n  Sentiment Distribution:")
        sentiment_icons = {
            "positive": "🟢",
            "negative": "🔴",
            "mixed": "🟡",
            "neutral": "⚪",
            "unknown": "❓",
        }
        for sentiment, count in sentiment_counts.items():
            icon = sentiment_icons.get(sentiment, "•")
            pct = count / total * 100
            bar = "█" * int(pct / 2.5) + "░" * (40 - int(pct / 2.5))
            print(f"    {icon} {sentiment:<10} │{bar}│ {count:>3} ({pct:.1f}%)")

    # Rating statistics
    if "rating" in df.columns and df["rating"].notna().any():
        ratings = df["rating"].dropna()
        print(f"\n  Rating Statistics:")
        print(f"    Average:  {ratings.mean():.1f} / 5.0")
        print(f"    Median:   {ratings.median():.1f} / 5.0")
        print(f"    Std Dev:  {ratings.std():.2f}")

    # Confidence statistics
    if "confidence" in df.columns:
        conf = df["confidence"]
        print(f"\n  Analysis Confidence:")
        print(f"    Average:  {conf.mean():.2f}")
        print(f"    Min:      {conf.min():.2f}")
        print(f"    Max:      {conf.max():.2f}")

    # Token statistics
    if "token_count" in df.columns:
        tokens = df["token_count"]
        print(f"\n  Review Length (tokens):")
        print(f"    Average:  {tokens.mean():.0f}")
        print(f"    Shortest: {tokens.min()}")
        print(f"    Longest:  {tokens.max()}")

    print("\n" + "=" * 70)

    # Show top reviews
    if "summary" in df.columns:
        print("\n  📝  Sample Summaries (first 3):")
        print(f"  {'─' * 40}")
        for i, row in df.head(3).iterrows():
            sentiment_icon = sentiment_icons.get(row.get("sentiment", ""), "•")
            rating_str = f" [{row['rating']:.0f}★]" if pd.notna(row.get("rating")) else ""
            print(f"\n    {sentiment_icon}{rating_str} {row.get('summary', 'N/A')}")

    print()


# ── Export Orchestrator ───────────────────────────────────────────────────

def export_results(
    reviews: list[dict],
    output_path: str = None,
    fmt: str = "both",
) -> dict[str, str]:
    """
    Export results to the specified format(s).

    Args:
        reviews: List of processed review dicts with LLM analysis.
        output_path: Base output path (extension will be adjusted).
        fmt: 'csv', 'json', or 'both'.

    Returns:
        Dict mapping format names to file paths.
    """
    if not output_path:
        os.makedirs(Config.DEFAULT_OUTPUT_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(Config.DEFAULT_OUTPUT_DIR, f"reviews_{timestamp}")

    # Remove extension if provided
    base, _ = os.path.splitext(output_path)

    paths = {}
    df = to_dataframe(reviews)

    # Print console summary
    print_summary(df)

    if fmt in ("csv", "both"):
        csv_path = f"{base}.csv"
        paths["csv"] = to_csv(df, csv_path)
        print(f"  💾  CSV saved to: {paths['csv']}")

    if fmt in ("json", "both"):
        json_path = f"{base}.json"
        paths["json"] = to_json(reviews, json_path)
        print(f"  💾  JSON saved to: {paths['json']}")

    return paths
