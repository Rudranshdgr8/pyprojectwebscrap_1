"""
main.py — CLI entry point for the Product Review Scraper & LLM Analyzer.

Orchestrates the full pipeline: scrape → preprocess → analyze → export.
"""

import argparse
import logging
import os
import sys
import time

from config import Config
from utils import setup_logging
from scraper import scrape_reviews
from preprocessor import preprocess_reviews
from llm_analyzer import analyze_batch
from exporter import export_results


BANNER = r"""
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║   📦  Product Review Scraper & LLM Sentiment Analyzer               ║
║                                                                      ║
║   Scrape → Preprocess → Analyze → Export                             ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scrape product reviews and analyze sentiment using an LLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Demo mode with mock LLM (no API key needed)
  python main.py --demo --skip-llm

  # Demo mode with real LLM analysis
  python main.py --demo

  # Live scrape an Amazon product review page
  python main.py --url "https://www.amazon.com/dp/PRODUCT_ID"

  # Custom output format and path
  python main.py --demo --format json --output results/my_analysis

  # Use a different model
  python main.py --demo --model gpt-4
        """,
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Product page URL to scrape reviews from.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use bundled sample data instead of live scraping.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path (without extension). Default: output/reviews_<timestamp>",
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["csv", "json", "both"],
        default="both",
        help="Output format (default: both).",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help=f"LLM model name (default: {Config.OPENAI_MODEL}).",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip LLM analysis (useful for testing the scraper only).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO).",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Optional log file path.",
    )

    args = parser.parse_args()

    # Validate: must have either --url or --demo
    if not args.url and not args.demo:
        parser.error("You must specify either --url <URL> or --demo.")

    return args


def main():
    """Main application entry point."""
    args = parse_args()

    # Setup logging
    logger = setup_logging(level=args.log_level, log_file=args.log_file)

    print(BANNER)

    # Override model if specified
    if args.model:
        Config.OPENAI_MODEL = args.model

    # Determine if we need an API key
    use_mock_llm = args.skip_llm
    if not args.skip_llm:
        errors = Config.validate(require_api_key=True)
        if errors:
            logger.warning("API key not configured. Using MOCK LLM analysis.")
            logger.warning("Set OPENAI_API_KEY in .env or environment to use real LLM.")
            use_mock_llm = True

    # Print configuration
    print("  ⚙  Configuration:")
    print(Config.summary())
    print(f"  LLM Mode:      {'MOCK (no API key)' if use_mock_llm else 'LIVE API'}")
    if args.skip_llm:
        print(f"  LLM Analysis:  SKIPPED (--skip-llm)")
    print()

    start_time = time.time()

    # ── Step 1: Scrape Reviews ────────────────────────────────────────
    print("  ─── Step 1/4: Scraping Reviews ───────────────────────────")
    reviews = scrape_reviews(url=args.url, use_demo=args.demo)

    if not reviews:
        logger.error("No reviews found. Exiting.")
        sys.exit(1)

    print(f"  ✅  Found {len(reviews)} reviews.\n")

    # Convert Review objects to dicts for the pipeline
    review_dicts = [r.to_dict() for r in reviews]

    # ── Step 2: Preprocess ────────────────────────────────────────────
    print("  ─── Step 2/4: Preprocessing Reviews ──────────────────────")
    review_dicts = preprocess_reviews(review_dicts)
    print(f"  ✅  Preprocessed {len(review_dicts)} reviews.\n")

    # ── Step 3: LLM Analysis ─────────────────────────────────────────
    if not args.skip_llm:
        print("  ─── Step 3/4: LLM Sentiment Analysis ─────────────────────")
        review_dicts = analyze_batch(
            review_dicts,
            model=Config.OPENAI_MODEL,
            use_mock=use_mock_llm,
        )
        print(f"  ✅  Analyzed {len(review_dicts)} reviews.\n")
    else:
        print("  ─── Step 3/4: LLM Analysis SKIPPED ───────────────────────\n")
        # Add empty analysis placeholders
        for r in review_dicts:
            r["llm_analysis"] = {
                "sentiment": "skipped",
                "confidence": 0.0,
                "summary": "LLM analysis was skipped.",
                "key_points": [],
                "aspects": {},
            }

    # ── Step 4: Export Results ────────────────────────────────────────
    print("  ─── Step 4/4: Exporting Results ──────────────────────────")
    paths = export_results(
        review_dicts,
        output_path=args.output,
        fmt=args.format,
    )

    elapsed = time.time() - start_time
    print(f"\n  ⏱  Total time: {elapsed:.1f}s")
    print(f"  🏁  Done! Processed {len(review_dicts)} reviews.\n")


if __name__ == "__main__":
    main()
