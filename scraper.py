"""
scraper.py — Web scraping engine for e-commerce product reviews.

Supports live scraping of Amazon product review pages and a demo/fallback
mode using bundled sample HTML data.
"""

import logging
import os
import re
import time
import random
from dataclasses import dataclass, field, asdict
from urllib.parse import urlparse, urljoin

import requests
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from config import Config
from utils import build_headers, RateLimiter

logger = logging.getLogger("review_scraper.scraper")


# ── Data Model ────────────────────────────────────────────────────────────

@dataclass
class Review:
    """Represents a single product review with metadata."""
    text: str
    title: str = ""
    rating: float | None = None
    author: str = ""
    date: str = ""
    verified_purchase: bool = False
    helpful_votes: int = 0
    source_url: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ── Robots.txt Check ──────────────────────────────────────────────────────

def check_robots_txt(url: str) -> bool:
    """
    Basic robots.txt compliance check.
    Returns True if scraping appears to be allowed, False otherwise.
    """
    try:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        resp = requests.get(robots_url, timeout=10, headers=build_headers())
        if resp.status_code != 200:
            logger.info("No robots.txt found — proceeding.")
            return True

        # Simple check: look for Disallow rules that match our path
        lines = resp.text.lower().splitlines()
        user_agent_applies = False
        for line in lines:
            line = line.strip()
            if line.startswith("user-agent:"):
                agent = line.split(":", 1)[1].strip()
                user_agent_applies = agent == "*"
            elif user_agent_applies and line.startswith("disallow:"):
                disallowed = line.split(":", 1)[1].strip()
                if disallowed and parsed.path.startswith(disallowed):
                    logger.warning(
                        f"Path '{parsed.path}' is disallowed by robots.txt "
                        f"(rule: Disallow: {disallowed})"
                    )
                    return False
        logger.info("robots.txt check passed — scraping allowed.")
        return True
    except Exception as e:
        logger.warning(f"Could not check robots.txt: {e}. Proceeding anyway.")
        return True


# ── HTTP Fetching ─────────────────────────────────────────────────────────

@retry(
    retry=retry_if_exception_type((requests.RequestException, ConnectionError)),
    stop=stop_after_attempt(Config.MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def fetch_page(url: str, timeout: int = None) -> str:
    """
    Fetch a web page with retry logic and realistic headers.
    Returns the HTML content as a string.
    """
    timeout = timeout or Config.REQUEST_TIMEOUT
    headers = build_headers(referer=url)

    # Add a small random delay to appear more human-like
    time.sleep(random.uniform(0.5, 2.0))

    logger.info(f"Fetching: {url}")
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()

    # Check if we got a CAPTCHA or block page
    if "captcha" in response.text.lower() or len(response.text) < 1000:
        logger.warning("Possible CAPTCHA or block detected in response.")

    logger.info(f"Fetched successfully ({len(response.text):,} bytes)")
    return response.text


# ── Amazon Review Parsing ─────────────────────────────────────────────────

def parse_amazon_reviews(html: str, source_url: str = "") -> list[Review]:
    """
    Parse Amazon product review HTML and extract review data.
    Works with Amazon's review page structure.
    """
    soup = BeautifulSoup(html, "lxml")
    reviews = []

    # Amazon uses div[data-hook="review"] for individual reviews
    review_divs = soup.select('div[data-hook="review"]')

    # Fallback: try alternative selectors
    if not review_divs:
        review_divs = soup.select("div.review")
    if not review_divs:
        review_divs = soup.select("div.a-section.review")

    logger.info(f"Found {len(review_divs)} review elements in HTML")

    for div in review_divs:
        try:
            review = _extract_amazon_review(div, source_url)
            if review and review.text.strip():
                reviews.append(review)
        except Exception as e:
            logger.warning(f"Failed to parse a review element: {e}")
            continue

    return reviews


def _extract_amazon_review(div, source_url: str) -> Review | None:
    """Extract a single review from an Amazon review div element."""

    # ── Review text ───────────────────────────────────────────────
    text_el = (
        div.select_one('span[data-hook="review-body"] span')
        or div.select_one('span[data-hook="review-body"]')
        or div.select_one(".review-text-content span")
        or div.select_one(".review-text")
    )
    text = text_el.get_text(strip=True) if text_el else ""
    if not text:
        return None

    # ── Title ─────────────────────────────────────────────────────
    title_el = (
        div.select_one('a[data-hook="review-title"] span')
        or div.select_one('a[data-hook="review-title"]')
        or div.select_one("a.review-title span")
    )
    title = title_el.get_text(strip=True) if title_el else ""

    # ── Rating ────────────────────────────────────────────────────
    rating = None
    rating_el = div.select_one('i[data-hook="review-star-rating"] span')
    if not rating_el:
        rating_el = div.select_one("i.review-rating span")
    if rating_el:
        rating_text = rating_el.get_text(strip=True)
        match = re.search(r"(\d+(?:\.\d+)?)", rating_text)
        if match:
            rating = float(match.group(1))

    # ── Author ────────────────────────────────────────────────────
    author_el = (
        div.select_one('span.a-profile-name')
        or div.select_one(".review-byline a")
    )
    author = author_el.get_text(strip=True) if author_el else ""

    # ── Date ──────────────────────────────────────────────────────
    date_el = div.select_one('span[data-hook="review-date"]')
    date_text = date_el.get_text(strip=True) if date_el else ""
    # Clean "Reviewed in the United States on January 1, 2024"
    date_match = re.search(
        r"on\s+(.+)$", date_text, re.IGNORECASE
    )
    date = date_match.group(1) if date_match else date_text

    # ── Verified Purchase ─────────────────────────────────────────
    verified_el = div.select_one('span[data-hook="avp-badge"]')
    verified = bool(verified_el)

    # ── Helpful Votes ─────────────────────────────────────────────
    helpful_el = div.select_one('span[data-hook="helpful-vote-statement"]')
    helpful_votes = 0
    if helpful_el:
        votes_match = re.search(r"(\d+)", helpful_el.get_text())
        if votes_match:
            helpful_votes = int(votes_match.group(1))

    return Review(
        text=text,
        title=title,
        rating=rating,
        author=author,
        date=date,
        verified_purchase=verified,
        helpful_votes=helpful_votes,
        source_url=source_url,
    )


# ── Demo / Fallback Mode ─────────────────────────────────────────────────

def load_sample_reviews() -> list[Review]:
    """Load reviews from the bundled sample HTML file."""
    sample_path = os.path.join(
        os.path.dirname(__file__), "sample_data", "sample_reviews.html"
    )
    if not os.path.exists(sample_path):
        logger.error(f"Sample data file not found: {sample_path}")
        return []

    logger.info(f"Loading sample reviews from {sample_path}")
    with open(sample_path, "r", encoding="utf-8") as f:
        html = f.read()

    return parse_amazon_reviews(html, source_url="(sample data)")


# ── Main Scrape Orchestrator ──────────────────────────────────────────────

def scrape_reviews(url: str | None = None, use_demo: bool = False) -> list[Review]:
    """
    Main entry point for scraping reviews.

    Args:
        url: The product review page URL to scrape.
        use_demo: If True, use sample data instead of live scraping.

    Returns:
        A list of Review objects.
    """
    if use_demo or url is None:
        logger.info("Using demo mode with sample review data.")
        return load_sample_reviews()

    # Check robots.txt compliance
    check_robots_txt(url)

    try:
        html = fetch_page(url)
        reviews = parse_amazon_reviews(html, source_url=url)

        if not reviews:
            logger.warning(
                "No reviews found from live scraping. "
                "The site may have blocked the request or changed its structure. "
                "Falling back to sample data."
            )
            return load_sample_reviews()

        logger.info(f"Successfully scraped {len(reviews)} reviews from {url}")
        return reviews

    except requests.RequestException as e:
        logger.error(f"Failed to fetch reviews from {url}: {e}")
        logger.info("Falling back to sample data.")
        return load_sample_reviews()
