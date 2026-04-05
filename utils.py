"""
utils.py — Shared utilities: logging, User-Agent rotation, rate limiting.
"""

import logging
import os
import random
import sys
import time
from functools import wraps

from config import Config

# ── Logging Setup ──────────────────────────────────────────────────────────

LOG_FORMAT = "%(asctime)s │ %(levelname)-8s │ %(name)-18s │ %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str = "INFO", log_file: str | None = None) -> logging.Logger:
    """Configure and return the root application logger."""
    logger = logging.getLogger("review_scraper")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(console)

    # Optional file handler
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        logger.addHandler(fh)

    return logger


# ── User-Agent Rotation ───────────────────────────────────────────────────

USER_AGENTS = [
    # Chrome on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Chrome on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Firefox on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) "
    "Gecko/20100101 Firefox/125.0",
    # Firefox on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:125.0) "
    "Gecko/20100101 Firefox/125.0",
    # Edge on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    # Safari on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
]


def random_user_agent() -> str:
    """Return a random realistic browser User-Agent string."""
    return random.choice(USER_AGENTS)


def build_headers(referer: str | None = None) -> dict[str, str]:
    """Build realistic HTTP headers for a scraping request."""
    headers = {
        "User-Agent": random_user_agent(),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;"
            "q=0.9,image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Cache-Control": "max-age=0",
    }
    if referer:
        headers["Referer"] = referer
    return headers


# ── Rate Limiter ──────────────────────────────────────────────────────────

class RateLimiter:
    """Simple rate limiter that enforces a minimum delay between calls."""

    def __init__(self, min_delay: float = None):
        self.min_delay = min_delay if min_delay is not None else Config.RATE_LIMIT_DELAY
        self._last_call: float = 0.0

    def wait(self):
        """Block until enough time has passed since the last call."""
        now = time.time()
        elapsed = now - self._last_call
        if elapsed < self.min_delay:
            sleep_time = self.min_delay - elapsed
            time.sleep(sleep_time)
        self._last_call = time.time()


# ── Progress Display ──────────────────────────────────────────────────────

def print_progress(current: int, total: int, prefix: str = "Progress",
                   bar_length: int = 40) -> None:
    """Print a simple progress bar to the console."""
    fraction = current / total if total > 0 else 0
    filled = int(bar_length * fraction)
    bar = "█" * filled + "░" * (bar_length - filled)
    percent = fraction * 100
    print(f"\r  {prefix} │{bar}│ {percent:5.1f}% ({current}/{total})", end="", flush=True)
    if current >= total:
        print()  # newline when done
