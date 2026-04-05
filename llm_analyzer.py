"""
llm_analyzer.py — LLM integration for review sentiment analysis and summarization.

Uses the OpenAI Python client (compatible with any OpenAI-compatible API endpoint).
Includes rate limiting, retry logic, and a mock mode for testing without an API key.
"""

import json
import logging
import time

from openai import OpenAI, APIError, RateLimitError, APITimeoutError, APIConnectionError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from config import Config
from utils import RateLimiter, print_progress

logger = logging.getLogger("review_scraper.llm_analyzer")


# ── System Prompt ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert product review analyst. For each customer review provided, you must:

1. **Sentiment**: Classify the overall sentiment as one of: "positive", "negative", "mixed", or "neutral".
2. **Confidence**: Rate your confidence in the sentiment classification from 0.0 to 1.0.
3. **Summary**: Write a concise 1-2 sentence summary of the review's main points.
4. **Key Points**: Extract 2-4 key points or themes from the review as a list.
5. **Aspects**: Identify specific product aspects mentioned (e.g., "battery life", "build quality", "price").

Respond ONLY with valid JSON in this exact format:
{
    "sentiment": "positive|negative|mixed|neutral",
    "confidence": 0.85,
    "summary": "A concise summary of the review.",
    "key_points": ["point 1", "point 2"],
    "aspects": {"aspect_name": "positive|negative|neutral"}
}"""


def _build_user_prompt(review_text: str, review_title: str = "",
                       rating: float | None = None) -> str:
    """Build the user prompt for a single review analysis."""
    parts = []
    if review_title:
        parts.append(f"Review Title: {review_title}")
    if rating is not None:
        parts.append(f"Star Rating: {rating}/5")
    parts.append(f"Review Text:\n{review_text}")
    return "\n".join(parts)


# ── OpenAI Client ─────────────────────────────────────────────────────────

def _get_client() -> OpenAI:
    """Create and return an OpenAI client with current configuration."""
    kwargs = {"api_key": Config.OPENAI_API_KEY}
    if Config.OPENAI_BASE_URL:
        kwargs["base_url"] = Config.OPENAI_BASE_URL
    return OpenAI(**kwargs)


# ── Single Review Analysis ────────────────────────────────────────────────

@retry(
    retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
    stop=stop_after_attempt(Config.MAX_RETRIES),
    wait=wait_exponential(multiplier=2, min=5, max=120),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def analyze_review(
    review_text: str,
    review_title: str = "",
    rating: float | None = None,
    model: str = None,
    client: OpenAI = None,
) -> dict:
    """
    Send a single review to the LLM for sentiment analysis and summarization.

    Returns a dict with: sentiment, confidence, summary, key_points, aspects.
    """
    model = model or Config.OPENAI_MODEL
    client = client or _get_client()

    user_prompt = _build_user_prompt(review_text, review_title, rating)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,  # low temp for consistent classification
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content.strip()
        result = json.loads(content)

        # Validate and normalize the response
        result = _validate_result(result)
        return result

    except json.JSONDecodeError as e:
        logger.error(f"LLM returned invalid JSON: {e}")
        return _fallback_result("Error: Invalid JSON response from LLM")
    except APIError as e:
        logger.error(f"OpenAI API error: {e}")
        raise


def _validate_result(result: dict) -> dict:
    """Validate and normalize the LLM response structure."""
    valid_sentiments = {"positive", "negative", "mixed", "neutral"}

    # Normalize sentiment
    sentiment = result.get("sentiment", "neutral").lower().strip()
    if sentiment not in valid_sentiments:
        sentiment = "neutral"
    result["sentiment"] = sentiment

    # Normalize confidence
    try:
        confidence = float(result.get("confidence", 0.5))
        result["confidence"] = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        result["confidence"] = 0.5

    # Ensure required fields exist
    result.setdefault("summary", "No summary available.")
    result.setdefault("key_points", [])
    result.setdefault("aspects", {})

    # Ensure key_points is a list
    if not isinstance(result["key_points"], list):
        result["key_points"] = [str(result["key_points"])]

    # Ensure aspects is a dict
    if not isinstance(result["aspects"], dict):
        result["aspects"] = {}

    return result


def _fallback_result(error_msg: str) -> dict:
    """Return a fallback result when LLM analysis fails."""
    return {
        "sentiment": "unknown",
        "confidence": 0.0,
        "summary": error_msg,
        "key_points": [],
        "aspects": {},
    }


# ── Mock Analysis (for testing without API key) ──────────────────────────

def mock_analyze_review(
    review_text: str,
    review_title: str = "",
    rating: float | None = None,
    **kwargs,
) -> dict:
    """
    Generate a mock LLM analysis based on simple heuristics.
    Used when no API key is available (demo/testing mode).
    """
    text_lower = review_text.lower()

    # Simple keyword-based sentiment
    positive_words = [
        "great", "excellent", "amazing", "love", "perfect", "best",
        "fantastic", "wonderful", "awesome", "good", "happy", "recommend",
        "quality", "solid", "impressive", "pleased", "satisfied",
    ]
    negative_words = [
        "bad", "terrible", "awful", "hate", "worst", "poor", "broken",
        "disappointing", "waste", "horrible", "defective", "useless",
        "cheap", "flimsy", "regret", "refund", "return",
    ]

    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)

    # Use rating if available
    if rating is not None:
        if rating >= 4:
            pos_count += 3
        elif rating <= 2:
            neg_count += 3

    total = pos_count + neg_count or 1
    if pos_count > neg_count * 1.5:
        sentiment = "positive"
        confidence = min(0.95, 0.5 + (pos_count - neg_count) / total * 0.5)
    elif neg_count > pos_count * 1.5:
        sentiment = "negative"
        confidence = min(0.95, 0.5 + (neg_count - pos_count) / total * 0.5)
    elif pos_count > 0 and neg_count > 0:
        sentiment = "mixed"
        confidence = 0.6
    else:
        sentiment = "neutral"
        confidence = 0.4

    # Generate summary from first sentence
    first_sentence = review_text.split(".")[0].strip()
    if len(first_sentence) > 100:
        first_sentence = first_sentence[:97] + "..."
    summary = f"[MOCK] {first_sentence}."

    # Extract key points (simplified)
    key_points = []
    if review_title:
        key_points.append(review_title)
    words = review_text.split()
    if len(words) > 20:
        key_points.append("Detailed review with extensive feedback")
    if rating is not None:
        key_points.append(f"Rated {rating}/5 stars")

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 2),
        "summary": summary,
        "key_points": key_points[:4],
        "aspects": {},
    }


# ── Batch Analysis ────────────────────────────────────────────────────────

def analyze_batch(
    reviews: list[dict],
    model: str = None,
    use_mock: bool = False,
) -> list[dict]:
    """
    Analyze a batch of reviews with rate limiting and progress tracking.

    Args:
        reviews: List of review dicts (must have 'text', 'title', 'rating', 'chunks').
        model: LLM model name to use.
        use_mock: If True, use mock analysis instead of the real API.

    Returns:
        The reviews list, updated with 'llm_analysis' field on each review.
    """
    model = model or Config.OPENAI_MODEL
    total = len(reviews)
    rate_limiter = RateLimiter()

    if use_mock:
        logger.info("Using MOCK LLM analysis (no API key).")
        analyze_fn = mock_analyze_review
    else:
        logger.info(f"Analyzing {total} reviews with model '{model}'...")
        client = _get_client()
        analyze_fn = None  # will call analyze_review directly

    for i, review in enumerate(reviews):
        print_progress(i, total, prefix="LLM Analysis")

        try:
            chunks = review.get("chunks", [review["text"]])
            chunk_results = []

            for chunk in chunks:
                rate_limiter.wait()

                if use_mock:
                    result = mock_analyze_review(
                        chunk,
                        review_title=review.get("title", ""),
                        rating=review.get("rating"),
                    )
                else:
                    result = analyze_review(
                        chunk,
                        review_title=review.get("title", ""),
                        rating=review.get("rating"),
                        model=model,
                        client=client,
                    )
                chunk_results.append(result)

            # Merge chunk results if there were multiple chunks
            if len(chunk_results) == 1:
                review["llm_analysis"] = chunk_results[0]
            else:
                review["llm_analysis"] = _merge_chunk_results(chunk_results)

        except Exception as e:
            logger.error(f"Failed to analyze review {i + 1}: {e}")
            review["llm_analysis"] = _fallback_result(f"Analysis failed: {e}")

    print_progress(total, total, prefix="LLM Analysis")
    logger.info(f"Completed analysis of {total} reviews.")
    return reviews


def _merge_chunk_results(results: list[dict]) -> dict:
    """Merge analysis results from multiple chunks of the same review."""
    if not results:
        return _fallback_result("No chunk results to merge.")

    # Sentiment: majority vote
    sentiments = [r["sentiment"] for r in results]
    sentiment_counts = {}
    for s in sentiments:
        sentiment_counts[s] = sentiment_counts.get(s, 0) + 1
    merged_sentiment = max(sentiment_counts, key=sentiment_counts.get)

    # Confidence: average
    avg_confidence = sum(r["confidence"] for r in results) / len(results)

    # Summary: combine
    summaries = [r["summary"] for r in results if r.get("summary")]
    merged_summary = " ".join(summaries)

    # Key points: deduplicate and combine
    all_points = []
    for r in results:
        all_points.extend(r.get("key_points", []))
    unique_points = list(dict.fromkeys(all_points))[:6]

    # Aspects: merge
    merged_aspects = {}
    for r in results:
        merged_aspects.update(r.get("aspects", {}))

    return {
        "sentiment": merged_sentiment,
        "confidence": round(avg_confidence, 2),
        "summary": merged_summary,
        "key_points": unique_points,
        "aspects": merged_aspects,
    }
