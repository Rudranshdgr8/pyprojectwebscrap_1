"""
preprocessor.py — Text cleaning, encoding normalization, and chunking for LLM input.

Handles common web scraping artifacts: HTML entities, mojibake,
non-printable characters, and excessive whitespace.
"""

import html
import logging
import re
import unicodedata

import tiktoken

from config import Config

logger = logging.getLogger("review_scraper.preprocessor")


# ── Text Cleaning ─────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean review text by removing web scraping artifacts.

    Steps:
      1. Decode HTML entities (&amp; → &, etc.)
      2. Normalize Unicode (fix mojibake / combining characters)
      3. Remove non-printable / control characters
      4. Collapse excessive whitespace
      5. Strip leading/trailing whitespace
    """
    if not text:
        return ""

    # 1. Decode HTML entities (may be double-encoded)
    cleaned = html.unescape(html.unescape(text))

    # 2. Normalize Unicode to NFC form
    cleaned = unicodedata.normalize("NFC", cleaned)

    # 3. Remove control characters (keep newlines and tabs)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", cleaned)

    # 4. Fix common encoding artifacts
    replacements = {
        "\u2019": "'",   # right single quotation mark
        "\u2018": "'",   # left single quotation mark
        "\u201c": '"',   # left double quotation mark
        "\u201d": '"',   # right double quotation mark
        "\u2013": "-",   # en dash
        "\u2014": "-",   # em dash
        "\u2026": "...", # ellipsis
        "\u00a0": " ",   # non-breaking space
        "\ufeff": "",    # BOM
    }
    for char, replacement in replacements.items():
        cleaned = cleaned.replace(char, replacement)

    # 5. Collapse excessive whitespace (preserve single newlines)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)       # collapse spaces/tabs
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)    # max 2 consecutive newlines
    cleaned = cleaned.strip()

    return cleaned


# ── Token Counting ────────────────────────────────────────────────────────

def count_tokens(text: str, model: str = None) -> int:
    """
    Count the number of tokens in a text string using tiktoken.
    Falls back to a word-based estimate if the model encoding is unavailable.
    """
    model = model or Config.OPENAI_MODEL
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except KeyError:
        # Fallback: use cl100k_base (GPT-4/3.5 encoding)
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
            return len(encoding.encode(text))
        except Exception:
            # Last resort: rough word-based estimate (~1.3 tokens per word)
            return int(len(text.split()) * 1.3)


# ── Text Chunking ─────────────────────────────────────────────────────────

def chunk_text(text: str, max_tokens: int = None, model: str = None) -> list[str]:
    """
    Split text into chunks that fit within the LLM's token limit.

    Strategy:
      1. If the text fits within max_tokens, return it as-is.
      2. Otherwise, split on paragraph boundaries first.
      3. If paragraphs are still too long, split on sentence boundaries.
      4. Merge adjacent small chunks to minimize API calls.

    Returns:
        A list of text chunks, each within the token limit.
    """
    max_tokens = max_tokens or Config.MAX_TOKENS_PER_CHUNK
    model = model or Config.OPENAI_MODEL

    # Check if the whole text fits
    if count_tokens(text, model) <= max_tokens:
        return [text]

    logger.debug(
        f"Text exceeds {max_tokens} tokens — splitting into chunks."
    )

    # Split into paragraphs
    paragraphs = re.split(r"\n\s*\n", text)

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If a single paragraph is too long, split it by sentences
        if count_tokens(para, model) > max_tokens:
            sentences = _split_sentences(para)
            for sentence in sentences:
                if count_tokens(current_chunk + " " + sentence, model) <= max_tokens:
                    current_chunk = (current_chunk + " " + sentence).strip()
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    # If a single sentence is still too long, force-split by words
                    if count_tokens(sentence, model) > max_tokens:
                        word_chunks = _split_by_words(sentence, max_tokens, model)
                        chunks.extend(word_chunks[:-1])
                        current_chunk = word_chunks[-1] if word_chunks else ""
                    else:
                        current_chunk = sentence
        elif count_tokens(current_chunk + "\n\n" + para, model) <= max_tokens:
            current_chunk = (current_chunk + "\n\n" + para).strip()
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = para

    if current_chunk:
        chunks.append(current_chunk)

    logger.info(f"Split text into {len(chunks)} chunk(s)")
    return chunks


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s for s in sentences if s.strip()]


def _split_by_words(text: str, max_tokens: int, model: str) -> list[str]:
    """Force-split text by words when sentences are too long."""
    words = text.split()
    chunks = []
    current = []

    for word in words:
        current.append(word)
        if count_tokens(" ".join(current), model) >= max_tokens:
            # Remove last word and save chunk
            if len(current) > 1:
                current.pop()
                chunks.append(" ".join(current))
                current = [word]
            else:
                # Single word exceeds limit — include it anyway
                chunks.append(word)
                current = []

    if current:
        chunks.append(" ".join(current))
    return chunks


# ── Pipeline ──────────────────────────────────────────────────────────────

def preprocess_reviews(reviews: list[dict]) -> list[dict]:
    """
    Preprocess a list of review dicts:
      - Clean the review text
      - Clean the title
      - Add token count
      - Generate text chunks if needed

    Modifies and returns the list in-place.
    """
    logger.info(f"Preprocessing {len(reviews)} reviews...")

    for review in reviews:
        # Clean text fields
        review["text"] = clean_text(review.get("text", ""))
        review["title"] = clean_text(review.get("title", ""))

        # Token count
        review["token_count"] = count_tokens(review["text"])

        # Generate chunks for LLM input
        review["chunks"] = chunk_text(review["text"])
        review["num_chunks"] = len(review["chunks"])

    # Filter out empty reviews
    reviews = [r for r in reviews if r["text"]]

    logger.info(
        f"Preprocessing complete. {len(reviews)} reviews retained. "
        f"Token counts: min={min(r['token_count'] for r in reviews) if reviews else 0}, "
        f"max={max(r['token_count'] for r in reviews) if reviews else 0}, "
        f"avg={sum(r['token_count'] for r in reviews) // max(len(reviews), 1)}"
    )

    return reviews
