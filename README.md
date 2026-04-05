# 📦 Product Review Scraper & LLM Sentiment Analyzer

A robust Python application that scrapes product reviews from e-commerce pages, preprocesses them, and uses an OpenAI-compatible LLM to generate sentiment analysis and concise summaries.

---

## 🎯 Features

- **Web Scraping**: Scrapes product reviews from Amazon product pages with realistic browser headers, User-Agent rotation, and retry logic
- **Demo Mode**: Ships with a sample HTML fixture so the full pipeline works without needing to hit a live website
- **Text Preprocessing**: Cleans HTML artifacts, fixes encoding issues, normalizes Unicode, and chunks long reviews for LLM input using `tiktoken`
- **LLM Analysis**: Sends reviews to an OpenAI-compatible API for structured sentiment classification (`positive`, `negative`, `mixed`, `neutral`) and key-point extraction
- **Mock LLM Mode**: Runs keyword-based heuristic analysis when no API key is available—great for testing
- **Structured Export**: Outputs to CSV, JSON, or both, with a rich console summary including sentiment distribution visualization
- **Robust Error Handling**: Exponential backoff with `tenacity`, 429 rate-limit recovery, transient failure retries, and graceful fallbacks
- **Configurable via Environment Variables**: API keys, model, timeouts, rate limits—all loaded from `.env`

---

## 🌐 Chosen Test URL

For live scraping testing, this application targets Amazon product review pages. Example:

```
https://www.amazon.com/dp/B0C8PSRWFM
```

> **Note**: Amazon employs aggressive anti-bot defenses. Live scraping may be blocked depending on your environment. The application gracefully falls back to sample data in such cases.

For reliable end-to-end demonstration, use `--demo` mode with the bundled sample data.

---

## 📁 Project Structure

```
├── main.py                # CLI entry point
├── config.py              # Configuration management (env vars)
├── scraper.py             # Web scraping engine
├── preprocessor.py        # Text cleaning & chunking
├── llm_analyzer.py        # LLM integration & sentiment analysis
├── exporter.py            # CSV/JSON export & console summary
├── utils.py               # Logging, User-Agent rotation, rate limiting
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
├── sample_data/
│   └── sample_reviews.html  # 10 sample reviews for demo mode
└── output/                # Default output directory
```

---

## 🚀 Installation

### 1. Clone / Download the Project

```bash
cd "path/to/project"
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
# Copy the example file
copy .env.example .env     # Windows
cp .env.example .env       # macOS/Linux

# Edit .env and set your API key
# OPENAI_API_KEY=sk-your-key-here
```

---

## 💻 Usage

### Demo Mode (No API Key Needed)

Run the full pipeline with sample data and mock LLM analysis:

```bash
python main.py --demo --skip-llm
```

### Demo Mode with Mock LLM

If no API key is set, the application automatically uses heuristic-based mock analysis:

```bash
python main.py --demo
```

### Demo Mode with Real LLM

Set your API key in `.env`, then:

```bash
python main.py --demo
```

### Live Scraping

```bash
python main.py --url "https://www.amazon.com/dp/B0C8PSRWFM"
```

### All Options

```
usage: main.py [-h] [--url URL] [--demo] [--output OUTPUT] [--format {csv,json,both}]
               [--model MODEL] [--skip-llm] [--log-level {DEBUG,INFO,WARNING,ERROR}]
               [--log-file LOG_FILE]

Options:
  --url URL           Product page URL to scrape reviews from
  --demo              Use bundled sample data instead of live scraping
  --output, -o PATH   Output file path (without extension)
  --format, -f FMT    Output format: csv, json, or both (default: both)
  --model, -m MODEL   LLM model name (default: gpt-3.5-turbo)
  --skip-llm          Skip LLM analysis (test scraper only)
  --log-level LEVEL   Logging level (default: INFO)
  --log-file FILE     Optional log file path
```

---

## 📊 Output Format

### CSV Output

| Column | Description |
|--------|-------------|
| `title` | Review headline |
| `text` | Full review text (cleaned) |
| `rating` | Star rating (1-5) |
| `author` | Reviewer name |
| `date` | Review date |
| `verified_purchase` | Whether the purchase was verified |
| `helpful_votes` | Number of helpful votes |
| `token_count` | Token count for the review text |
| `sentiment` | LLM-classified sentiment |
| `confidence` | Sentiment confidence score (0-1) |
| `summary` | LLM-generated summary |
| `key_points` | Key themes extracted by the LLM |

### JSON Output

Preserves the full nested structure with separate `review`, `preprocessing`, and `analysis` objects for each review.

---

## ⚙️ Configuration

All configuration is via environment variables (or `.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *(required for live LLM)* | Your OpenAI API key |
| `OPENAI_BASE_URL` | *(OpenAI default)* | Custom endpoint (Ollama, LM Studio, etc.) |
| `OPENAI_MODEL` | `gpt-3.5-turbo` | Model to use for analysis |
| `REQUEST_TIMEOUT` | `30` | HTTP request timeout (seconds) |
| `MAX_RETRIES` | `3` | Max retry attempts for failed requests |
| `RATE_LIMIT_DELAY` | `1.0` | Delay between LLM API calls (seconds) |
| `MAX_TOKENS_PER_CHUNK` | `2048` | Max tokens per text chunk |

### Using Local LLMs

To use Ollama:
```env
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_MODEL=llama3
```

To use LM Studio:
```env
OPENAI_BASE_URL=http://localhost:1234/v1
OPENAI_API_KEY=lm-studio
OPENAI_MODEL=local-model
```

---

## 🛡️ Design Decisions

1. **No hardcoded API keys** — All secrets via environment variables
2. **robots.txt compliance** — Checked before live scraping
3. **Graceful degradation** — Falls back to sample data if scraping fails, uses mock LLM if no API key
4. **Rate limiting** — Configurable delay between API calls + exponential backoff on 429 errors
5. **Token-aware chunking** — Uses `tiktoken` to ensure reviews don't exceed LLM context limits
6. **Structured LLM output** — JSON response format with validation and normalization

---

## 📜 License

This project is for educational and personal use. Respect the Terms of Service of any website you scrape.
