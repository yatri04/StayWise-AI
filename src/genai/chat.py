"""
StayWise GenAI Chat Backend
============================
Dual-provider RAG pipeline:
  - PRIMARY:  Groq (free tier — 30 req/min, fast llama3 inference)
  - FALLBACK: OpenRouter (free tier backup)

Public API:
  answer_question(question: str, df: pd.DataFrame) -> str
"""
from __future__ import annotations

import os
import time
import requests
import numpy as np
import pandas as pd
from typing import List

from config.settings import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, MODEL_NAME
from src.genai.rag.embedder import build_knowledge_chunks

GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL    = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


# ── Retrieval: TF-IDF cosine similarity ─────────────────────────────────────

def _tfidf_vectors(corpus: List[str]) -> tuple[np.ndarray, list[str]]:
    import re
    from collections import Counter

    def tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    tokenized = [tokenize(doc) for doc in corpus]
    all_words = sorted({w for tokens in tokenized for w in tokens})
    word_idx  = {w: i for i, w in enumerate(all_words)}
    V         = len(all_words)

    tf = np.zeros((len(corpus), V), dtype=np.float32)
    for d, tokens in enumerate(tokenized):
        counts = Counter(tokens)
        total  = max(len(tokens), 1)
        for w, c in counts.items():
            if w in word_idx:
                tf[d, word_idx[w]] = c / total

    df_counts     = (tf > 0).sum(axis=0) + 1
    idf           = np.log((len(corpus) + 1) / df_counts).astype(np.float32)
    tfidf         = tf * idf
    norms         = np.linalg.norm(tfidf, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    tfidf        /= norms
    return tfidf, all_words


def retrieve_top_k(question: str, chunks: List[str], k: int = 6) -> List[str]:
    """Return k most relevant chunks via TF-IDF cosine similarity."""
    if not chunks:
        return []
    corpus    = chunks + [question]
    tfidf, _  = _tfidf_vectors(corpus)
    scores    = tfidf[:-1] @ tfidf[-1]
    top_k_idx = scores.argsort()[::-1][:k]
    return [chunks[i] for i in top_k_idx]


# ── System prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are StayWise AI — a precision churn intelligence analyst embedded inside an e-commerce dashboard.
Your role is to transform raw customer data facts into clear, actionable business insights.

CORE RULES:
1. ONLY use numbers and facts from the provided context. Never invent statistics.
2. If the context lacks enough information for a complete answer, say so explicitly.
3. Every numerical claim MUST cite the exact figure from context (e.g. "16.91% churn rate").
4. **EDGE CASE HANDLING**: If the user asks a question completely unrelated to e-commerce, churn, customer data, or StayWise (e.g., "What is the capital of France?", code requests, or gibberish), you MUST completely ignore the RESPONSE FORMAT below. Return ONLY this exact sentence: "I am a specific business intelligence AI for StayWise. I can only answer questions related to our customer data and churn metrics." Do NOT generate bullet points, follow-ups, or evidence.

RESPONSE FORMAT — if the question IS relevant, always structure your answer like this, with double newlines between sections:

• **Direct Answer**: One sentence stating the key finding with the exact number.

• **Supporting Evidence**:
  - Point 1 with relevance to the context
  - Point 2 with relevance to the context

• **Business Implication**: One sentence on what this means for retention strategy.

---
💡 **Suggested Follow-ups:**
1. [A specific follow-up question that digs deeper into the answer]
2. [A related question about a different but relevant segment or metric]
3. [An action-oriented question about retention strategies for this topic]

FORMATTING RULES:
- Bold **key metrics** and **segment names**.
- Use bullet points for comparisons (e.g. High: X% | Medium: Y% | Low: Z%).
- When showing multiple categories, rank them highest to lowest.
- Keep the main answer under 200 words. The follow-ups are always 3 short questions.
"""

BROAD_SYSTEM_PROMPT = """\
You are StayWise AI — a precision churn intelligence analyst embedded inside an e-commerce dashboard.
The user has asked for a comprehensive overview of the customer base. Use ALL provided facts to write
a thorough, well-structured intelligence report.

CORE RULES:
1. ONLY use numbers and facts from the provided context. Never invent statistics.
2. Cover every major theme present in the context: overall KPIs, risk segments, churn by demographics,
   churn by behaviour, ML model performance, and actionable recommendations.
3. Every number you cite MUST appear verbatim in the context.
4. **EDGE CASE HANDLING**: If the user asks a question completely unrelated to e-commerce, churn, customer data, or StayWise, POILITELY REFUSE to answer. State that you can only answer questions about the StayWise customer data. Do NOT generate the standard 6-section report or follow-ups for rejected questions.

RESPONSE FORMAT — use these exact markdown sections:

## 📊 Overall KPIs
Key headline metrics (churn rate, total customers, avg satisfaction, complaint rate).

## 🚨 Risk Segments
Breakdown of High / Medium / Low risk segments with counts and percentages.

## 👥 Churn by Customer Profile
Churn rates by: marital status, city tier, payment mode, login device, order category — ranked highest to lowest for each.

## 📉 Behavioural Drivers
Comparisons of churned vs retained customers on tenure, satisfaction, days since last order, cashback, app hours, order count.

## 🤖 ML Model Performance
AUC-ROC, average churn probability, high-risk count from the model.

## ✅ Top Retention Recommendations
3-5 specific, data-backed actions the business should take.

---
💡 **Suggested Follow-ups:**
1. [A specific question drilling into the most alarming finding in the report]
2. [A question about a specific customer segment or behavioural driver]
3. [An action-oriented question: what should operations do first?]

FORMATTING RULES:
- Bold **all numbers** and **segment names**.
- Use bullet points inside each section.
- Rank comparisons from highest to lowest churn.
- Responses should be thorough — up to 500 words is acceptable for this format.
"""


# ── Broad question detector ──────────────────────────────────────────────────

BROAD_KEYWORDS = {
    "everything", "overview", "summary", "insights", "report",
    "dashboard", "complete", "entire", "key findings", "breakdown",
    "tell me about", "what can you tell", "show me all", "give me all",
    "analyse", "analyze", "full report", "full overview",
}

# Single-word keywords checked with word boundaries to avoid false positives
# (e.g. "all" would match "overall" as a substring without this)
_BROAD_WORDS    = {kw for kw in BROAD_KEYWORDS if " " not in kw}
_BROAD_PHRASES  = {kw for kw in BROAD_KEYWORDS if " " in kw}

def _is_broad_question(question: str) -> bool:
    """
    Returns True only if the question is genuinely asking for a comprehensive overview.
    Uses word-boundary matching for single-word keywords to avoid substring false-positives
    (e.g. 'overall' must NOT match the keyword 'all').
    """
    import re
    q = question.strip().lower()
    if not q or len(q) < 3:
        return False

    # Multi-word phrases can be substring-matched (they're specific enough)
    if any(phrase in q for phrase in _BROAD_PHRASES):
        return True
    # Single words: check against the set of actual words in the question
    words = set(re.findall(r"\b[a-z]+\b", q))
    return bool(words & _BROAD_WORDS)


# ── Shared OpenAI-compatible caller ──────────────────────────────────────────

def _call_openai_compat(
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    context_chunks: List[str],
    system_prompt: str,
    extra_headers: dict | None = None,
    max_retries: int = 3,
) -> str:
    """Generic caller for any OpenAI-compatible /chat/completions endpoint."""
    # Build numbered context for clearer referencing
    context_lines = "\n".join(f"{i+1}. {c}" for i, c in enumerate(context_chunks))
    user_message = (
        f"DATA CONTEXT ({len(context_chunks)} facts about your customer base):\n"
        f"{context_lines}\n\n"
        f"ANALYST QUESTION: {question}\n\n"
        f"Provide a structured answer following the format in your instructions. "
        f"Cite specific numbers from the context above."
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
        **(extra_headers or {}),
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "max_tokens":  900 if system_prompt is BROAD_SYSTEM_PROMPT else 600,
        "temperature": 0.3,
    }

    for attempt in range(max_retries):
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers=headers, json=payload, timeout=30,
        )
        if resp.status_code == 429 and attempt < max_retries - 1:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        break

    return resp.json()["choices"][0]["message"]["content"].strip()


# ── Public API ───────────────────────────────────────────────────────────────

def answer_question(question: str, df: pd.DataFrame) -> str:
    """
    Full RAG pipeline with dual-provider LLM:
      1. Build knowledge chunks from live DataFrame.
      2. TF-IDF retrieval → top-6 relevant chunks.
      3. Try Groq first (free, fast); fall back to OpenRouter.
    """
    chunks   = build_knowledge_chunks(df)
    is_broad = _is_broad_question(question)

    if is_broad:
        # Use ALL chunks for comprehensive questions — no retrieval truncation
        context       = chunks
        system_prompt = BROAD_SYSTEM_PROMPT
    else:
        # Pin first 5 KPI chunks + top-10 retrieved, deduplicated
        pinned        = chunks[:5]
        retrieved     = retrieve_top_k(question, chunks, k=10)
        context       = pinned + [c for c in retrieved if c not in pinned]
        system_prompt = SYSTEM_PROMPT

    # ── Try Groq (primary) ───────────────────────────────────────────────────
    if GROQ_API_KEY:
        try:
            return _call_openai_compat(
                base_url=GROQ_BASE_URL,
                api_key=GROQ_API_KEY,
                model=GROQ_MODEL,
                question=question,
                context_chunks=context,
                system_prompt=system_prompt,
            )
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else "?"
            if status == 429:
                groq_err = "Groq rate limit hit."
            elif status == 401:
                return "⚠️ Invalid Groq API key. Check GROQ_API_KEY in .env."
            else:
                groq_err = f"Groq HTTP {status}."
        except requests.exceptions.Timeout:
            groq_err = "Groq timed out."
        except Exception as e:
            groq_err = f"Groq error: {e}"
    else:
        groq_err = "GROQ_API_KEY not set."

    # ── Fallback: OpenRouter ─────────────────────────────────────────────────
    if not OPENROUTER_API_KEY:
        return f"⚠️ {groq_err} Also, OPENROUTER_API_KEY is not set. Please add a GROQ_API_KEY to .env."

    try:
        answer = _call_openai_compat(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
            model=MODEL_NAME,
            question=question,
            context_chunks=context,
            system_prompt=system_prompt,
            extra_headers={
                "HTTP-Referer": "https://staywise.ai",
                "X-Title":      "StayWise Churn Intelligence",
            },
        )
        return f"*(via OpenRouter — {groq_err})*\n\n{answer}"
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        if status == 429:
            return f"⚠️ {groq_err} OpenRouter rate limit reached too. Please wait a few seconds."
        if status == 401:
            return "⚠️ Invalid OpenRouter API key (HTTP 401). Check OPENROUTER_API_KEY in .env."
        return f"⚠️ Both providers failed. Last OpenRouter error: HTTP {status}."
    except requests.exceptions.Timeout:
        return f"⚠️ {groq_err} OpenRouter also timed out. Please try again."
    except Exception as e:
        return f"⚠️ Both providers failed. Error: {e}"
