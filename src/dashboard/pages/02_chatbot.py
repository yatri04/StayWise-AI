"""
Chatbot Page — StayWise Dashboard.
AI-powered analyst assistant using RAG over live warehouse data.
Features:
  - Persistent in-session chat history
  - Follow-up question buttons parsed from AI response
  - All Q&A saved to SQLite `chat_history` table
  - Recent questions shown in sidebar
"""
import sys
import re
import importlib
import uuid
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
from src.warehouse.sqlite_client import query, execute

st.set_page_config(page_title="StayWise AI Chatbot", page_icon="🤖", layout="wide")

# ── Ensure chat_history table exists ──────────────────────────────────────────
execute("""
    CREATE TABLE IF NOT EXISTS chat_history (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT    NOT NULL DEFAULT 'default',
        question  TEXT    NOT NULL,
        answer    TEXT    NOT NULL,
        is_broad  INTEGER NOT NULL DEFAULT 0,
        asked_at  TEXT    NOT NULL
    )
""")

# Safe schema migration if the table exists but is missing session_id
try:
    execute("ALTER TABLE chat_history ADD COLUMN session_id TEXT DEFAULT 'default'")
except Exception:
    pass


# ── Parse follow-up questions from LLM response ───────────────────────────────
def extract_followups(text: str) -> tuple[str, list[str]]:
    """
    Splits the LLM response into (main_answer, [followup1, followup2, followup3]).
    Looks for the '💡 **Suggested Follow-ups:**' section.
    """
    separator = "💡 **Suggested Follow-ups:**"
    if separator not in text:
        return text.strip(), []

    parts      = text.split(separator, 1)
    main       = parts[0].rstrip("-\n ").strip()
    followup_block = parts[1].strip()

    # Extract numbered lines (1. or **1.**) or bullet points (- or *)
    followups = re.findall(r"^\s*(?:(?:\*\*)?\d+\.(?:\*\*)?|[-*])\s+(.+)$", followup_block, re.MULTILINE)
    
    # Clean up any trailing asterisks or markdown artifacts
    cleaned = []
    for f in followups[:3]:
        f = re.sub(r"\*\*$", "", f).strip()
        if f: cleaned.append(f)
        
    return main, cleaned

# ── Save to SQLite ─────────────────────────────────────────────────────────────
def save_chat(session_id: str, question: str, answer: str, is_broad: bool) -> None:
    execute(
        "INSERT INTO chat_history (session_id, question, answer, is_broad, asked_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, question, answer[:2000], int(is_broad), datetime.now().isoformat(timespec="seconds")),
    )

# ── Load recent sessions from DB ───────────────────────────────────────────────
@st.cache_data(ttl=10, show_spinner=False)
def load_recent_sessions(n: int = 15) -> pd.DataFrame:
    # Get the earliest question per session to use as the title
    return query(f"""
        SELECT session_id, MIN(asked_at) as created_at, question as title
        FROM chat_history
        GROUP BY session_id
        ORDER BY created_at DESC
        LIMIT {n}
    """)

# ── Load warehouse data (cached) ───────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def load_joined_df() -> pd.DataFrame:
    try:
        return query("""
            SELECT s.*, g.churn_probability, g.risk_segment, g.cluster_id
            FROM silver_customers s
            LEFT JOIN gold_fact_customers g ON s.CustomerID = g.CustomerID
        """)
    except Exception:
        try:
            return query("SELECT * FROM silver_customers")
        except Exception:
            # Absolute fallback if database doesn't exist at all
            return pd.DataFrame()

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🤖 StayWise AI — Churn Intelligence Assistant")
st.caption(
    "Ask anything about your customers, churn rates, risk segments, or model performance. "
    "Powered by live warehouse data + Groq AI."
)

# ── Session state ──────────────────────────────────────────────────────────────

def start_new_session():
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 Hi! I'm the **StayWise AI** assistant. I can answer questions "
                "about your customer churn data, risk segments, ML model performance, "
                "and retention strategies.\n\n"
                "Try asking: *\"What is our current churn rate?\"* or pick a suggestion from the sidebar."
            ),
            "followups": [],
        }
    ]

def load_session(session_id: str):
    st.session_state.session_id = session_id
    rows = query("SELECT question, answer FROM chat_history WHERE session_id=? ORDER BY id ASC", params=(session_id,))
    st.session_state.messages = []
    
    # Render all historical messages
    for _, row in rows.iterrows():
        # User message
        st.session_state.messages.append({"role": "user", "content": row["question"], "followups": []})
        # Assistant message with extracted follow-ups
        main_answer, followups = extract_followups(row["answer"])
        st.session_state.messages.append({
            "role": "assistant", 
            "content": main_answer, 
            "followups": followups
        })

if "session_id" not in st.session_state:
    start_new_session()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 💡 Suggested Questions")
    suggestions = [
        "Tell me everything about our customers",
        "What is the overall churn rate?",
        "Which payment mode has the highest churn?",
        "How many customers are at high risk?",
        "What is the average satisfaction score for churned customers?",
        "Which tenure group has the worst churn?",
        "How does the complaint rate affect churn?",
        "What does the ML model predict for our customer base?",
    ]
    for q in suggestions:
        if st.button(q, key=f"sug_{q[:25]}", use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button("➕ New Chat", use_container_width=True):
        start_new_session()
        st.session_state.pop("pending_question", None)
        st.rerun()

    # ── Chat Sessions from DB ──────────────────────────────────────────────────
    st.markdown("### 🕒 Chat History")
    try:
        recent = load_recent_sessions(15)
        if recent.empty:
            st.caption("No history yet.")
        else:
            for _, row in recent.iterrows():
                ts = row["created_at"][:10] # Just the date
                title = row['title'][:35] + "…" if len(row['title']) > 35 else row['title']
                # Highlight active session
                prefix = "▶" if row["session_id"] == st.session_state.session_id else "💬"
                if st.button(f"{prefix} {title}\n{ts}",
                             key=f"hist_{row['session_id']}",
                             use_container_width=True):
                    load_session(row["session_id"])
                    st.rerun()
    except Exception:
        st.caption("History unavailable.")

    st.markdown("---")
    st.caption("⚠️ Answers are AI-generated from live warehouse data.")

# ── Render chat history ────────────────────────────────────────────────────────
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "🧑‍💼"):
        st.markdown(msg["content"])
        # Render follow-up buttons only for the last assistant message
        if msg["role"] == "assistant" and msg.get("followups") and i == len(st.session_state.messages) - 1:
            st.markdown("---")
            cols = st.columns(len(msg["followups"]))
            for col, fq in zip(cols, msg["followups"]):
                with col:
                    if st.button(f"💬 {fq}", key=f"fup_{i}_{fq[:20]}", use_container_width=True):
                        st.session_state.pending_question = fq

# ── Question handler ───────────────────────────────────────────────────────────
def handle_question(question: str):
    q_clean = question.strip()
    if not q_clean:
        return

    st.session_state.messages.append({"role": "user", "content": q_clean, "followups": []})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(q_clean)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking…"):
            try:
                df = load_joined_df()
                if df is None or df.empty:
                    raw_answer = "⚠️ No data found in the warehouse. Please run the ETL pipeline first."
                    is_broad   = False
                else:
                    import src.genai.chat as _chat_mod
                    importlib.reload(_chat_mod)
                    raw_answer = _chat_mod.answer_question(q_clean, df)
                    is_broad   = _chat_mod._is_broad_question(q_clean)
                    
                    if not raw_answer:
                        raw_answer = "⚠️ The AI returned an empty response. Please try asking differently."
            except Exception as e:
                raw_answer = f"⚠️ Could not generate an answer (Error: {str(e)})"
                is_broad   = False

        main_answer, followups = extract_followups(raw_answer)
        st.markdown(main_answer)

        # Render follow-up buttons inline
        if followups:
            st.markdown("---")
            cols = st.columns(len(followups))
            for col, fq in zip(cols, followups):
                with col:
                    if st.button(f"💬 {fq}", key=f"fup_new_{fq[:20]}", use_container_width=True):
                        st.session_state.pending_question = fq

    # Save to session + DB
    st.session_state.messages.append({
        "role":     "assistant",
        "content":  main_answer,
        "followups": followups,
    })
    try:
        save_chat(st.session_state.session_id, q_clean, main_answer, is_broad)
        load_recent_sessions.clear()   # Invalidate sidebar cache
    except Exception:
        pass  # Never crash on logging failure

# ── Routing ────────────────────────────────────────────────────────────────────
if "pending_question" in st.session_state:
    q = st.session_state.pop("pending_question")
    handle_question(q)
    st.rerun()

if prompt := st.chat_input("Ask about your churn data…"):
    handle_question(prompt)
