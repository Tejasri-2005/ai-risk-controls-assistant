"""Streamlit UI: upload a PDF, ask questions, generate a risk summary, view the audit log."""
import hashlib
import os
import tempfile

import pandas as pd
import streamlit as st

from src.config import GOOGLE_API_KEY
from src.guardrails import detect_pii, sanitize_question
from src.loader import load_and_split
from src.logger import fetch_logs, init_db, log_interaction
from src.rag_chain import answer_question
from src.risk_analyzer import analyze_risks
from src.vectorstore import build_vectorstore

st.set_page_config(page_title="AI Risk & Controls Assistant", page_icon="🛡️", layout="wide")
init_db()

for key, default in [("db", None), ("doc_name", None), ("history", []), ("risks", None)]:
    st.session_state.setdefault(key, default)

st.title("🛡️ AI Risk & Controls Assistant")
st.caption("Ask questions about a policy or compliance document. Answers come only from the document, with page citations.")

# ---------------- Sidebar: upload ----------------
with st.sidebar:
    st.header("1. Upload document")
    if not GOOGLE_API_KEY:
        st.error("GOOGLE_API_KEY missing. Copy .env.example to .env and add your key.")
    uploaded = st.file_uploader("PDF file", type="pdf")

    if uploaded and st.button("Process document", type="primary"):
        data = uploaded.getvalue()
        collection = "doc_" + hashlib.md5(data).hexdigest()[:12]
        tmp_path = None
        try:
            with st.spinner("Reading and indexing the document (first run downloads the embedding model)..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(data)
                    tmp_path = tmp.name
                chunks = load_and_split(tmp_path, display_name=uploaded.name)
                st.session_state.db = build_vectorstore(chunks, collection)
                st.session_state.doc_name = uploaded.name
                st.session_state.history = []
                st.session_state.risks = None

            pii = detect_pii(" ".join(c.page_content for c in chunks))
            st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")
            if pii:
                st.warning("Possible personal data detected: " + ", ".join(pii) +
                           ". Avoid uploading sensitive documents to external LLM services.")
            log_interaction(uploaded.name, "upload", "", f"Indexed {len(chunks)} chunks",
                            flagged=bool(pii), flag_reason="PII detected: " + ", ".join(pii) if pii else "")
        except Exception as e:
            st.error(f"Could not process the file: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    if st.session_state.doc_name:
        st.info(f"Active document: **{st.session_state.doc_name}**")

# ---------------- Main tabs ----------------
tab_qa, tab_risk, tab_log = st.tabs(["💬 Ask questions", "⚠️ Risk summary", "📋 Audit log"])

with tab_qa:
    if st.session_state.db is None:
        st.info("Upload and process a PDF from the sidebar to begin.")
    else:
        with st.form("qa_form", clear_on_submit=True):
            question = st.text_input("Your question", placeholder="e.g. What approval is needed for vendor payments?")
            submitted = st.form_submit_button("Ask")

        if submitted:
            check = sanitize_question(question)
            doc = st.session_state.doc_name
            if not check["ok"]:
                st.warning(check["reason"])
                log_interaction(doc, "question", question, "BLOCKED", flagged=True, flag_reason=check["reason"])
            else:
                try:
                    with st.spinner("Searching document and generating answer..."):
                        result = answer_question(st.session_state.db, check["question"])
                    st.session_state.history.append({"q": check["question"], **result})
                    log_interaction(
                        doc, "question", check["question"], result["answer"],
                        pages=sorted({s["page"] for s in result["sources"]}),
                        confidence=result["confidence"],
                        flagged=result["flagged"], flag_reason=result["flag_reason"],
                    )
                except Exception as e:
                    st.error(f"Something went wrong: {e}")

        for item in reversed(st.session_state.history):
            st.markdown(f"**Q: {item['q']}**")
            st.write(item["answer"])
            badge = {"high": "🟢", "medium": "🟡", "low": "🔴"}[item["confidence_label"]]
            st.caption(f"{badge} Retrieval confidence: {item['confidence']:.2f} ({item['confidence_label']})")
            if item["flagged"]:
                st.warning(f"Flagged for review: {item['flag_reason']}")
            with st.expander("View source passages"):
                for s in item["sources"]:
                    st.markdown(f"**Page {s['page']}** (similarity {s['confidence']:.2f})")
                    st.text(s["text"])
            st.divider()

with tab_risk:
    if st.session_state.db is None:
        st.info("Upload and process a PDF from the sidebar to begin.")
    else:
        if st.button("Generate risk summary"):
            try:
                with st.spinner("Analysing document for risks and control gaps..."):
                    st.session_state.risks = analyze_risks(st.session_state.db)
                log_interaction(st.session_state.doc_name, "risk_summary", "",
                                f"{len(st.session_state.risks)} risks identified",
                                pages=sorted({r.get('page') for r in st.session_state.risks}))
            except Exception as e:
                st.error(f"Could not generate the summary: {e}. Try again.")

        if st.session_state.risks:
            df = pd.DataFrame(st.session_state.risks)
            order = {"High": 0, "Medium": 1, "Low": 2}
            df = df.sort_values("severity", key=lambda s: s.map(order).fillna(3))
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Download as CSV", df.to_csv(index=False), "risk_summary.csv", "text/csv")
            st.caption("AI-generated. Verify every item against the cited page before relying on it.")

with tab_log:
    st.caption("Every upload, question and risk summary is recorded here (SQLite).")
    logs = fetch_logs()
    st.dataframe(logs, use_container_width=True, hide_index=True)
