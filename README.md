# 🛡️ AI Risk & Controls Assistant

A GenAI tool that reads a policy or compliance PDF, answers questions strictly from the document with page citations, and generates a structured risk and control-gap table. It includes built-in AI governance controls: guardrails, confidence checks, PII warnings and an audit log.

## Why this project
Risk and compliance teams spend days reading long documents. This tool speeds up first-pass review while keeping answers traceable and checkable.

## Features
- **Ask questions** about an uploaded PDF; answers cite page numbers and show source passages
- **Risk summary**: table of risks, severity, existing control, suggested control and evidence page (CSV download)
- **Guardrails**: prompt-injection screening, input length limits, low-confidence refusal
- **Data governance**: PII scan on upload, SQLite audit trail of every interaction
- **AI risk register**: see [docs/ai_risk_register.md](docs/ai_risk_register.md)

## Architecture
```
PDF -> chunks -> embeddings (MiniLM) -> ChromaDB
Question -> guardrails -> retrieve top-k -> confidence check -> Gemini (answer only from context)
         -> answer + sources + confidence -> SQLite audit log -> Streamlit UI
```

## Tech stack
Python, LangChain, ChromaDB, Sentence-Transformers, Google Gemini API, Streamlit, SQLite, Pandas, Pytest

## Setup
```bash
git clone <your-repo-url>
cd ai-risk-controls-assistant
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# open .env and paste your free Gemini API key from https://aistudio.google.com
streamlit run app.py
```

## Run tests
```bash
python -m pytest tests -v
```

## Project structure
```
app.py                 Streamlit UI
src/config.py          Settings
src/loader.py          PDF loading and chunking
src/vectorstore.py     ChromaDB + embeddings
src/rag_chain.py       Retrieval + grounded answering
src/risk_analyzer.py   Structured risk extraction
src/guardrails.py      Input checks, PII scan, confidence
src/logger.py          SQLite audit log
docs/                  Risk register
tests/                 Unit tests
```

## Limitations
Text-based PDFs only (no OCR). Confidence threshold is a heuristic. AI output must be verified by a human reviewer.

## Screenshots
Add screenshots or a demo GIF here.
