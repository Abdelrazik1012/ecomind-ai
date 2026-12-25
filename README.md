# 🌱 EcoMind AI — Intelligent Sustainability Assistant

A complete, working Generative AI project: a sustainability assistant that
retrieves from a local knowledge base (RAG), estimates a household carbon
footprint with deterministic Python, orchestrates the work through an explicit
agent workflow, and generates a grounded answer with an OpenAI-compatible model —
while remaining fully usable with no API key at all.

**Stack:** Python 3.11 · FastAPI · Streamlit · SQLite · scikit-learn (TF-IDF) ·
Pydantic · Pytest · python-dotenv · httpx

---

## Table of contents

1. [Overview](#1-overview)
2. [Problem statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Features](#4-features)
5. [Technologies used](#5-technologies-used)
6. [Architecture](#6-architecture)
7. [Project structure](#7-project-structure)
8. [Installation](#8-installation)
9. [Environment configuration](#9-environment-configuration)
10. [How to run](#10-how-to-run)
11. [API endpoints](#11-api-endpoints)
12. [Testing](#12-testing)
13. [Retrieval evaluation](#13-retrieval-evaluation)
14. [Demo Mode and answer modes](#14-demo-mode-and-answer-modes)
15. [Limitations and future improvements](#15-limitations-and-future-improvements)

---

## 1. Overview

EcoMind AI answers questions such as *"How can I cut my electricity bill without
spending money?"* and, given monthly activity numbers, tells the user where their
emissions actually come from and what to change first.

It is not a chatbot wrapper. Each answer is assembled from four inspectable parts:

| Part | Produced by | Visible to the user as |
| --- | --- | --- |
| Retrieved knowledge | TF-IDF + cosine similarity over five Markdown documents | "Retrieved knowledge" list with file, section and relevance score |
| Footprint calculation | Deterministic Python with documented emission factors | Four metrics and a per-category chart |
| Recommendations | Rule tables keyed on the largest category | Action cards with cost labels |
| Generated text | An OpenAI-compatible chat model, or the Demo Mode composer | The answer, with a badge saying which mode produced it |

## 2. Problem statement

People who want to reduce their environmental impact face three obstacles:

1. **No personal baseline.** "Go green" advice is generic because the adviser does
   not know whether the user's emissions come from electricity, a car, or waste.
2. **Unreliable numbers.** General-purpose chatbots produce plausible but
   unverifiable figures, and cannot show where an answer came from.
3. **Advice that ignores money.** Recommendations that assume solar panels and a
   new car are useless to someone on a budget.

EcoMind AI addresses each: it calculates a baseline from the user's own monthly
activity, grounds every factual claim in a retrieved document that is shown
alongside the answer, and labels every recommendation with its cost so a free
action is always available.

## 3. Objectives

1. Implement a complete RAG pipeline: load, chunk, overlap, vectorise, retrieve by
   cosine similarity, ground the prompt, and return sources with scores.
2. Implement an agent workflow that coordinates retrieval, calculation,
   recommendation and generation as separate, readable steps.
3. Keep numeric work out of the language model: every figure must be reproducible.
4. Work without any API key, without pretending a model answered.
5. Expose the same core through a REST API and a non-programmer-friendly dashboard.
6. Persist every interaction so it can be reviewed later.
7. Be testable: automated tests for the calculator, retrieval, the agent and the
   API, all runnable offline.

## 4. Features

**Retrieval-Augmented Generation**
- Five substantive knowledge documents (energy, transport, waste, water, food),
  ~600-1100 words each, written as real reference material.
- Section-aware chunking (57 chunks) with 25% word overlap.
- TF-IDF (unigrams, sublinear term frequency, curated stop words) and cosine
  similarity, plus a document-level prior that corrects a known short-document
  bias.
- Every result carries its filename, section heading, relevance score and raw
  cosine similarity.

**Agent workflow**
- Six explicit steps, recorded in a trace that the UI displays:
  understand → retrieve → calculate → recommend → generate → store.
- Three answer modes (`llm`, `demo`, `fallback`) that are never confused.

**Carbon footprint calculator**
- Electricity (kWh), car travel (km) and household waste (kg) per month.
- Per-category emissions, total, annual projection, percentage shares, largest
  category, and a comparison against an illustrative per-person average.
- Negative, non-finite and absurdly large inputs are rejected with clear messages.

**Recommendations**
- Tiered by the size of each category, so advice escalates with usage.
- Ordered by the user's largest category, with one tip for the topic they asked
  about placed first.
- Every action is cost-labelled (`No cost`, `Low cost`, `Investment`) and always
  includes at least one zero-cost option.

**Interfaces**
- FastAPI backend with `/health`, `/ask`, `/reports`, `/reports/{id}` and
  interactive docs at `/docs`.
- Streamlit dashboard: branded header, question box, three activity inputs,
  metrics, chart, answer, recommendations, sources, workflow trace and history.
- SQLite storage that is created automatically on first start.

**Robustness**
- No API key → Demo Mode, fully functional.
- API key present but the call fails → transparent fallback, not a crash.
- Invalid input → HTTP 422 with a specific reason.
- 136 automated tests, no network required.

## 5. Technologies used

| Technology | Role in the project |
| --- | --- |
| Python 3.11+ | Language; modern typing (`str | None`, dataclasses) |
| FastAPI | REST backend, request validation, automatic OpenAPI docs |
| Uvicorn | ASGI server for FastAPI |
| Streamlit | Dashboard for non-programmers |
| SQLite (`sqlite3`) | Local persistence of reports |
| scikit-learn | `TfidfVectorizer` and `cosine_similarity` for retrieval |
| NumPy | Matrix operations behind the retrieval scoring |
| Pandas | Small history and chart tables in the UI |
| Pydantic | Input validation shared by API and UI |
| httpx | HTTP client for the LLM endpoint, mockable in tests |
| python-dotenv | Loading `.env` configuration |
| Pytest | Unit and integration tests |

## 6. Architecture

```
Streamlit (app/ui.py)        FastAPI (app/api.py)
        └──────────────┬──────────────┘
                       ▼
             EcoMindAgent (app/agent.py)
        understand → retrieve → calculate
        → recommend → generate → store
          │          │          │         │
     app/rag.py  app/calculator.py  app/llm.py  app/database.py
          │                       (optional)
   data/knowledge_base/*.md     chat/completions API
```

Two design rules hold the system together:

1. **Only the agent knows about all the components.** The API and the UI are thin
   adapters around `EcoMindAgent.analyze(...)`, so they cannot drift apart.
2. **Computation and generation are separate.** The LLM is given the calculated
   numbers and told to use them verbatim; it never does arithmetic.

Full diagrams, the request lifecycle and the data model are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). The reasoning behind each choice
(including rejected alternatives) is in
[`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md).

## 7. Project structure

```
EcoMind_AI/
├── app/
│   ├── __init__.py           package metadata
│   ├── agent.py              six-step workflow, Demo Mode composer, fallback
│   ├── api.py                FastAPI app and response schemas
│   ├── calculator.py         emission factors, validation, footprint breakdown
│   ├── config.py             environment-driven immutable settings
│   ├── database.py           SQLite schema, save, list, get
│   ├── llm.py                OpenAI-compatible client, prompt, error mapping
│   ├── rag.py                chunking, TF-IDF index, chunk and document ranking
│   ├── recommendations.py    tiered, budget-labelled, topic-aware advice
│   └── ui.py                 Streamlit dashboard
├── data/
│   └── knowledge_base/
│       ├── energy.md
│       ├── food.md
│       ├── transport.md
│       ├── waste.md
│       └── water.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DESIGN_DECISIONS.md
│   └── EVALUATION.md
├── scripts/
│   └── evaluate_retrieval.py 24-question retrieval benchmark
├── tests/
│   ├── conftest.py
│   ├── test_agent.py
│   ├── test_api.py
│   ├── test_calculator.py
│   ├── test_database.py
│   ├── test_llm.py
│   ├── test_rag.py
│   └── test_recommendations.py
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## 8. Installation

Requires **Python 3.11 or newer**.

```bash
# 1. Enter the project folder
cd EcoMind_AI

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

No model download, no database server and no API key are needed to run
everything except live LLM generation.

## 9. Environment configuration

The application runs with **zero configuration**. To enable real LLM generation,
copy the example file and add a key:

```bash
cp .env.example .env
```

Then edit `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(empty)* | Empty means Demo Mode. Required for LLM answers. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint (Groq, Together, Ollama, LM Studio, Azure-style gateways) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Any model that endpoint serves |
| `OPENAI_TIMEOUT_SECONDS` | `30` | Request timeout |
| `OPENAI_TEMPERATURE` | `0.2` | Generation temperature |
| `OPENAI_MAX_TOKENS` | `700` | Answer length cap |
| `ECOMIND_TOP_K` | `4` | Chunks retrieved per question |
| `ECOMIND_CHUNK_SIZE` | `180` | Words per chunk |
| `ECOMIND_CHUNK_OVERLAP` | `40` | Overlap between neighbouring chunks |
| `ECOMIND_DB_PATH` | `./data/ecomind.db` | SQLite file location |
| `ECOMIND_KNOWLEDGE_DIR` | `./data/knowledge_base` | Knowledge folder |

Example for a local Ollama server:

```bash
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=llama3.1
```

`.env` is git-ignored; `.env.example` documents every variable. Keys are never
hard-coded, logged, or written to the database.

## 10. How to run

### Dashboard (recommended for a demo)

```bash
streamlit run app/ui.py
```

Opens on <http://localhost:8501>. Enter a question, adjust the three monthly
figures, press **Analyze my impact**.

### API

```bash
uvicorn app.api:app --reload
```

- API root: <http://127.0.0.1:8000>
- Interactive docs: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

Example request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
        "question": "How can I reduce my electricity use at home?",
        "electricity_kwh": 300,
        "car_km": 450,
        "waste_kg": 30
      }'
```

### Both at once

Two terminals: `uvicorn app.api:app` in one, `streamlit run app/ui.py` in the
other. They share the same SQLite file, so a report created through the API shows
up in the dashboard history.

## 11. API endpoints

| Method | Path | Body / query | Returns |
| --- | --- | --- | --- |
| `GET` | `/` | — | Service name, version, endpoint list |
| `GET` | `/health` | — | `status`, `mode`, `llm_model`, knowledge-base stats, `reports_stored`, database path |
| `POST` | `/ask` | `question` (3-1000 chars), `electricity_kwh`, `car_km`, `waste_kg` (all ≥ 0, default 0) | Answer, mode, model, sources, footprint, recommendations, trace, `report_id`, `latency_ms` |
| `GET` | `/reports` | `limit` (1-100, default 10) | `count` and the newest reports |
| `GET` | `/reports/{id}` | — | One stored report, including its answer and sources |

Example `/ask` response (abridged):

```json
{
  "report_id": "9f2c...",
  "created_at": "2026-12-26T00:15:04+00:00",
  "question": "How can I reduce my electricity use at home?",
  "answer": "> **Demo Mode.** No LLM credentials are configured, ...",
  "mode": "demo",
  "model": null,
  "sources": [
    {"document": "energy.md", "heading": "Household Energy Efficiency",
     "score": 0.152, "cosine": 0.185, "excerpt": "Electricity is usually ..."}
  ],
  "footprint": {
    "inputs": {"electricity_kwh": 300.0, "car_km": 450.0, "waste_kg": 30.0},
    "electricity_kg": 135.0,
    "transport_kg": 86.4,
    "waste_co2e_kg": 17.4,
    "total_kg": 238.8,
    "annual_total_kg": 2865.6,
    "highest_category": "Electricity",
    "shares": {"Electricity": 0.5653, "Transport": 0.3618, "Waste": 0.0729}
  },
  "recommendations": [
    {"category": "Electricity", "title": "Set the air conditioner to 25-26 C",
     "cost": "No cost", "est_saving": "10-20% of cooling energy", "detail": "..."}
  ],
  "trace": [
    {"step": "understand_question", "status": "ok", "detail": "..."},
    {"step": "retrieve_knowledge", "status": "ok", "detail": "4 chunk(s) from ..."},
    {"step": "calculate_footprint", "status": "ok", "detail": "238.80 kg CO2e ..."},
    {"step": "generate_recommendations", "status": "ok", "detail": "4 action(s)"},
    {"step": "generate_answer", "status": "demo", "detail": "..."},
    {"step": "save_report", "status": "ok", "detail": "report 9f2c..."}
  ],
  "latency_ms": 42.7
}
```

Validation failures return HTTP 422 with a `detail` explaining which field was
rejected; an unknown report id returns 404.

## 12. Testing

```bash
pytest                                  # all 136 tests
pytest tests/test_calculator.py         # one file
pytest -v                               # per-test names
pytest tests/test_rag.py -k retrieval   # filter by name
```

The suite needs no network and no API key: the LLM is replaced by `httpx`'s mock
transport and by fake clients. It covers factor maths, input validation, chunk
overlap, retrieval ranking, Demo Mode, LLM failure and fallback, persistence and
every API status code.

Measured result on the delivered version: **136 passed**.

## 13. Retrieval evaluation

```bash
python scripts/evaluate_retrieval.py            # table and pass/fail
python scripts/evaluate_retrieval.py --verbose  # show retrieved chunks
python scripts/evaluate_retrieval.py --json     # machine-readable
```

Latest result over 24 hand-written questions:

| Metric | Result |
| --- | --- |
| Document hit@1 | 22/24 (91.7%) |
| Document hit@3 | 24/24 (100%) |
| MRR | 0.958 |
| Chunk keyword hit@3 | 24/24 (100%) |

The two questions that rank the expected document second are analysed in
[`docs/EVALUATION.md`](docs/EVALUATION.md), together with the development history
behind the current retrieval settings.

## 14. Demo Mode and answer modes

| Situation | `mode` | What happens |
| --- | --- | --- |
| No `OPENAI_API_KEY` | `demo` | Retrieval and calculation run normally; the answer is composed from retrieved excerpts and calculator output, with an explicit notice that no model was used |
| Key configured, call succeeds | `llm` | The model writes the answer from the retrieved chunks and the calculated numbers, citing `[1]`, `[2]` |
| Key configured, call fails | `fallback` | The same grounded answer, plus the failure reason — retrieval and calculation are never discarded |

Demo Mode is a first-class mode, not a degraded one: reports are stored, sources
are shown, recommendations are generated, and the mode is recorded in the
database so history stays honest.

## 15. Limitations and future improvements

**Limitations**

- Emission factors are illustrative averages, not country-specific data, so every
  footprint figure is an estimate.
- TF-IDF has no synonym understanding: "faucet" will not match "tap". A question
  phrased entirely outside the documents' vocabulary retrieves nothing (which the
  system says, rather than inventing an answer).
- The knowledge base is small (five documents, 57 chunks) and English-only.
- The generated answer's *quality* is not measured automatically; retrieval and
  calculation are.
- Single user, no authentication, local SQLite only.

**Future improvements**

1. Optional sentence-transformer retrieval behind the same `search` interface,
   with the TF-IDF path kept as the offline default.
2. Country-specific emission factors and a per-user profile (household size,
   city, tariff) for a more accurate baseline.
3. Streaming answers in the UI and per-stage latency reporting.
4. Arabic knowledge documents and an Arabic answer mode.
5. Multi-month tracking: store each month's footprint and chart the trend.
6. An LLM-as-judge evaluation of faithfulness (does every claim map to a cited
   chunk?) alongside the existing retrieval metrics.
7. User accounts and report ownership if the project ever leaves a single laptop.

---

### Documentation map

| File | Contents |
| --- | --- |
| `docs/ARCHITECTURE.md` | Component diagram, request lifecycle, retrieval pipeline, data model, extension points |
| `docs/DESIGN_DECISIONS.md` | Twelve decisions with context, alternatives and consequences |
| `docs/EVALUATION.md` | Test inventory, retrieval metrics, calculation verification, limitations |

*EcoMind AI is an academic Generative AI project. Emission factors are
illustrative and all footprint values are estimates.*
