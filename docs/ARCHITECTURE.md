# EcoMind AI — Architecture

## 1. Purpose

EcoMind AI answers sustainability questions and estimates a household's monthly
carbon footprint. It combines three things that are usually taught separately in
a Generative AI course: a retrieval pipeline (RAG), an agent workflow that
orchestrates tools, and an LLM integration that generates the final text.

The design goal was a system where every layer can be tested without an API key,
and where the boundary between "computed", "retrieved" and "generated" is always
visible to the user.

## 2. System overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                          Presentation layer                          │
│                                                                      │
│   Streamlit dashboard            FastAPI backend                     │
│   app/ui.py                      app/api.py                          │
│   • question + activity form     • GET  /health                      │
│   • metrics, answer, sources     • POST /ask                         │
│   • history table                • GET  /reports, /reports/{id}      │
└───────────────────────────────┬──────────────────────────────────────┘
                                │  one Python object, no HTTP between them
┌───────────────────────────────▼──────────────────────────────────────┐
│                       Agent orchestration layer                      │
│                         app/agent.py                                 │
│   understand → retrieve → calculate → recommend → generate → store   │
└───┬──────────────┬──────────────┬───────────────┬──────────────┬─────┘
    │              │              │               │              │
┌───▼────┐  ┌──────▼─────┐  ┌─────▼──────┐  ┌─────▼──────┐  ┌────▼─────┐
│ rag.py │  │calculator.py│ │recommend...│  │  llm.py    │  │database.py│
│ TF-IDF │  │ factors +  │  │ rule-based │  │ OpenAI-    │  │  SQLite  │
│ cosine │  │ validation │  │ actions    │  │ compatible │  │  reports │
└───┬────┘  └────────────┘  └────────────┘  └─────┬──────┘  └──────────┘
    │                                              │
┌───▼──────────────────┐                  ┌────────▼─────────────┐
│ data/knowledge_base/ │                  │ chat/completions API │
│ energy, transport,   │                  │ (optional: Demo Mode │
│ waste, water, food   │                  │  runs without it)    │
└──────────────────────┘                  └──────────────────────┘
```

`config.py` sits under every layer: it reads environment variables once and hands
an immutable `Settings` object to whatever needs it.

## 3. Module responsibilities

| Module | Responsibility | Never does |
| --- | --- | --- |
| `config.py` | Read env vars / `.env`, validate settings, expose `mode` | Touch the network or the database |
| `rag.py` | Load Markdown, chunk it, build the TF-IDF index, rank chunks and documents | Call a model or write files |
| `calculator.py` | Validate activity inputs, apply emission factors, produce the breakdown | Guess, or call a model |
| `recommendations.py` | Choose budget-labelled actions for the largest categories and the question's topic | Invent numbers that pretend to be measurements |
| `llm.py` | Build the prompt, call an OpenAI-compatible endpoint, map errors to `LLMError` | Do arithmetic, or decide what to say without context |
| `agent.py` | Run the six steps, choose LLM vs Demo vs fallback, persist the report | Contain HTTP or UI code |
| `database.py` | Create the schema, save and read reports | Hold business rules |
| `api.py` | HTTP validation, response schemas, status codes | Re-implement agent logic |
| `ui.py` | Render inputs and results, keep the session state | Re-implement agent logic |

The single rule that keeps this clean: **only `agent.py` knows about all the
others.** The API and the UI both call `EcoMindAgent.analyze(...)` and render the
result, so the two front ends can never drift apart.

## 4. Request lifecycle

```
User presses "Analyze"
        │
        ▼
ui.py / api.py  ── validate question + activity (Pydantic, HTTP 422 on failure)
        │
        ▼
agent.analyze(question, electricity_kwh, car_km, waste_kg)
        │
        ├─ 1. understand_question   normalise whitespace, reject empty/overlong
        ├─ 2. retrieve_knowledge    rag.search(question, top_k=4)
        │                            → chunks with document, heading, score
        ├─ 3. calculate_footprint   calculator.calculate_footprint(...)
        │                            → electricity / transport / waste / total
        ├─ 4. recommendations       recommendations.generate(footprint, question)
        ├─ 5. generate_answer       llm.generate(...) if a key exists
        │                            else _build_demo_answer(...)
        └─ 6. save_report           database.save_report(ReportRecord)
        │
        ▼
AgentResult → UI renders metrics, answer, sources, recommendations, history
            → API serialises the same fields as JSON
```

Each step appends to `result.trace`, which the UI displays. That trace is what
makes the "agent workflow" requirement visible instead of implied.

## 5. Retrieval pipeline

```
*.md files
   │  split_markdown_into_sections()   one section per Markdown heading
   ▼
sections (heading, body)
   │  chunk_text(size=180 words, overlap=40 words)
   ▼
57 chunks  ──►  TfidfVectorizer(stop_words=STOP_WORDS, ngram=(1,1), sublinear_tf)
   │                     │
   │                     └──► document matrix (5 rows) for the document prior
   ▼
chunk matrix (57 × 1111)
   │  query → same vectorizer → cosine similarity
   ▼
blended score = 0.7 × chunk_cosine + 0.3 × document_cosine
   │
   ▼
top-k chunks with document, heading, score, cosine
```

Chunk ids look like `energy.md::3::0`: file, section index, window index. They
are stable between runs, which makes them useful in the stored report and in the
evaluation output.

## 6. Data model

One table. Every column exists because a report needs it to be reproducible.

| Column | Meaning |
| --- | --- |
| `id` | UUID4 hex, primary key |
| `created_at` | UTC ISO-8601 timestamp |
| `question` | The normalised question |
| `answer` | The exact text the user saw |
| `mode` | `llm`, `demo` or `fallback` |
| `model` | Model name when the LLM answered |
| `electricity_kwh`, `car_km`, `waste_kg` | The validated inputs |
| `electricity_kg`, `transport_kg`, `waste_co2e_kg`, `total_kg` | The calculation |
| `highest_category` | Largest contributor at the time |
| `sources_json` | Retrieved sources (document, heading, score, excerpt) |

Storing the inputs *and* the outputs means an old report can still be explained
after the emission factors change.

## 7. Degradation strategy

The application has three answer modes, and it never blurs them:

| Situation | Mode | What the user sees |
| --- | --- | --- |
| `OPENAI_API_KEY` set, call succeeds | `llm` | Model answer grounded in the cited chunks |
| No key configured | `demo` | Excerpts + calculator output, with a clear Demo Mode notice |
| Key set, call fails (timeout, 401, bad payload) | `fallback` | The same grounded answer plus the failure reason |

Retrieval and calculation are never conditional on the LLM. That is what makes
the project demonstrable on a laptop with no credits and no internet.

## 8. Extension points

- **Swap the retriever.** `KnowledgeBase` exposes `search` and `search_documents`.
  A sentence-transformer retriever only has to implement those two methods; the
  agent and the evaluation script do not change.
- **Swap the model provider.** `OPENAI_BASE_URL` + `OPENAI_MODEL` cover OpenAI,
  Azure-style gateways, Groq, Together, Ollama and LM Studio.
- **Add knowledge.** Drop another `.md` file into `data/knowledge_base/`; the
  index rebuilds on the next start. Nothing else to edit.
- **Add a recommendation rule.** Append a tier to `ELECTRICITY_TIERS`,
  `TRANSPORT_TIERS` or `WASTE_TIERS` in `recommendations.py`.
- **Replace the factors.** `calculator.py` keeps them as named constants with
  comments, so a country-specific set is a four-line change.

## 9. What this architecture deliberately does not include

No message queue, no vector database, no authentication layer, no container
orchestration and no background workers. Each of those would add moving parts
without teaching anything extra about RAG, agents or grounding, and the project
must stay small enough to be read in one sitting during a discussion.
