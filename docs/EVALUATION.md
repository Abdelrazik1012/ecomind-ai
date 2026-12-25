# Evaluation

## 1. What is being evaluated, and why

A Generative AI project can fail in four different ways, so four different things
are measured:

| Question | How it is answered here |
| --- | --- |
| Are the numbers right? | Unit tests with exact expected values, plus a hand-checked example |
| Does retrieval find the right passage? | A 24-question evaluation set with hit@1, hit@3, MRR and chunk-keyword coverage |
| Does the workflow behave under failure? | Tests for Demo Mode, LLM outage, invalid input, empty knowledge match |
| Does the API honour its contract? | `TestClient` tests for every endpoint and every 422 case |

Nothing here is measured by asking the model whether it did well.

## 2. Automated test suite

Run with:

```bash
pytest
```

**136 tests, all passing, no network access, no API key required.**

| File | Tests | What it covers |
| --- | --- | --- |
| `tests/test_calculator.py` | 26 | Factor maths per category, totals, shares, annual projection, highest-category selection, zero activity, negative / infinite / boolean / non-numeric / oversized inputs, Pydantic rejection, `to_dict` contract |
| `tests/test_rag.py` | 38 | Document loading, chunk uniqueness and size, real overlap between neighbours, section splitting, 14 retrieval questions whose expected document must rank first, score bounds, sorting, `top_k`, empty and unrelated queries, missing/empty knowledge directory |
| `tests/test_agent.py` | 17 | Demo Mode output, the six trace steps, persistence, history ordering, health payload, question validation, negative activity, LLM success path, LLM failure path, fallback report stored with its mode |
| `tests/test_api.py` | 17 | `/`, `/health`, `/ask`, `/reports`, `/reports/{id}`, OpenAPI schema, defaults, every 422 case, 404 for an unknown id, no report stored after a rejected request |
| `tests/test_llm.py` | 11 | Prompt content (context, calculator numbers, question), outgoing URL/headers/body, trailing-slash base URL, 401, timeout, connection error, missing message, empty answer, non-JSON body, no key |
| `tests/test_database.py` | 9 | Schema creation and idempotence, save/get round-trip, newest-first ordering, limit, count, clear, unknown id, serialisation shape |
| `tests/test_recommendations.py` | 18 | Largest-category ordering, second-category coverage, topic routing for 7 questions, cost labels, guaranteed free action, limits, duplicate titles, tier escalation, starter advice for zero activity |

The tests are written to fail on regressions that matter: a wrong factor, a
retrieval change that reorders documents, an error path that stops being
transparent, or an API field that disappears.

## 3. Retrieval evaluation

### Method

`scripts/evaluate_retrieval.py` holds 24 questions written the way a user would
ask them, spread across the five documents. Each case declares:

- the **expected document** (the file that must be retrieved), and
- **keywords** the retrieved passages should contain (so a right document with
  the wrong passage is not counted as a success).

Two metrics are reported:

- **Document hit@1 / hit@3** — the expected file's rank among documents, where a
  document's score is its best-scoring chunk.
- **MRR** — mean reciprocal rank of the expected document.
- **Chunk keyword hit@3** — at least one of the top three chunks contains one of
  the case's keywords.

### Results

```
Questions evaluated : 24
Document hit@1      : 22/24 (91.7%)
Document hit@3      : 24/24 (100.0%)
MRR (documents)     : 0.958
Chunk keyword hit@3 : 24/24 (100.0%)
```

The two non-first ranks:

| Question | Expected | Rank | Why |
| --- | --- | --- | --- |
| "Why does my fridge use so much electricity?" | `energy.md` | 2 | The refrigeration passage in `energy.md` is short and shares most of its vocabulary with the appliance passages; a transport chunk mentioning "electric" edged ahead on the chunk score. Still in the top three, so the answer is unaffected. |
| "Why does food waste in landfill matter?" | `waste.md` | 2 | `food.md` also discusses food waste, and legitimately ranks close. The retrieved chunk from `waste.md` is the methane passage, which is the correct source. |

Both misses are rank 2, not rank 5: the correct document is always retrieved, so
the failure mode is "second source first", not "wrong answer".

### Reproduce

```bash
python scripts/evaluate_retrieval.py            # table + pass/fail
python scripts/evaluate_retrieval.py --verbose  # show retrieved chunks per question
python scripts/evaluate_retrieval.py --json     # machine-readable output
```

The script exits non-zero if hit@1 drops below 0.75 or hit@3 below 0.90, so it
can gate a submission check.

### Development history (why the current design)

The first run of a plain chunk-TF-IDF retriever scored 12/16 on a 16-question
development set, with two systematic errors:

1. "How can I reduce my electricity use at home?" retrieved `water.md` first,
   because the short water document shares generic words ("use", "home",
   "reduce") and the query's real topic word was diluted.
2. "How can I save water in the bathroom?" retrieved `food.md` first, because
   "water" has a low IDF inside the document that is mostly about water.

Removing question-framing words from the index and adding the 0.3 document prior
fixed both (16/16 on the development set). Bigrams were tried and rejected: they
lowered hit@1. The 24-question evaluation set was then written separately, and its
22/24 result is the honest figure — not the tuned 16/16.

## 4. Calculation verification

The calculator is checked by hand as well as by tests:

| Input | Arithmetic | Expected |
| --- | --- | --- |
| 300 kWh | 300 × 0.45 | 135.0 kg CO2e |
| 450 km | 450 × 0.192 | 86.4 kg CO2e |
| 30 kg waste | 30 × 0.58 | 17.4 kg CO2e |
| Total | 135.0 + 86.4 + 17.4 | **238.8 kg CO2e / month** |
| Annual | 238.8 × 12 | 2,865.6 kg CO2e |

Shares: electricity 56.5%, transport 36.2%, waste 7.3% (sum 100%). Largest
category: Electricity — which is what the recommendation generator then targets.

`test_combined_total_is_the_sum_of_categories` asserts exactly these values, so a
change to a factor cannot pass silently.

## 5. End-to-end checks

Performed on the delivered version:

1. **Demo Mode, no key.** `EcoMindAgent` builds with `mode == "demo"`; an analysis
   returns a grounded answer that states it was not model-generated, four
   retrieved sources, four recommendations and a stored report.
2. **API.** `GET /health` → 200 with mode and index stats; `POST /ask` → 200 with
   all documented fields; negative activity → 422; blank question → 422;
   `GET /reports` → the stored report; `GET /reports/<unknown>` → 404.
3. **UI.** Streamlit starts headless and serves the page; the form, metrics,
   answer, sources, workflow trace and history all render from the same agent.
4. **LLM path.** Exercised with a mock transport in `test_llm.py` and with fake
   clients in `test_agent.py` (success, failure, fallback). No live call is made
   by the test suite.

## 6. Limitations and threats to validity

**The retrieval set is small and hand-written.** 24 questions over 5 documents
cannot cover the space of real user phrasing. The 91.7% hit@1 is an indication,
not a benchmark. A single new synonym could move it by four points.

**The tuning constants were chosen on a 16-question set.** The stop-word list and
the 0.3 document weight are documented constants, and the evaluation script can
be re-run after any change, but there is a real risk of mild overfitting to those
phrasings.

**No answer-quality metric.** Retrieval and calculation are measured
objectively; the quality of generated prose is not. Judging it properly needs
either human ratings or an LLM-as-judge with a rubric, and neither was in scope.
The design compensates by making the answer's ingredients visible: sources,
scores, numbers and mode are all on screen.

**Emission factors are illustrative.** Every footprint number is an estimate. A
country-specific factor set would change absolute values by tens of percent,
though not the ranking between categories for typical inputs.

**English only.** The stop-word list, the documents and the topic regexes assume
English. Arabic or mixed-language questions would retrieve poorly.

**No synonym handling.** TF-IDF cannot match "faucet" to "tap". An embedding
retriever would.

**Single user, no authentication.** Reports are stored in one local database with
no ownership. That is appropriate for a coursework demo and would be the first
thing to change for real use.

## 7. What would be measured next

1. **Faithfulness.** For each generated answer, check that every factual claim
   maps to a cited chunk. A small rubric plus 30 samples would already be
   informative.
2. **Answer usefulness.** A 1-5 human rating on specificity and actionability,
   compared between Demo Mode and LLM mode, to show what generation actually adds.
3. **Larger retrieval set.** 100+ questions, including paraphrases and
   out-of-domain questions that should retrieve nothing.
4. **Latency.** Per-stage timings (retrieval, calculation, generation) are already
   in `result.latency_ms` and the trace; a proper benchmark would separate them.
5. **Ablation.** Re-run the evaluation with bigrams, without the document prior,
   and with 60/180/400-word chunks, to report each choice's effect rather than
   asserting it.
