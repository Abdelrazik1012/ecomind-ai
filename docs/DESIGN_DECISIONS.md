# Design Decisions

Each decision below records what was chosen, what it costs, and what the
alternatives were. The numbers quoted as measurements come from
`docs/EVALUATION.md`.

---

## 1. TF-IDF retrieval instead of embeddings

**Decision.** Represent chunks and questions with scikit-learn's
`TfidfVectorizer` and rank them by cosine similarity.

**Why.**
- It is deterministic. The same question always retrieves the same chunks, which
  is what makes a live demo reproducible and the tests meaningful.
- It needs no model download, no GPU and no API call, so the project runs on a
  clean machine with `pip install -r requirements.txt` and nothing else.
- It is fast: the whole index for 57 chunks fits in milliseconds, so the app can
  rebuild it on every start.
- It is inspectable. A marker can ask "why did this chunk match?" and the answer
  is a set of shared terms with weights, not a 384-dimensional vector.

**What it costs.** TF-IDF has no notion of meaning. "Leaking faucet" and
"dripping tap" share no terms, so a question phrased with a synonym the
documents do not use can miss. It also cannot match a paraphrase that avoids the
domain vocabulary entirely.

**Alternatives considered.**
- *Sentence-transformer embeddings (all-MiniLM, e5).* Better synonym handling,
  but adds ~100 MB of model download, a cold start, and non-deterministic scores
  across library versions. Worth it in production; not worth it for a project
  that must run offline.
- *A vector database (Chroma, FAISS).* Unnecessary at 57 chunks. A NumPy matrix
  multiply is already the whole index.
- *BM25.* A fair competitor and slightly better on long documents, but it is not
  in scikit-learn and would mean hand-writing the scorer. The requirement asks
  for TF-IDF, and the measured results are strong.

**Trade-off accepted:** precision over semantic flexibility. The mitigation is
that every answer shows its sources, so a weak retrieval is visible rather than
hidden.

---

## 2. Section-aware chunking with word overlap

**Decision.** Split each Markdown document at its headings, then cut every
section into windows of 180 words with 40 words of overlap (≈ 25% overlap).

**Why section-aware.** A fixed-size splitter ignores structure and can put the
end of "Air conditioning" and the start of "Water heating" in one chunk, which
produces a passage that answers neither question well. Splitting at headings
means a chunk is usually about one thing, and the heading travels with it as
metadata.

**Why 180 words.** The five documents are 300-1100 words each. At 180 words a
chunk is roughly a third of a section: long enough to contain a complete
argument (cause, mechanism, action) and short enough that four of them fit in a
prompt without crowding out the question. Shorter chunks (60 words) lost the
reasoning that makes an answer useful; longer ones (400 words) made the top
result vague and reduced document hit@1 in informal testing.

**Why 40 words of overlap.** A sentence that straddles a boundary is preserved in
full in at least one of the two neighbouring chunks. 25% is enough to catch a
boundary sentence without duplicating a large fraction of the corpus (which would
let one passage dominate the index).

**Consequence.** 57 chunks from 5 documents. Chunk ids (`file::section::window`)
are stable, so a stored report still points at the exact passage months later.

---

## 3. Unigrams, an extended stop-word list, and a document prior

**Decision.** Index unigrams only; remove a hand-curated list of question-framing
words in addition to the English stop words; rank chunks with
`0.7 × chunk_cosine + 0.3 × document_cosine`.

**The problem this fixes.** Plain chunk TF-IDF produced two systematic errors on
the first evaluation run:

1. *Length bias.* A short document that happens to use generic question words
   ("use", "home", "reduce") scored above the document that was actually about
   the topic.
2. *IDF inversion inside the right document.* The word "water" appears in most
   chunks of `water.md`, so its IDF is low, and a question about water scored
   *lower* against `water.md` than against an unrelated chunk that mentioned
   "water" once.

**The fix.**
- Removing framing words ("use", "home", "reduce", "best", ...) leaves the
  topical nouns carrying the weight.
- The document-level vector gives each file a topic signature, so a chunk from
  the file that is *about* the question gets a small, consistent boost.
- Bigrams were tested and removed: they increased vocabulary size and reduced
  hit@1 from 14/16 to 12/16 on the development set, because a two-word match is
  rarer than a one-word match and the corpus is small.

**Measured effect** (development set of 16 questions): document hit@1 rose from
12/16 to 16/16, and the two systematic errors disappeared. On the independent
24-question evaluation set the result is 22/24 hit@1 and 24/24 hit@3.

**Honest caveat.** The stop-word list and the 0.3 weight were tuned on a small
set. Both are exposed as constants with comments in `rag.py` so the choice is
visible rather than buried, and the evaluation script can be re-run after any
change to the knowledge base.

---

## 4. The LLM never performs arithmetic

**Decision.** All footprint numbers come from `calculator.py`. The prompt hands
the model the computed values and instructs it to use them verbatim.

**Why.** Language models are unreliable at arithmetic and will silently produce a
plausible total that does not match the parts. A sustainability assistant whose
numbers cannot be reproduced is worse than useless: the user cannot check it, and
a marker cannot grade it. Separating "compute" from "explain" also means the
calculation is unit-tested with exact assertions, while the generation is
evaluated separately.

**Consequence.** `POST /ask` returns both the model's prose and the structured
footprint object, and the UI shows the structured numbers in metrics that the
model cannot influence.

---

## 5. Illustrative emission factors, clearly labelled

**Decision.** Use three documented constants: 0.45 kg CO2e/kWh (electricity),
0.192 kg CO2e/km (petrol car), 0.58 kg CO2e/kg (landfilled waste).

**Why these values.** They sit in the middle of published ranges, so an example
report looks realistic without pretending to be authoritative. Each constant has
a comment explaining what it represents and how it would be replaced.

**Why not a real dataset.** Country-specific factors change yearly and are
published in formats that would add a data dependency to a teaching project.
Instead the project is explicit: every answer that contains a number also says
the numbers are estimates, and `docs/EVALUATION.md` lists this as a limitation.

**Validation.** Inputs are bounded (`MAX_*` constants) so a value entered in the
wrong unit (for example Wh instead of kWh) is rejected instead of producing a
report with a footprint a hundred times too large. Negative, non-finite and
non-numeric values raise `ValueError`, and the Pydantic model rejects them at the
API boundary with HTTP 422.

---

## 6. Demo Mode is a first-class mode, not a fallback

**Decision.** With no credentials the system still retrieves, still calculates,
still recommends, still stores reports — and says, in the answer itself, that no
model was used.

**Why.** Two reasons, one practical and one ethical. Practically, a grader may
not have an API key, and a project that only works with one is a project that
cannot be demonstrated. Ethically, presenting template text as model output is a
lie about what the system did; the demo answer is therefore assembled
transparently (excerpts + calculator output + a fixed notice) and labelled.

**Consequence.** Three modes are reported everywhere (`llm`, `demo`, `fallback`),
stored in the database, and shown as a badge in the UI. A failed LLM call does
not throw away the retrieval and calculation work; it degrades to the same
grounded answer with the error reason attached.

---

## 7. SQLite with short-lived connections

**Decision.** One table, one connection per operation, schema created on start.

**Why.** SQLite needs no server, so the project stays a single `pip install`. A
connection per operation avoids the classic `sqlite3.ProgrammingError` when
Streamlit reruns a script on a different thread or FastAPI handles requests
concurrently. Writes are tiny (one row per analysis), so the connection overhead
is irrelevant.

**Why not an ORM.** The schema is fifteen columns and four queries. An ORM would
add a dependency and hide the SQL that a marker may want to read.

---

## 8. FastAPI and Streamlit share one core

**Decision.** Both front ends call `EcoMindAgent.analyze(...)`; neither contains
business logic.

**Why.** Duplicating the workflow would let the API and the UI disagree about
what the system does — the most common way small projects rot. The API exists
because the assignment requires it and because it makes the system scriptable;
the UI exists because a non-programmer must be able to use it. Both are thin.

---

## 9. Recommendations are rules, not generations

**Decision.** `recommendations.py` selects actions from tiered tables using the
calculated footprint and the question's topic.

**Why.** Recommendations must be specific, actionable and budget-conscious. A
rule table guarantees that every action is concrete and cost-labelled, that the
same input gives the same advice, and that advice exists in Demo Mode. The LLM
then *explains* the advice in context instead of inventing it.

**Tiers.** Each category has thresholds (for example electricity at 0, 90 and 220
kg CO2e per month) that unlock deeper actions. A household using 50 kWh is not
told to buy an energy meter; a household using 400 kWh is.

**Budget guard.** Deep tiers contain paid actions, so the generator always
guarantees at least one zero-cost action: if the selected set contains none, a
free action from the largest category is promoted to the top. This was added
after a test showed a high-usage household receiving four paid suggestions.

**Topic routing.** A small regex classifier maps the question to a topic
("water", "food", "waste", "energy", "transport") and puts one relevant tip
first, so a question about composting does not get an answer about light bulbs.
Word boundaries matter: `car` must not match "carbon", and `eat` must not match
"heat".

---

## 10. Configuration as an immutable object

**Decision.** `Settings` is a frozen dataclass built once from the environment by
`Settings.from_env()`; nothing else reads `os.environ`.

**Why.** Tests can construct any configuration (temporary database, no key,
different chunk size) without patching global state, and a typo in a setting
fails at construction with a clear message instead of at the first request. The
`mode` property means "is an LLM available?" has exactly one implementation.

**Secrets.** `.env` is git-ignored, `.env.example` documents every variable, and
no key is ever logged, echoed in an error, or stored in the database.

---

## 11. Errors are typed and translated at the boundary

**Decision.** `llm.py` raises `LLMError` for every failure mode (missing key,
timeout, connection error, HTTP error, malformed payload, empty answer). The
agent converts it into a fallback answer; the API never sees it.

**Why.** Each failure needs a different user-facing action — add a key, retry
later, fix the base URL — so the message has to be specific, but the user should
never get a stack trace. `test_llm.py` covers all six paths with a mock
transport, so none of them depends on a live network.

---

## 12. Testing strategy

**Decision.** 136 tests across seven files, no network, no API key, no shared
state.

- Pure functions (calculator, chunker, recommender) are tested with exact
  assertions, including boundary and invalid inputs.
- Retrieval is tested both structurally (chunks, ids, overlap, ordering) and
  behaviourally (14 questions whose expected document must rank first).
- The agent is tested in Demo Mode, in LLM mode and in the failure path using
  fake clients, so no test needs the internet.
- The API is tested through `TestClient`, including every 422 case.

**Why so many.** The assignment's risk is not "does it run once" but "does it
still behave when the key is missing, the endpoint is down, the input is
negative, or the question is unrelated". Those are exactly the paths a live demo
will hit.
