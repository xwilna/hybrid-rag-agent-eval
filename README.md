# Hybrid RAG + Tool-Calling Agent + Automated Evaluation

[![CI](https://github.com/xwilna/hybrid-rag-agent-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/xwilna/hybrid-rag-agent-eval/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

A compact, production-style **bilingual (English + Persian) RAG service** that runs **fully offline with no paid API key**:

- **Hybrid sparse retrieval** — pure-Python Okapi **BM25** + scikit-learn **TF-IDF** cosine similarity, fused with **Reciprocal Rank Fusion (RRF, k = 60)**.
- **Persian-aware normalization** — Arabic/Persian yeh and kaf unification, ZWNJ/half-space handling, digit normalization, diacritic removal.
- **Bounded tool-calling agent** — deterministic controller calling `search_docs`, `get_doc_by_id`, and `calculate_summary`, with a recorded step trace.
- **Cited extractive answers** — complete sentences quoted from the retrieved document with an inline `[doc_id]` citation.
- **Honest abstention** — an explicit “I do not have enough evidence” response when retrieval confidence is below `0.40`.
- **Automated evaluation** — Recall@3, MRR, Citation Accuracy, Abstention Accuracy / false-answer rate on a bundled bilingual QA set.
- **Optional OpenAI-compatible LLM rewrite** — off by default, requires `OPENAI_API_KEY`, never changes citations, falls back safely.
- **FastAPI service** — `/health`, `/search`, `/ask`, `/eval`, automatic OpenAPI docs at `/docs`.

> **Engineering honesty:** every number in the evaluation table below was produced by running `python -m rag_agent.evaluate` on the code in this repository. No LLM calls are made in the offline path, and no external benchmark claims are made. The evaluation set is small and hand-written — see [Limitations](#limitations--honesty-notes).

---

## Architecture

```mermaid
flowchart LR
    Q["Question (EN / FA)"] --> N["Persian-aware normalization<br/>+ stopword filter + light stemming"]
    N --> BM25["BM25 retriever<br/>(Okapi, k1=1.5, b=0.75)"]
    N --> TFIDF["TF-IDF retriever<br/>(scikit-learn, L2 cosine)"]
    BM25 --> RRF["Reciprocal Rank Fusion<br/>score(d) = Σ 1/(k + rank(d)), k=60"]
    TFIDF --> RRF
    RRF --> CONF{"Confidence >= 0.40?"}
    CONF -- "No" --> ABSTAIN["Abstain<br/>(explicit 'not enough evidence')"]
    CONF -- "Yes" --> AGENT["Bounded tool-calling controller<br/>(max_steps=6, full trace)"]
    AGENT --> T1["search_docs"]
    AGENT --> T2["get_doc_by_id"]
    AGENT --> T3["calculate_summary"]
    T3 --> ANS["Extractive answer<br/>+ inline [doc_id] citation"]
    ANS -. "optional: OPENAI_API_KEY + opt-in" .-> LLM["OpenAI-compatible rewrite<br/>citation-preserving; fallback on any problem"]
    T2 --> CP["Corpus: data/docs.jsonl<br/>18 bilingual documents"]
    T1 --> CP
    T3 --> CP
```

**Confidence** for the top document is deterministic and interpretable:

```text
confidence = 0.65 × (IDF-weighted share of query terms present in the top document)
           + 0.35 × (TF-IDF cosine similarity of the query and the top document)
```

Unseen query terms receive a high IDF weight, so out-of-scope questions score near zero. The threshold is `0.40` and was calibrated on the bundled evaluation set.

---

## Quickstart (offline, no API key)

Requires **Python 3.11+**.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 1) Run the test suite
pytest -q                            # 97 passed locally on Python 3.12.16

# 2) Run the automated evaluation (writes eval_report.json)
python -m rag_agent.evaluate --output eval_report.json
```

Start the API:

```bash
uvicorn rag_agent.api:app --reload --port 8000
# Swagger UI: http://127.0.0.1:8000/docs
```

### Docker

```bash
docker build -t hybrid-rag-agent-eval .
docker run --rm -p 8000:8000 hybrid-rag-agent-eval
# GET http://127.0.0.1:8000/health
```

The image copies `data/` and sets `RAG_AGENT_DATA_DIR=/app/data`; the service is offline-capable with no build-time or run-time API key.

---

## API examples

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service status, corpus size, retrieval mode |
| `POST` | `/search` | Hybrid/BM25/TF-IDF ranked chunks with component scores |
| `POST` | `/ask` | Bounded agent answer, citations, confidence, full trace |
| `GET` | `/eval` | Run and return the evaluation report (`?include_details=false` for metrics only) |

### `GET /health`

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "service": "hybrid-rag-agent-eval",
  "version": "1.0.0",
  "documents": 18,
  "retrieval_mode": "hybrid: BM25 + TF-IDF + RRF",
  "confidence_threshold": 0.4,
  "llm_rewrite_enabled": false,
  "llm_api_key_present": false,
  "offline_capable": true
}
```

### `POST /search`

```bash
curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "ادغام رتبه معکوس RRF", "top_k": 2, "mode": "hybrid"}'
```

Actual response (trimmed to ranking fields for readability; hits also include `title`, `text`, `tags`, and `source`):

```json
{
  "query": "ادغام رتبه معکوس RRF",
  "mode": "hybrid",
  "confidence": 0.771245,
  "abstain_recommended": false,
  "hits": [
    {"rank": 1, "doc_id": "rrf", "score": 0.032787,
     "scores": {"bm25": 11.432648, "tfidf": 0.346413, "rrf": 0.032787}},
    {"rank": 2, "doc_id": "hybrid-retrieval", "score": 0.032258,
     "scores": {"bm25": 7.445601, "tfidf": 0.175539, "rrf": 0.032258}}
  ]
}
```

### `POST /ask`

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What do k1 and b control in Okapi BM25?", "use_llm": false}'
```

Actual response (trace abbreviated here; the endpoint returns the complete trace):

```json
{
  "question": "What do k1 and b control in Okapi BM25?",
  "language": "en",
  "answer": "Okapi BM25 is a bag-of-words ranking function that scores a document for a query by summing an inverse document frequency weight for each query term. Term frequency is saturated with the parameter k1: increasing k1 lets repeated terms matter more, and typical values lie between 1.2 and 2.0. The parameter b controls length normalization from 0 (no normalization) to 1 (full normalization); a common default is b = 0.75. [bm25]",
  "answered": true,
  "abstained": false,
  "citations": ["bm25"],
  "confidence": 0.797592,
  "mode": "extractive",
  "notes": []
}
```

Tool trace for that request:

```text
step 1  tool_call  search_docs        -> top_doc_ids: ["bm25", ...], confidence: 0.797592
step 2  tool_call  get_doc_by_id      -> doc_id: "bm25", found: true
step 3  tool_call  calculate_summary  -> language: "en", selected_count: 3
step 4  final      answer             -> citations: ["bm25"], mode: "extractive"
```

Out-of-scope question (English or Persian) returns an honest abstention:

```json
{
  "question": "Who won the 2022 FIFA World Cup?",
  "language": "en",
  "answer": "I do not have enough evidence in the knowledge base to answer this question confidently.",
  "answered": false,
  "abstained": true,
  "citations": [],
  "confidence": 0.0,
  "mode": "abstain"
}
```

### `GET /eval`

```bash
curl -s "http://127.0.0.1:8000/eval?include_details=false"
```

Returns the same metrics and dataset metadata written to `eval_report.json`.

---

## Evaluation

Run:

```bash
python -m rag_agent.evaluate --output eval_report.json
```

**Dataset (bundled, hand-written):** 18 bilingual documents; 16 questions = 12 answerable (6 English + 6 Persian) + 4 unanswerable (2 English + 2 Persian). Every answerable question has an expected source document ID; unanswerable questions are out of the corpus scope.

### Actual measured results

The output below is from the real run in this repository (`eval_report.json`):

| Metric | Value | Definition |
|---|---:|---|
| **Recall@3** | **1.0000** | Share of answerable questions whose expected document appears in the top 3 hybrid results |
| **MRR** | **1.0000** | Mean of `1 / rank` of the first expected document across answerable questions |
| **Citation Accuracy** | **1.0000** | Share of answerable questions with an answer citing ≥1 existing, expected document, no unknown/non-expected IDs, and a matching inline `[doc_id]` marker |
| **Answer Coverage** | **1.0000** | Share of answerable questions answered rather than abstained |
| **Abstention Accuracy** | **1.0000** | Share of unanswerable questions correctly abstained |
| **False-Answer Rate** | **0.0000** | Share of unanswerable questions answered instead of abstained (lower is better) |
| **Overall Decision Accuracy** | **1.0000** | Correct outcomes over all 16 questions |

Per-language breakdown (both halves are balanced: 6 answerable + 2 unanswerable each):

| Language | Questions | Recall@3 | MRR | Citation Accuracy | Abstention Accuracy | False-Answer Rate |
|---|---:|---:|---:|---:|---:|---:|
| English (`en`) | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| Persian (`fa`) | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

`eval_report.json` also contains per-question details (retrieved top 3 with scores, expected IDs, confidence, citations, answer, trace length) and metric definitions.

---

## Optional OpenAI-compatible LLM rewrite

The service is **offline by default**. An optional adapter in `src/rag_agent/llm.py` can rewrite an extractive answer through any OpenAI-compatible `/chat/completions` endpoint, but only when explicitly enabled and an API key is present:

```bash
export OPENAI_API_KEY="..."                 # required for any live LLM call
export RAG_AGENT_USE_LLM=1                  # opt in globally (default: off)
# Optional provider settings:
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"
export OPENAI_TIMEOUT_SECONDS="20"
```

Alternatively, pass `"use_llm": true` to `/ask` while `OPENAI_API_KEY` is set.

Safety properties of the optional path:

- The API key is read from the environment and is never written to source code, responses, traces, or logs.
- The rewrite prompt may only reword the extractive draft; it must not add facts or change citations.
- The rewritten answer is accepted **only if** its bracketed citation markers are exactly `[doc_id]` once. Missing, duplicate, extra, or unknown citations cause a fallback to the deterministic extractive answer with a note such as `llm_rewrite_rejected_citations`.
- Transport errors, malformed responses, and HTTP failures all fall back to the extractive answer (`llm_rewrite_failed`).
- If `use_llm` is requested without a key, the answer stays extractive and records `llm_skipped_no_api_key`.

**Verification status:** the live provider path is **unverified** in this repository because no API key was used during development. Unit tests exercise the adapter entirely offline with an injected fake transport (request shape, response parsing, citation validation, and all fallback paths). No fake LLM call is presented as live.

---

## Project layout

```text
hybrid-rag-agent-eval/
├── src/rag_agent/
│   ├── corpus.py         # bilingual JSONL loader + validation
│   ├── normalization.py  # Persian/English normalization, tokenizer, stopwords
│   ├── retrieval.py      # BM25, TF-IDF, RRF, HybridRetriever, confidence
│   ├── agent.py          # bounded tool-calling controller, citations, abstention
│   ├── llm.py            # optional OpenAI-compatible HTTP adapter
│   ├── evaluate.py       # evaluation runner + CLI + eval_report.json writer
│   └── api.py            # FastAPI app: /health, /search, /ask, /eval
├── data/
│   ├── docs.jsonl        # 18 bilingual technical/FAQ entries with sources
│   └── eval_qa.jsonl     # 16 labelled bilingual evaluation questions
├── tests/                # 97 pytest tests (retrieval, RRF, Persian, agent, LLM fallback, API)
├── eval_report.json      # generated by the actual evaluation run
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
└── pyproject.toml
```

---

## Configuration

| Environment variable | Default | Meaning |
|---|---|---|
| `RAG_AGENT_DATA_DIR` | repo `data/` or `./data` | Directory containing `docs.jsonl` and `eval_qa.jsonl` |
| `RAG_AGENT_USE_LLM` | unset (off) | Set to `1`/`true` to opt in to LLM rewrite when a key exists |
| `OPENAI_API_KEY` | unset | Optional key for the OpenAI-compatible adapter |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Compatible provider base URL |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name sent to the provider |
| `OPENAI_TIMEOUT_SECONDS` | `20` | HTTP timeout for the optional adapter |

---

## Limitations & honesty notes

- **Small, curated knowledge base:** 18 bilingual entries written for this demo. Questions outside the corpus intentionally trigger abstention instead of an answer.
- **“Hybrid” here means BM25 + TF-IDF fused by RRF** — two sparse lexical retrievers with different weighting and length normalization. No dense neural embedding model is bundled, which keeps the project fully offline and dependency-light. The `hybrid-retrieval` document explains dense retrieval conceptually, but it is not part of the implemented retriever.
- **Small hand-written evaluation set:** 16 questions give useful regression signals but wide uncertainty. The perfect scores above should not be compared with results on large public benchmarks, and the `0.40` threshold was calibrated on this same small set.
- **Extractive answers** quote source sentences verbatim; they are faithful and easy to verify, but can be longer or less conversational than a generated paraphrase. Multi-part questions may include the topic-definition sentence plus the specific answer sentence(s).
- **Abstention is threshold-based:** strong lexical overlap on an out-of-scope query could still pass the confidence gate; the confidence gate is not a semantic fact-checker.
- **Optional LLM path is not live-tested** without a key (see above).
- **API security:** `/ask`, `/search`, and `/eval` are unauthenticated and have no rate limiting; add authentication and limits before exposing the service publicly.
- **Dockerfile** was authored for `python:3.11-slim` with a health check; build/run requires a Docker daemon, which was not available in the authoring environment, so the image build itself was not executed there. CI runs the same tests and evaluation on Python 3.11 and 3.12.

---

## License

MIT
