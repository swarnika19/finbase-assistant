# FinBase Customer Support Assistant (RAG)

## Problem
Customers need accurate answers about FinBase products. A general chatbot can invent rates or charges, so this assistant answers only from six FinBase policy documents and shows its sources.

## Features
- Answers with document, section and page citations
- Follow-up questions
- Refuses questions the documents do not cover
- Evaluation script and automated tests

## Tech stack
Python, FastAPI, PyMuPDF, ChromaDB, BM25, Gemini (or Groq), React (from a CDN, no Node.js build).

## Dataset
| File | Subject |
|---|---|
| sample_1.pdf | Fixed Deposits and Wealth |
| sample_2.pdf | Payments, UPI and Refunds |
| sample_3.pdf | Credit Cards |
| sample_4.pdf | Savings and Banking |
| sample_5.pdf | Personal Loans |
| sample_6.pdf | KYC and Security |

## Architecture
```mermaid
flowchart LR
  A[6 PDFs] --> B[PyMuPDF + tables] --> C[Clean, chunk, de-duplicate] --> D[(ChromaDB)]
  C --> E[BM25]
  Q[Question] --> R[Follow-up rewrite] --> F[Rank fusion]
  D --> F
  E --> F --> G[Relevance gate] --> L[Gemini / Groq] --> N[Number check] --> UI[Answer + citations]
```

## RAG pipeline
- **Preprocessing:** tables become `Header: value` rows, the rupee symbol is repaired, and boilerplate FAQ lines are removed.
- **Chunking:** by section, about 900 characters with one line of overlap. Each FAQ is one chunk. Repeated content is indexed once.
- **Embeddings:** all-MiniLM-L6-v2 (ONNX version built into ChromaDB).
- **Vector database:** ChromaDB, stored locally and rebuilt only when the chunks change.
- **Retrieval:** vector search and BM25 combined by reciprocal rank fusion, top 4.
- **LLM:** Gemini at temperature 0, told to use only the retrieved text and to cite it.
- **Safeguards:** relevance gate, grounded prompt, citations built from stored metadata, and rejection of answers containing numbers not found in the context or question.
- **Fallback:** if the LLM is unavailable, the app quotes the policy text.

## API
- `POST /api/chat` with `{"question": "...", "conversation_id": "optional"}` returns `answer`, `sources`, `grounded`, `mode`, `conversation_id`
- `GET /api/health`
- Interactive documentation at `/docs`

## Setup
Needs Python 3.11 or 3.12 and internet.
- Windows: `.\run.bat`
- Mac/Linux: `bash run.sh`

Then open http://127.0.0.1:8000

## Environment variables
Copy `.env.example` to `.env`. Never commit `.env`.
| Name | Purpose |
|---|---|
| GEMINI_API_KEY | Free key from Google AI Studio |
| GROQ_API_KEY | Alternative, used if there is no Gemini key |
| GEMINI_MODEL, GROQ_MODEL | Model names |

## Evaluation
22 questions: 19 answerable and 3 unsupported. Run `python -m evaluation.evaluate` inside the virtual environment.

| Metric | Result |
|---|---|
| Hit@4 (correct document) | 100% |
| MRR (correct document) | 1.00 |
| Source precision@4 | 95% |
| Answers containing expected facts | 19/19 |
| Correct document cited | 19/19 |
| Unsupported questions refused | 3/3 |

Measured with vector search on and Gemini as the LLM. Full table in `evaluation/RESULTS.md`.

**How to read this:** the set is small and was used while adjusting the system. Answers are checked for expected values, not reviewed in full. Retrieval metrics are at document level, not section level. Recall@K and groundedness were not measured, and different chunk sizes or Top-K values were not compared.

## Source document issues found
- The payment reversal matrix gives a standard SLA of T+2, but compensation for some transaction types starts after T+5.
- Non-partner ATM allowance is 3 in metros and 5 elsewhere, but the FAQ mentions only the metro figure.
- The contactless limit is printed as "5,00,0", which looks like a typo.

## Deployment
URL: to be added

## Limitations
Conversation memory is lost on restart. There is no login or rate limiting. Free API limits can cause the quoted-text fallback. The number check cannot detect a correct number applied to the wrong product.

## Future improvements
A larger evaluation set, section-level metrics, a reranker and persistent chat history.