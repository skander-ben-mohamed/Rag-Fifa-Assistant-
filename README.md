# FIFA & IFAB Rules Assistant

**Live demo:** https://fifa-rules-rag.streamlit.app

A Retrieval-Augmented Generation (RAG) assistant that answers questions about recent football rule changes and regulations. Every answer is grounded in a small corpus of official documents and cites the document and page it comes from. When the corpus does not cover a question, the assistant says so instead of guessing.

Mini-project for the *Prompt Engineering & Agentic AI* module (5th year, Data Science engineering, 2026/27).

## Corpus

Four public PDFs, 40 pages in total, all with extractable text (no OCR needed).

| File in `data/` | Content | Pages | Source |
| :--- | :--- | ---: | :--- |
| `Changes to the Laws of the Game 2025_26.pdf` | IFAB law changes 2025/26 (8-second goalkeeper rule, captain-only approach, dropped ball) | 6 | [theifab.com](https://downloads.theifab.com/downloads/changes-to-the-laws-of-the-game-2025-26?l=en) |
| `Changes to the Laws of the Game 2026_27.pdf` | IFAB law changes 2026/27 (restart countdowns, VAR protocol, substitutions); **excerpt** | 25 | [theifab.com](https://downloads.theifab.com/downloads/changes-to-the-laws-of-the-game-202627?l=en) |
| `Circular Template - Circular 1887_...EN.pdf` | FIFA Circular no. 1887 (31 May 2024): RSTP amendments on female players and coaches, Annexe 7, transfer process | 4 | FIFA circulars archive ([context](https://inside.fifa.com/legal/football-regulatory/news/overview-of-fifas-regulatory-framework-for-the-protection-of-female-players-and-coaches)) |
| `Region_III_and_8v8_Tournament_Rules.pdf` | USASA Region III 8v8 tournament rules | 5 | [usadultsoccer.com](https://usadultsoccer.com/wp-content/uploads/2024/04/Region_III_and_8v8_Tournament_Rules.pdf) |

The original IFAB 2026/27 document has 31 pages, which would put the corpus above the 40-page limit of the brief. The repository ships a 25-page subset without the cover, two blank pages, the editorial-changes list, the signal illustrations and the glossary. `scripts/trim_corpus.py` rebuilds it from the original download. Page numbers cited for this file refer to the excerpt.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing ["build_index.py (offline)"]
        A[1 Load PDFs] --> B[2 Parse and clean] --> C[3 Chunk + metadata] --> D[4 Embed] --> E[(5 ChromaDB)]
    end
    subgraph Query ["app.py / evaluate.py"]
        Q[Question + history] --> R[Query rewriting]
        R --> S1[Dense search]
        R --> S2[BM25]
        S1 --> F[RRF fusion] 
        S2 --> F
        F --> X[Cross-encoder rerank] --> P[7 Prompt with numbered excerpts] --> G[8 LLM answer + citations]
    end
    E --> S1
    E --> S2
```

Each mandatory step lives in its own module:

| Step | Module | What it does |
| :--- | :--- | :--- |
| 1 Loading | `src/step1_loader.py` | Lists the PDFs in `data/` |
| 2 Parsing & preprocessing | `src/step2_parser.py` | PyMuPDF text extraction per page; repairs a broken font mapping in the IFAB PDFs, strips running headers and page numbers, re-joins hyphenated words |
| 3 Chunking & metadata | `src/step3_chunker.py` | `RecursiveCharacterTextSplitter`, 800 characters with 150 overlap; each chunk keeps `source`, `page`, `chunk_index` |
| 4 Embeddings | `src/step4_embeddings.py` | `all-MiniLM-L6-v2`, normalised 384-d vectors |
| 5 Indexing & storage | `src/step5_vector_store.py` | Persistent ChromaDB collection (cosine), plus a corpus manifest for the UI |
| 6 Retrieval | `src/step6_retriever.py` | Baseline: dense Top-k. Enhanced: dense + BM25, Reciprocal Rank Fusion, cross-encoder reranking |
| 7 Context augmentation | `src/step7_prompt_builder.py` | System rules, recent history and numbered excerpts; also the query-rewriting prompt |
| 8 Answer generation | `src/step8_generator.py` | Groq chat completion, refusal guardrail, maps `[n]` citations back to file and page |

`src/pipeline.py` chains steps 6 to 8 into a single `ask()` function used by both the app and the evaluation, and `src/cache.py` holds the response cache.

### Beyond the mandatory pipeline

- **Hybrid search.** Dense embeddings miss exact terms such as "8v8", "Annexe 7" or "five-second". BM25 catches them. The two ranked lists (20 candidates each) are merged with Reciprocal Rank Fusion (k = 60), which needs no score calibration between the retrievers.
- **Reranking.** `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores the fused candidates against the question and keeps the Top-k. Its score also drives the refusal guardrail: if no candidate is plausibly relevant, the app answers "insufficient information" without calling the LLM.
- **Conversational query rewriting.** A follow-up like "and for goal kicks?" is rewritten into a standalone question before retrieval. The LLM still answers the user's original wording, with the conversation as context.
- **Query cache.** Responses are stored in `.cache/query_cache.json`, keyed on the rewritten question and every setting that affects the answer. Rebuilding the index invalidates all entries.
- **Source filter.** The sidebar can restrict retrieval to selected documents. The filter is applied inside both ChromaDB and BM25.
- **Grounded citations.** Excerpts are numbered in the prompt, and only the ones the model actually cites appear as source tabs under the answer.

### Technology choices

| Concern | Choice | Why |
| :--- | :--- | :--- |
| Parsing | PyMuPDF | Fast, reliable page-level text with page numbers |
| Chunking | LangChain text splitters | Recursive splitting on paragraph, line and sentence boundaries |
| Embeddings / reranker | Sentence Transformers | Small models that run locally on CPU; no data leaves the machine before generation |
| Vector store | ChromaDB | Persistent, metadata filtering built in, no server to run |
| Lexical search | rank-bm25 | Pure Python; the corpus (~100 chunks) fits easily in memory |
| LLM | Groq (`openai/gpt-oss-120b`) | Free tier, low latency, good instruction following at temperature 0.1 |
| Interface | Streamlit | Chat UI, session history and sidebar controls in a single file |

## Setup

Requires Python 3.10+.

```bash
git clone <your-repo-url> fifa-rag-assistant
cd fifa-rag-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then set GROQ_API_KEY in .env
```

A free key is available at [console.groq.com](https://console.groq.com/keys). The key is read from `.env`, which is git-ignored.

## Running

```bash
python build_index.py      # steps 1-5, about 30 s on CPU the first time (model download)
streamlit run app.py       # chat interface on http://localhost:8501
```

Each step can also be run on its own for inspection, e.g. `python -m src.step3_chunker` or `python -m src.step6_retriever`.

In the app:

- **Sidebar:** corpus statistics, pipeline choice (hybrid + rerank or the dense baseline), Top-k, document filter, cache and diagnostic toggles.
- **Answers:** each answer ends with source tabs showing the excerpt numbers, the document and the page. Questions the corpus cannot answer get a clearly marked refusal.
- **Diagnostic mode:** for every answer it shows the rewritten query, latency per stage (rewrite, dense, BM25, fusion, rerank, LLM) and each retrieved excerpt with its dense, BM25, RRF and cross-encoder scores.
- **History:** the conversation is kept for the whole session.

## Evaluation

`eval/test_questions.json` holds 15 questions:

| Type | Count |
| :--- | ---: |
| Single-document rules | 10 |
| Out-of-scope traps (should be refused) | 3 |
| Conversational follow-ups that only make sense with the previous turn | 2 |

```bash
python evaluate.py --mode both     # baseline then enhanced, writes eval/comparison.md
python evaluate.py --mode enhanced # a single mode
python evaluate.py --compare       # rebuild the comparison table from saved results
```

Metrics:

- **Hit@k and MRR@k** check whether a chunk of the expected document is retrieved, and how high it ranks.
- **Citation accuracy** checks whether the answer cites the expected document.
- **Fact recall** is the share of expected keywords that appear in the answer.
- **Out-of-scope refusal** and **false refusals** measure the guardrail.
- **Latency** is reported as mean and median.

Per-question details go to `eval/results_<mode>.json`. A Markdown summary goes to `eval/results_<mode>.md`.

## Configuration

All tunables are in `src/config.py`:

| Setting | Controls |
| :--- | :--- |
| Chunk size, overlap | How documents are split |
| Model names | Embedding model, reranker and LLM |
| Top-k, candidate pool, RRF constant | How many excerpts are retrieved and fused |
| `MIN_DENSE_SIMILARITY`, `MIN_RERANK_SCORE` | Refusal thresholds |

The rerank threshold is a raw ms-marco logit. Check the `top_scores` field in the evaluation JSON before tightening it.

## Project structure

```
├── app.py                  Streamlit interface
├── build_index.py          runs steps 1-5
├── evaluate.py             baseline vs. enhanced benchmark
├── src/
│   ├── config.py
│   ├── step1_loader.py ... step8_generator.py
│   ├── pipeline.py         steps 6-8 behind one ask() call
│   └── cache.py            persistent response cache
├── data/                   the four corpus PDFs
├── eval/                   test questions and results
├── scripts/trim_corpus.py  rebuilds the 2026/27 excerpt
└── .streamlit/config.toml  light and dark theme colours
```

## Limitations

- **The corpus covers law *changes*, not the full Laws of the Game.** A question about an unchanged law is correctly refused.
- **Two editions of the Laws coexist.** When the 2025/26 and 2026/27 texts both touch a rule, the prompt asks the model to name the edition, but it can still blend them.
- **Keyword-based fact recall is a coarse proxy.** It rewards wording, not correctness, so read the answers in `results_*.json` alongside the scores.
