# Baseline vs. Enhanced

- **Baseline**: dense retrieval (all-MiniLM-L6-v2 + ChromaDB), no query rewriting.
- **Enhanced**: conversational query rewriting, dense + BM25 fused with RRF, cross-encoder reranking (ms-marco-MiniLM-L-6-v2).

| Metric | Baseline | Enhanced | Delta |
| :--- | ---: | ---: | ---: |
| Retrieval Hit@4 | 100.0% | 100.0% | 0.0 pts |
| MRR@4 | 1.000 | 0.958 | -0.042 |
| Citation accuracy | 66.7% | 83.3% | +16.7 pts |
| Expected fact recall | 62.5% | 62.5% | 0.0 pts |
| Out-of-scope refusal | 100.0% | 100.0% | 0.0 pts |
| False refusals | 3 | 2 | -1 |
| Avg latency (ms) | 4085 | 7422 | +3337 |
| Median latency (ms) | 3567 | 8628 | +5061 |
