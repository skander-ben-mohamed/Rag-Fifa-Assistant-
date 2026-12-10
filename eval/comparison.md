# Baseline vs. Enhanced

- **Baseline**: dense retrieval (all-MiniLM-L6-v2 + ChromaDB), no query rewriting.
- **Enhanced**: conversational query rewriting, dense + BM25 fused with RRF, cross-encoder reranking (ms-marco-MiniLM-L-6-v2).

| Metric | Baseline | Enhanced | Delta |
| :--- | ---: | ---: | ---: |
| Retrieval Hit@4 | 100.0% | 100.0% | 0.0 pts |
| MRR@4 | 1.000 | 0.958 | -0.042 |
| Citation accuracy | 75.0% | 83.3% | +8.3 pts |
| Expected fact recall | 62.5% | 62.5% | 0.0 pts |
| Out-of-scope refusal | 100.0% | 100.0% | 0.0 pts |
| False refusals | 2 | 2 | 0 |
| Avg latency (ms) | 4475 | 36215 | +31740 |
| Median latency (ms) | 2443 | 2075 | -368 |
