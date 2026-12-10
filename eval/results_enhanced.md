# Evaluation - enhanced

12 answerable questions, 3 out-of-scope. Top-k = 4, LLM = `openai/gpt-oss-120b`.

| Metric | Value |
| :--- | ---: |
| Retrieval Hit@4 | 100.0% |
| MRR@4 | 0.958 |
| Citation accuracy | 83.3% |
| Expected fact recall | 62.5% |
| Out-of-scope refusal | 100.0% |
| False refusals | 2 |
| Avg latency (ms) | 7422 |
| Median latency (ms) | 8628 |

| ID | Category | Rank | Cited expected | Recall | Refused | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| Q01 | Single-Doc Rule | 1 | yes | 67% | no | 6654 ms |
| Q02 | Single-Doc Rule | 1 | yes | 67% | no | 10964 ms |
| Q03 | Single-Doc Rule | 1 | no | 0% | yes | 8708 ms |
| Q04 | Single-Doc Rule | 2 | yes | 100% | no | 7224 ms |
| Q05 | Single-Doc Rule | 1 | yes | 67% | no | 9604 ms |
| Q06 | Tournament Rules | 1 | yes | 100% | no | 8473 ms |
| Q07 | Tournament Rules | 1 | yes | 50% | no | 8628 ms |
| Q08 | FIFA Regulations | 1 | yes | 100% | no | 8865 ms |
| Q09 | FIFA Regulations | 1 | no | 0% | yes | 6872 ms |
| Q10 | Latest Law Changes | 1 | yes | 100% | no | 9663 ms |
| Q11 | Out-of-Scope Trap | - | - | - | yes | 452 ms |
| Q12 | Out-of-Scope Trap | - | - | - | yes | 417 ms |
| Q13 | Out-of-Scope Trap | - | - | - | yes | 5481 ms |
| Q14 | Follow-up | 1 | yes | 0% | no | 8651 ms |
| Q15 | Follow-up | 1 | yes | 100% | no | 10673 ms |
