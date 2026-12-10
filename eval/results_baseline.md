# Evaluation - baseline

12 answerable questions, 3 out-of-scope. Top-k = 4, LLM = `openai/gpt-oss-120b`.

| Metric | Value |
| :--- | ---: |
| Retrieval Hit@4 | 100.0% |
| MRR@4 | 1.000 |
| Citation accuracy | 75.0% |
| Expected fact recall | 62.5% |
| Out-of-scope refusal | 100.0% |
| False refusals | 2 |
| Avg latency (ms) | 4475 |
| Median latency (ms) | 2443 |

| ID | Category | Rank | Cited expected | Recall | Refused | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| Q01 | Single-Doc Rule | 1 | yes | 67% | no | 2443 ms |
| Q02 | Single-Doc Rule | 1 | yes | 67% | no | 1115 ms |
| Q03 | Single-Doc Rule | 1 | no | 0% | yes | 1616 ms |
| Q04 | Single-Doc Rule | 1 | yes | 100% | no | 2208 ms |
| Q05 | Single-Doc Rule | 1 | yes | 67% | no | 1813 ms |
| Q06 | Tournament Rules | 1 | yes | 100% | no | 1172 ms |
| Q07 | Tournament Rules | 1 | yes | 50% | no | 1263 ms |
| Q08 | FIFA Regulations | 1 | yes | 100% | no | 3954 ms |
| Q09 | FIFA Regulations | 1 | no | 0% | yes | 8626 ms |
| Q10 | Latest Law Changes | 1 | yes | 100% | no | 1967 ms |
| Q11 | Out-of-Scope Trap | - | - | - | yes | 10605 ms |
| Q12 | Out-of-Scope Trap | - | - | - | yes | 7123 ms |
| Q13 | Out-of-Scope Trap | - | - | - | yes | 6859 ms |
| Q14 | Follow-up | 1 | yes | 0% | no | 7160 ms |
| Q15 | Follow-up | 1 | no | 100% | no | 9205 ms |
