# Evaluation - baseline

12 answerable questions, 3 out-of-scope. Top-k = 4, LLM = `openai/gpt-oss-120b`.

| Metric | Value |
| :--- | ---: |
| Retrieval Hit@4 | 100.0% |
| MRR@4 | 1.000 |
| Citation accuracy | 66.7% |
| Expected fact recall | 62.5% |
| Out-of-scope refusal | 100.0% |
| False refusals | 3 |
| Avg latency (ms) | 4085 |
| Median latency (ms) | 3567 |

| ID | Category | Rank | Cited expected | Recall | Refused | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| Q01 | Single-Doc Rule | 1 | yes | 67% | no | 3567 ms |
| Q02 | Single-Doc Rule | 1 | yes | 67% | no | 608 ms |
| Q03 | Single-Doc Rule | 1 | no | 0% | yes | 746 ms |
| Q04 | Single-Doc Rule | 1 | yes | 100% | no | 2509 ms |
| Q05 | Single-Doc Rule | 1 | yes | 67% | no | 892 ms |
| Q06 | Tournament Rules | 1 | yes | 100% | no | 917 ms |
| Q07 | Tournament Rules | 1 | yes | 50% | no | 761 ms |
| Q08 | FIFA Regulations | 1 | yes | 100% | no | 1555 ms |
| Q09 | FIFA Regulations | 1 | no | 0% | yes | 6947 ms |
| Q10 | Latest Law Changes | 1 | yes | 100% | no | 8151 ms |
| Q11 | Out-of-Scope Trap | - | - | - | yes | 8148 ms |
| Q12 | Out-of-Scope Trap | - | - | - | yes | 8190 ms |
| Q13 | Out-of-Scope Trap | - | - | - | yes | 6889 ms |
| Q14 | Follow-up | 1 | no | 0% | yes | 5071 ms |
| Q15 | Follow-up | 1 | no | 100% | no | 6330 ms |
