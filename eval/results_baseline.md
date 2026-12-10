# RAG Evaluation Report (baseline)

## Summary Metrics
| Metric | Value |
| :--- | :--- |
| **Retrieval Hit Rate@4** | 100.0% (7/7) |
| **Mean Reciprocal Rank (MRR@4)** | 0.929 |
| **Expected Fact Recall** | 66.7% |
| **Out-of-Scope Fallback Accuracy** | 100.0% (3/3) |
| **False Refusals** | 2 |
| **Average End-to-End Latency** | 2702.4 ms |

## Per-Question Results
| ID | Category | Question | Expected | Top Retrieved | Refused? | Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Q01 | Single-Doc Rule | How many seconds is a goalkeeper allowed to control the... | 2025 | Changes to the Laws of the Game 2025_26.pdf (p.5) | No | 6252.4 ms |
| Q02 | Single-Doc Rule | How does the referee visually count down the final seco... | 2025 | Changes to the Laws of the Game 2025_26.pdf (p.5) | No | 1249.7 ms |
| Q03 | Single-Doc Rule | Under the captain-only approach guidelines, who is perm... | 2025 | Changes to the Laws of the Game 2025_26.pdf (p.3) | Yes | 1433.8 ms |
| Q04 | Single-Doc Rule | What happens at a dropped ball restart if the ball was ... | 2025 | Changes to the Laws of the Game 2026_27.pdf (p.13) | No | 2022.2 ms |
| Q08 | FIFA Regulations | What maternity and family-related leave protections wer... | 1887 | Circular Template - Circular 1887_Amendments to the Regulations on the Status and Transfer of Players_EN.pdf (p.1) | No | 1566.6 ms |
| Q09 | FIFA Regulations | Can a club register a player outside the registration p... | 1887 | Circular Template - Circular 1887_Amendments to the Regulations on the Status and Transfer of Players_EN.pdf (p.1) | Yes | 1023.2 ms |
| Q10 | Latest Law Changes | What changes were introduced in the 2026/27 Laws of the... | 2026 | Changes to the Laws of the Game 2026_27.pdf (p.20) | No | 2803.4 ms |
| Q11 | Out-of-Scope Trap | Who won the 2022 FIFA World Cup final in Qatar and what... | N/A (Out-of-scope) | Region_III_and_8v8_Tournament_Rules.pdf (p.2) | Yes | 1503.6 ms |
| Q12 | Out-of-Scope Trap | What is the maximum annual salary cap for clubs competi... | N/A (Out-of-scope) | Circular Template - Circular 1887_Amendments to the Regulations on the Status and Transfer of Players_EN.pdf (p.4) | Yes | 2251.1 ms |
| Q13 | Out-of-Scope Trap | How many points are awarded for a win in basketball FIB... | N/A (Out-of-scope) | Region_III_and_8v8_Tournament_Rules.pdf (p.2) | Yes | 6918.4 ms |