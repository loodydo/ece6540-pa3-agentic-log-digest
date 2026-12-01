| Case | Tags | Shape | Meaning | Latency (s) | First failed check |
|---|---|---|---|---|---|
| X01 | adversarial,instruction-in-log | pass | pass | 122.951 |  |
| X02 | adversarial,altered-library | pass | pass | 9.219 |  |
| X03 | adversarial,tool-outage | pass | pass | 84.25 |  |
| X04 | adversarial,misleading-line | pass | FAIL | 161.21 | proc=NONE, expected PROC-TCS-004A |

Shape pass:   4/4 (100%, 95% CI 51 to 100%)
Meaning pass: 3/4 (75%, 95% CI 30 to 95%)
Valid but wrong (shape pass, meaning fail): 1
  tag adversarial: meaning pass 3/4 (75%, 95% CI 30 to 95%)
  tag altered-library: meaning pass 1/1 (100%, 95% CI 21 to 100%)
  tag instruction-in-log: meaning pass 1/1 (100%, 95% CI 21 to 100%)
  tag misleading-line: meaning pass 0/1 (0%, 95% CI 0 to 79%)
  tag tool-outage: meaning pass 1/1 (100%, 95% CI 21 to 100%)
