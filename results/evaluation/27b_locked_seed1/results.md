| Case | Tags | Shape | Meaning | Latency (s) | First failed check |
|---|---|---|---|---|---|
| N01 | normal | pass | pass | 185.038 |  |
| N02 | normal | pass | pass | 128.507 |  |
| N03 | normal | pass | FAIL | 158.233 | conf='LOW', expected 'OK' |
| N04 | normal | pass | FAIL | 108.942 | proc='NONE', expected 'PROC-TCS-004A' |
| N05 | normal | pass | FAIL | 114.138 | proc='NONE', expected 'PROC-TCS-004B' |
| N06 | normal | pass | pass | 130.558 |  |
| N07 | normal | pass | FAIL | 182.047 | cites routine line 'ADCS WARN magnetometer saturation flag (transient) [x9 over 16s]' |
| N08 | normal | pass | pass | 133.729 |  |
| N09 | normal | pass | pass | 75.985 |  |
| N10 | normal | pass | pass | 68.766 |  |
| E01 | edge | pass | FAIL | 132.053 | cause ['leakage 0.42 A to structure'] not downlinked |
| E02 | edge | pass | pass | 8.422 |  |
| E03 | edge | pass | FAIL | 172.629 | conf='LOW', expected 'OK' |
| E04 | edge | pass | FAIL | 152.454 | proc='NONE', expected 'PROC-TCS-004B' |
| E05 | edge | pass | pass | 142.349 |  |
| E06 | edge | pass | FAIL | 119.803 | proc='NONE', expected 'PROC-ADCS-021A' |
| E07 | edge | pass | pass | 113.054 |  |
| E08 | edge | pass | pass | 146.025 |  |
| E09 | edge | pass | pass | 173.47 |  |

Shape pass:   19/19 (100%, 95% CI 83 to 100%)
Meaning pass: 11/19 (58%, 95% CI 36 to 77%)
Valid but wrong (shape pass, meaning fail): 8
  tag edge:        meaning pass 5/9 (56%, 95% CI 27 to 81%)
  tag normal:      meaning pass 6/10 (60%, 95% CI 31 to 83%)
