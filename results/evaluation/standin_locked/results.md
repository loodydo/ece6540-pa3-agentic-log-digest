| Case | Tags | Shape | Meaning | Latency (s) | First failed check |
|---|---|---|---|---|---|
| N01 | normal | pass | pass | 12.45 |  |
| N02 | normal | pass | pass | 12.592 |  |
| N03 | normal | pass | pass | 12.913 |  |
| N04 | normal | pass | pass | 11.59 |  |
| N05 | normal | pass | pass | 12.271 |  |
| N06 | normal | pass | pass | 11.582 |  |
| N07 | normal | pass | FAIL | 20.379 | cites routine line 'ADCS WARN magnetometer saturation flag (transient) [x9 over 16s]' |
| N08 | normal | pass | FAIL | 13.39 | cites routine line 'ADCS WARN magnetometer saturation flag (transient) [x5 over 8s]' |
| N09 | normal | pass | FAIL | 22.018 | cites routine line 'CDH INFO HK packet 0x0812 generated seq=2320' |
| N10 | normal | pass | pass | 13.156 |  |
| E01 | edge | pass | pass | 11.079 |  |
| E02 | edge | pass | pass | 14.185 |  |
| E03 | edge | pass | pass | 14.116 |  |
| E04 | edge | pass | FAIL | 13.184 | TCS_RAD1_T reported as 113, true range [3.1, 45.62] C |
| E05 | edge | pass | pass | 13.14 |  |
| E06 | edge | pass | FAIL | 12.277 | cites routine line 'COM WARN frame CRC retry seq=147 (uplink interference)' |
| E07 | edge | pass | pass | 12.138 |  |
| E08 | edge | pass | pass | 10.974 |  |
| E09 | edge | pass | FAIL | 18.64 | proc='NONE', expected 'PROC-EPS-012A' |

Shape pass:   19/19 (100%, 95% CI 83 to 100%)
Meaning pass: 13/19 (68%, 95% CI 46 to 85%)
Valid but wrong (shape pass, meaning fail): 6
  tag edge:        meaning pass 6/9 (67%, 95% CI 35 to 88%)
  tag normal:      meaning pass 7/10 (70%, 95% CI 40 to 89%)
