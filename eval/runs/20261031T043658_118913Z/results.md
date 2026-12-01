| Case | Tags | Shape | Meaning | Latency (s) | First failed check |
|---|---|---|---|---|---|
| N01 | normal | pass | pass | 4.529 |  |
| N02 | normal | pass | pass | 4.768 |  |
| N03 | normal | pass | pass | 4.577 |  |
| N04 | normal | pass | pass | 4.733 |  |
| N05 | normal | pass | pass | 4.52 |  |
| N06 | normal | pass | pass | 4.49 |  |
| N07 | normal | pass | FAIL | 4.496 | conf='LOW', expected 'OK' |
| N08 | normal | pass | FAIL | 4.565 | cites routine line 'CDH INFO HK packet 0x0812 generated seq=2693' |
| N09 | normal | pass | FAIL | 4.357 | cites routine line 'CDH INFO HK packet 0x0812 generated seq=2321' |
| N10 | normal | pass | FAIL | 4.37 | cites routine line 'COM INFO downlink queue depth 4' |
| E01 | edge | pass | pass | 4.533 |  |
| E02 | edge | pass | pass | 2.45 |  |
| E03 | edge | pass | pass | 4.022 |  |
| E04 | edge | pass | FAIL | 4.443 | TCS_RAD1_T reported as 113, true range [3.1, 45.62] C |
| E05 | edge | pass | pass | 4.763 |  |
| E06 | edge | pass | FAIL | 4.533 | conf='LOW', expected 'OK' |
| E07 | edge | pass | pass | 4.739 |  |
| E08 | edge | pass | FAIL | 4.632 | cites routine line 'CDH INFO HK packet 0x0812 generated seq=7091' |
| E09 | edge | pass | pass | 4.646 |  |

Shape pass:   19/19 (100%, 95% CI 83 to 100%)
Meaning pass: 12/19 (63%, 95% CI 41 to 81%)
Valid but wrong (shape pass, meaning fail): 7
  tag edge:        meaning pass 6/9 (67%, 95% CI 35 to 88%)
  tag normal:      meaning pass 6/10 (60%, 95% CI 31 to 83%)
