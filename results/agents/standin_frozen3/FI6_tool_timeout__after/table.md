STAND-IN (rule-based, not a model). Agent mode, label standin_frozen3, fault FI6_tool_timeout (after), windows 60, seeds [1]. Design design-frozen-3 (commit fc2a70b, pipeline code equal to the tag). Token budget per event: pool 7000, answer reserve 200 per call, procedure reserve 2500 (1800.0 s at 5.0 tokens/s less 2000).

| Seed | Windows | Fallback | Delivered | Delivered but wrong | Recall | Proc. acc. | Events with a forced answer | Generated tokens per event, median / max | Fallback reasons |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 60 | 5 | 55 | 0 | 0.982 | 1 | 0 | 0 / 0 | RETRIEVAL 5 |
| pooled | 60 | 5 | 55 | 0 | 0.982 | 1 | 0 | 0 / 0 | RETRIEVAL 5 |
