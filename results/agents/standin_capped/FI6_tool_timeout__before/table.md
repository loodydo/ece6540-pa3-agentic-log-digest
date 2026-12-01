STAND-IN (rule-based, not a model). Agent mode, label standin_capped, fault FI6_tool_timeout (before), windows 60, seeds [1]. Token budget per event: pool 7000, answer reserve 200 per call, procedure reserve 2500 (1800.0 s at 5.0 tokens/s less 2000).

| Seed | Windows | Fallback | Delivered | Delivered but wrong | Recall | Proc. acc. | Events with a forced answer | Generated tokens per event, median / max | Fallback reasons |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 60 | 60 | 0 | 0 | - | - | 0 | 0 / 0 | TOOL_UNAVAILABLE 60 |
| pooled | 60 | 60 | 0 | 0 | - | - | 0 | 0 / 0 | TOOL_UNAVAILABLE 60 |
