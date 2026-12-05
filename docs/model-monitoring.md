# Monitoring, retraining and promotion

## Three different questions

| Question | Needs labels | Method |
|---|---|---|
| Did the inputs change? (data drift) | No | PSI **and** KS test per feature, change in missing rate, same test on scores |
| Did performance get worse? | Yes | F1 on newly labeled rows vs the champion's validation F1, with a bootstrap interval |
| Did the relationship change? (concept drift) | Yes | Not directly observable. Flagged as *suspected* when performance drops without feature drift. Concept change that coincides with feature drift is not flagged. |

Without labels no F1 is computed. Samples below `min_samples` are reported as
insufficient. Thresholds in `configs/` are illustrative; tune them to your data.
PSI above 0.2 is a common rule of thumb, not a law.

## When retraining happens

Only with new or changed data, and only for a reason: no production model, data
drift, performance deterioration, or modified or removed source files. Drift seen
only in unlabeled data waits for labels.

## Promotion gates

A candidate and the champion are scored on the same validation rows. All must pass:

1. Minimum validation rows, and rows per class
2. Minimum recall
3. Maximum Brier score
4. Maximum single-row p95 latency (machine dependent)
5. Primary metric improves by at least `min_improvement`
6. Precision does not fall more than `max_precision_drop`

The first model has no champion and must still pass gates 1 to 4. Every decision
and check is stored with the version. Rejected versions are kept.

## Rollback

```bash
risk-platform rollback --reason "describe why"
```

Rollback restores the previous production version after verifying its checksum.
