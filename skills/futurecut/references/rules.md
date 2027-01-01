# FutureCut rules

## Code rules

| ID | Severity | Pattern | Fix |
|---|---|---|---|
| FC001 | high | `filtfilt`/`sosfiltfilt` before the analysis window is sliced | Truncate at decision time first, then filter |
| FC002 | high/medium | `shift(-k)`, `rolling(center=True)`, interpolation from the future | Positive lags only; windows end at t |
| FC003 | high | Scaler/imputer/encoder/PCA fitted before the split | Split first; fit on train inside a Pipeline |
| FC004 | high | SMOTE/resampler applied before the split | Resample the training fold only |
| FC005 | high | Feature selection before the split | Select inside CV / on train only |
| FC006 | high | Random split while a patient/subject/user id is present | Group-disjoint split |
| FC007 | high | ROC/PR curve or threshold derived from test | Threshold on validation, locked |
| FC008 | high | Test set passed as `eval_set`/`validation_data` | Validation carved from train |
| FC009 | high | Transformer fitted on test data | Fit train, transform test |
| FC010 | medium | Shuffled split on time-stamped data | Chronological split |
| FC011 | medium | Notebook executed out of order | Restart & Run All |

## Data rules (CSV splits)

| ID | Severity | Pattern | Fix |
|---|---|---|---|
| DC001 | high | Identical rows in train and test | Deduplicate before splitting |
| DC002 | high | Group/entity overlap between splits | Group-disjoint split |
| DC003 | high | Feature perfectly determines / correlates ≥0.98 with target | Remove post-outcome columns |
| DC004 | high | Test period overlaps training period | Chronological split with a gap |

Suppress one finding with a reason:
`# futurecut: ignore FC001  # signal already truncated upstream in load.py`
