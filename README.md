# FutureCut ✂️

**Your features saw the future. Cut it out.**

FutureCut audits ML code, notebooks and train/test splits for data leakage —
with a causality-first focus on signal and time-series pipelines (ECG, EEG,
wearables, ICU alarms, finance), where the most dangerous leak is invisible:
your features quietly used samples from *after* the decision time.

It ships as three things in one repo:

1. **A CLI** — zero dependencies, never executes your code, CI-ready exit codes.
2. **An Agent Skill** — teach Claude Code / Codex / Cursor to find the leak,
   explain the mechanism, patch it, and re-run the scan.
3. **A GitHub Action** — fail the PR that introduces leakage.

## The bug that started this

An ICU ECG alarm model. Features from the 30 seconds *before* the alarm
(t = 270–300s), official patient-disjoint split, scaler and SMOTE fitted on
train only, threshold chosen on validation. Textbook-clean — except one line:

```python
cleaned = sosfiltfilt(sos, signal_360s)           # zero-phase filter
pre_alarm = cleaned[int(270*fs):int(300*fs)]      # window cut AFTER
```

`sosfiltfilt` is non-causal: it filters forward *and backward*. Samples from
t = 300–360s — after the alarm — influenced the "pre-alarm" features. The
split was honest; the features were not. FutureCut exists to catch exactly
this class of leak, plus the classic ones.

## Quick start

```bash
pip install git+https://github.com/AM-mirzanejad/futurecut
futurecut scan .
```

```text
$ futurecut scan examples/leaky_ecg.py
✗ [HIGH] FC001  examples/leaky_ecg.py:17
    Zero-phase filter runs before the window is cut
    evidence: cleaned = sosfiltfilt(sos, signal_360s)  (window slice follows on line 18)
    fix: Truncate the signal at the decision time FIRST, then filter...

✗ [HIGH] FC003  examples/leaky_ecg.py:24
    Preprocessor fitted before the train/test split
✗ [HIGH] FC004  examples/leaky_ecg.py:25
    Resampler applied before the train/test split
✗ [HIGH] FC006  examples/leaky_ecg.py:26
    Random split although 'patient_id' is present

5 high, 0 medium, 0 low (5 total)
```

Check a split at the data level too:

```bash
futurecut data train.csv test.csv --target label --group patient_id --time timestamp
```

## Use it as an Agent Skill

```bash
npx skills add AM-mirzanejad/futurecut
```

Then ask your agent: *"Audit this pipeline for leakage before I report the
results."* The skill scans, verifies each finding in context, patches
minimally (truncate before filtering, split before fitting, group-disjoint
splits, threshold on validation), re-runs the scan, and reports the honest
metric next to the inflated one.

## Use it in CI

```yaml
- uses: actions/checkout@v4
- uses: AM-mirzanejad/futurecut@v0.1.0
  with:
    path: .
    fail-on: high
```

## What it catches

| ID | Leak |
|---|---|
| FC001 | Zero-phase filter (`filtfilt`/`sosfiltfilt`) before the window cut |
| FC002 | `shift(-k)`, centered rolling, interpolation from the future |
| FC003–FC005 | Scaler/imputer, SMOTE, feature selection fitted before the split |
| FC006 | Random split while patient/subject/user ids are present |
| FC007 | Threshold / operating point derived from the test set |
| FC008 | Test set used as `eval_set` / `validation_data` |
| FC009 | Transformer fitted on test data |
| FC010 | Shuffled split on time-stamped data |
| FC011 | Notebook executed out of order |
| DC001–DC004 | Duplicate rows, group overlap, target-determining features, temporal overlap in CSV splits |

Full rule reference: [`skills/futurecut/references/rules.md`](skills/futurecut/references/rules.md).
Suppress a finding with a reason: `# futurecut: ignore FC001  # truncated upstream`.

## What it does not claim

A clean scan is **not proof** of an honest evaluation. FutureCut is static,
line-order analysis plus split checks; it cannot see post-outcome columns,
label definitions, or site confounding. It means these specific patterns are
absent. External and temporal validation remain the real test — and when
FutureCut removes a leak, expect the metric to drop. That drop is the size of
the lie.

## Examples

- [`examples/leaky_ecg.py`](examples/leaky_ecg.py) — five leaks, one pipeline
- [`examples/clean_ecg.py`](examples/clean_ecg.py) — the same pipeline, honest; FutureCut stays silent
- [`examples/train.csv`](examples/train.csv) / [`test.csv`](examples/test.csv) — duplicate row, patient overlap, post-outcome column

## Contributing

False positives are bugs — the most useful contribution is a minimal snippet
that FutureCut flags wrongly, or a leak pattern it misses. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT © AmirHosein Mirzanejad

[فارسی](README.fa.md)
