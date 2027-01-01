# Scan study: how often do public signal-ML pipelines leak?

**Date:** 2027-01-01 · **Tool:** FutureCut v0.4.0 (33 code rules) ·
**Method:** GitHub code search, first 100 matching Python files per query,
scanned file-by-file. Aggregate statistics only — no repository is named,
because a static finding is evidence to review, not a verdict.

## Results

| Query | Matches on GitHub | Files scanned | Repos | Files with ≥1 high finding | Files with FC001 |
|---|---|---|---|---|---|
| `sosfiltfilt language:Python` | 50,816 | 100 | 87 | **32** | 27 |
| `filtfilt train_test_split language:Python` | 1,534 | 100 | 78 | **37** | 25 |

High-severity findings by rule (both samples combined):

| Rule | Meaning | Findings |
|---|---|---|
| FC001 | Zero-phase filter before the window cut | 93 |
| FC003 | Preprocessor fitted before the split | 16 |
| FC029 | Shuffled KFold ignoring groups/time | 12 |
| FC012 | Whole-recording normalization before the cut | 7 |
| FC031 | Stacking on in-sample predictions | 7 |
| FC028 | Feature built from the target column | 6 |
| FC002 | Feature reads the future (shift/center/bfill) | 4 |
| FC013 | Augmentation before the split | 3 |
| FC005/FC006/FC018/FC022 | Selection / random group split / smoothing / pre-CV fitting | 2/2/2/1 |

## Reading this honestly

- Roughly **one in three** sampled files that combine zero-phase filtering
  with ML code contains at least one high-severity leakage pattern, and the
  dominant pattern is exactly the causality leak FutureCut was built for:
  filtering the full signal before cutting the analysis window.
- **Limitations:** code-search ranking is not a random sample; files were
  scanned in isolation (cross-file truncation/splitting is invisible, which
  can create false positives); findings were not manually verified per
  repository, which is why results are aggregate-only. Treat the rates as
  an upper-bound signal that the pattern is common, not as an accusation
  against any specific project.
- Reproduce it: `futurecut scan https://github.com/owner/repo` on any
  public repo, or run the same queries and scan the matched files.

## Why it matters

A zero-phase filter is non-causal: it filters forward and backward. Applied
before the window cut, samples from after the decision time shape the
features that supposedly come only from before it. The split can be
perfectly honest and the features still leak — and the reported metric is
inflated by exactly the leaked information.
