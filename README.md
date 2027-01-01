# FutureCut ✂️

**Your features saw the future. Cut it out.**

[![CI](https://github.com/AM-mirzanejad/FutureCut/actions/workflows/ci.yml/badge.svg)](https://github.com/AM-mirzanejad/FutureCut/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/futurecut)](https://pypi.org/project/futurecut/)

FutureCut audits ML code, notebooks and train/test splits for data leakage —
with a causality-first focus on signal and time-series pipelines, where the
most dangerous leak is invisible: your features quietly used samples from
*after* the decision time.

It ships as one audit engine with every surface ML people actually use:

1. **A CLI** — zero dependencies, never executes your code, CI-ready exit codes.
2. **An Agent Skill** — teach Claude Code / Codex / Cursor to find the leak,
   explain the mechanism, patch it, and re-run the scan.
3. **A GitHub Action** — fail the PR that introduces leakage, with inline
   annotations or SARIF in the Security tab.
4. **A pre-commit hook** — catch the leak before it is committed.
5. **An MCP server** (`futurecut mcp`) — any MCP-capable agent can call it.
6. **A web playground** — paste a pipeline, get findings, nothing uploaded:
   [am-mirzanejad.github.io/FutureCut](https://am-mirzanejad.github.io/FutureCut/)
7. **pytest + Jupyter integrations** — `assert_no_leakage()` in your test
   suite, `%%futurecut` in your notebook, and a VS Code extension in
   [`vscode/`](vscode/).

## 60-second tour

```bash
pip install futurecut
futurecut demo          # scan a planted leaky pipeline
futurecut scan .        # scan your repo
futurecut scan https://github.com/owner/repo   # scan any public repo, no clone
futurecut scan . --fix  # conservative autofixes for mechanical leaks
```

```text
$ futurecut scan examples/leaky_pipeline.py
✗ [HIGH] FC001  examples/leaky_pipeline.py:17
    Zero-phase filter runs before the window is cut
    evidence: cleaned = sosfiltfilt(sos, signal)  (window slice follows on line 18)
    fix: Truncate the signal at the decision time FIRST, then filter...

✗ [HIGH] FC003  examples/leaky_pipeline.py:24
    Preprocessor fitted before the train/test split
✗ [HIGH] FC004  examples/leaky_pipeline.py:25
    Resampler applied before the train/test split
✗ [HIGH] FC006  examples/leaky_pipeline.py:26
    Random split although 'patient_id' is present

5 high, 0 medium, 0 low (5 total)
```

Check a split at the data level too:

```bash
futurecut data train.csv test.csv --target label --group patient_id --time timestamp
```

## Evidence it is everywhere

We scanned 200 public Python files that combine zero-phase filtering with
ML code: **about 1 in 3 contained a high-severity leakage pattern**, and
the dominant one was filtering before the window cut. Methodology and
honest limitations: [`docs/study.md`](docs/study.md).

## The leak your split can't see

Imagine a model that must decide at t = 300s, using only the 30 seconds
before it. The split is group-disjoint, the scaler and SMOTE are fitted on
train only, the threshold is chosen on validation. Textbook-clean — except
one line:

```python
cleaned = sosfiltfilt(sos, signal)             # zero-phase filter
window = cleaned[int(270*fs):int(300*fs)]      # window cut AFTER
```

`sosfiltfilt` is non-causal: it filters forward *and backward*. Samples from
after t = 300s influenced the features that were supposed to come only from
before it. The split was honest; the features were not. FutureCut exists to
catch exactly this class of leak, plus the classic ones.

## Install — pick your surface

| Surface | Command |
|---|---|
| CLI | `pip install futurecut` |
| Agent Skill | `npx skills add AM-mirzanejad/FutureCut` |
| GitHub Action | `uses: AM-mirzanejad/FutureCut@v0.4.0` |
| pre-commit | see snippet below |
| MCP server | `futurecut mcp` (stdio) — tools: scan_code, scan_path, explain_rule |

MCP Registry name: `mcp-name: io.github.AM-mirzanejad/futurecut`
| pytest | `from futurecut.testing import assert_no_leakage` |
| Jupyter | `%load_ext futurecut.magic` then `%%futurecut` |
| VS Code | extension in [`vscode/`](vscode/) — inline diagnostics on save |
| Playground | [am-mirzanejad.github.io/FutureCut](https://am-mirzanejad.github.io/FutureCut/) |
| LSP server | `futurecut lsp` — diagnostics in any LSP editor |
| Docker | `docker build -t futurecut . && docker run --rm -v "$PWD:/work" futurecut scan .` |
| Scaffold | `futurecut init` — CI workflow + pre-commit config in one command |

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/AM-mirzanejad/FutureCut
    rev: v0.4.0
    hooks:
      - id: futurecut
```

Then ask your agent: *"Audit this pipeline for leakage before I report the
results."* The skill scans, verifies each finding in context, patches
minimally (truncate before filtering, split before fitting, group-disjoint
splits, threshold on validation), re-runs the scan, and reports the honest
metric next to the inflated one.

## Use it in CI

```yaml
permissions:
  contents: read
  security-events: write   # only if you upload SARIF
steps:
  - uses: actions/checkout@v4
  - uses: AM-mirzanejad/FutureCut@v0.4.0
    with:
      path: .
      fail-on: high
      format: github       # inline PR annotations
```

## What it catches

36 code rules + 9 data checks. Full reference with fixes:
[`docs/rules.md`](docs/rules.md), or `futurecut rules` / `futurecut explain FC001`.

| ID | Leak |
|---|---|
| FC001 | Zero-phase filter (`filtfilt`/`sosfiltfilt`) before the window cut |
| FC002 | `shift(-k)`, centered rolling, backward fill/interpolation |
| FC003–FC005 | Scaler/imputer, SMOTE, feature selection fitted before the split |
| FC006 | Random split while patient/subject/user ids are present |
| FC007 | Threshold / operating point derived from the test set |
| FC008 | Test set used as `eval_set` / `validation_data` |
| FC009 | Model or transformer fitted on test data |
| FC010 | Shuffled split on time-stamped data |
| FC011 | Notebook executed out of order |
| FC012 | Whole-recording normalization/baseline before the window cut |
| FC013 | Augmentation before the split |
| FC014 | Target/mean encoding computed over all rows |
| FC015 | Overlapping sliding windows, then a random split |
| FC016 | Model/hyperparameter selection scored on test or full data |
| FC017 | Resampling/interpolation over the full series before cut/split |
| FC018 | Centered smoothing (Savitzky-Golay, median, Gaussian) before the cut |
| FC019 | ICA/CSP spatial filters fitted on all recordings |
| FC020 | `merge_asof(direction='forward')` — point-in-time join from the future |
| FC021–FC028 | Expanding stats incl. current row, preprocessing before CV, train-set scoring, global outlier clipping, vectorizer before split, duplication oversampling, validation_split, feature built from target |
| FC029–FC033 | Shuffled KFold ignoring groups/time, train+test concat, stacking on in-sample predictions, post-outcome feature names, label horizon without purge gap |
| DC001–DC009 | Duplicate & near-duplicate rows, group overlap, target-determining features, temporal overlap, conflicting labels, distribution shift (PSI), constant/ID-like and duplicated columns in CSV splits |

Suppress a reviewed finding with a reason:
`# futurecut: ignore FC001  # input truncated upstream`.

## Output formats & configuration

```bash
futurecut scan . --format sarif --output futurecut.sarif   # GitHub code scanning
futurecut scan . --format html  --output report.html       # shareable report
futurecut scan . --format json|markdown|github|junit
futurecut scan . --select FC001,FC006 --exclude 'notebooks/*'
futurecut scan . --write-baseline baseline.json            # adopt on a legacy repo
futurecut scan . --baseline baseline.json                  # fail only on NEW leaks
```

```toml
# pyproject.toml
[tool.futurecut]
ignore = ["FC011"]
exclude = ["notebooks/*"]
fail-on = "high"
```

## How it compares

| | FutureCut | Generic data validators | Manual review |
|---|---|---|---|
| Causality leaks (filter/normalize/smooth before cut) | ✅ | ❌ | sometimes |
| Split-order leaks (fit/SMOTE/select before split) | ✅ | ❌ | sometimes |
| Group & temporal split checks on CSVs | ✅ | partial | sometimes |
| Agent Skill that patches the leak | ✅ | ❌ | ❌ |
| Runs in CI / pre-commit, zero dependencies | ✅ | heavy | ❌ |
| Data-quality expectations & drift dashboards | ❌ | ✅ | ❌ |

## FAQ

**Does a clean scan prove my model is honest?**
No. FutureCut is static, line-order analysis plus split checks; it cannot
see post-outcome columns, label definitions, or site confounding. A clean
scan means these specific patterns are absent. External and temporal
validation remain the real test — and when FutureCut removes a leak, expect
the metric to drop. That drop is the size of the lie.

**Will it execute my code?**
Never. It parses Python ASTs and reads CSVs. Safe on untrusted repos.

**Why no 0–100 trust score?**
Because a single number would claim more certainty than static analysis has.
You get findings with mechanisms and fixes instead.

**False positive?**
That is a bug we want: open a false-positive issue with a minimal snippet.

## Examples

- [`examples/leaky_pipeline.py`](examples/leaky_pipeline.py) — five leaks, one pipeline
- [`examples/clean_pipeline.py`](examples/clean_pipeline.py) — the same pipeline, honest; FutureCut stays silent
- [`examples/leaky_finance.py`](examples/leaky_finance.py) — future shift, centered rolling, backward fill, shuffled time split
- [`examples/leaky_tabular.py`](examples/leaky_tabular.py) — target encoding + augmentation before split
- [`examples/leaky_notebook.ipynb`](examples/leaky_notebook.ipynb) — out-of-order notebook
- [`examples/train.csv`](examples/train.csv) / [`test.csv`](examples/test.csv) — duplicate row, patient overlap, post-outcome column
- [`benchmarks/cases/`](benchmarks/cases/) — labeled corpus guarding against false positives in CI

## Roadmap

- [x] PyPI release (`pip install futurecut`, `uvx futurecut scan .`)
- [x] Conservative `--fix` for mechanical cases
- [ ] VS Code Marketplace + GitHub Action Marketplace listings
- [x] Scan study: causality-leak rate across public signal/time-series repos ([docs/study.md](docs/study.md))
- [ ] More rules from false-positive/missed-leak reports

## Contributing

False positives are bugs — the most useful contribution is a minimal snippet
that FutureCut flags wrongly, or a leak pattern it misses. See
[CONTRIBUTING.md](CONTRIBUTING.md). If FutureCut caught a leak in your
pipeline, a star helps other people find it before their reviewer does. ⭐

## License

MIT © AmirHosein Mirzanejad

[فارسی](README.fa.md)
