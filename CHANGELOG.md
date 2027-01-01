# Changelog

## 0.7.2

- Held-out validation on 14 new repos: strict leakage precision 21.6%
  (vs 36.4% on the tuned set); fixes from that round: local
  `train_test_split` shadowing, bare `*_id` identifiers (seed/auth)
  no longer trigger group rules, demo/gallery resampling without
  evaluation or split suppressed, downstream-evaluation gate for
  medium FC001/FC003, FC027 confidence lowered.


All notable changes to FutureCut are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com); versions follow SemVer.

## [0.4.2] - 2027-01-01
### Added
- MCP Registry ownership marker and publishing workflow.

## [0.4.1] - 2027-01-01
### Added
- First PyPI release via trusted publishing: `pip install futurecut`.

## [0.4.0] - 2027-01-01
### Added
- Rules FC021–FC033 from the leakage-taxonomy literature: expanding stats
  including the current row, preprocessing before cross-validation,
  train-set scoring, global outlier clipping, vectorizer before split,
  duplication oversampling, Keras validation_split, feature built from
  target, shuffled KFold ignoring groups/time, train+test concatenation,
  stacking on in-sample predictions, post-outcome feature names, label
  horizon without purge gap. Data checks DC008/DC009 (constant/ID-like,
  duplicated columns). Total: 33 code rules + 9 data checks.
- `futurecut init` scaffolding, LSP server (`futurecut lsp`), Dockerfile,
  per-rule severity overrides in `[tool.futurecut.severity]`, MCP
  `server.json` for the official MCP Registry.
- Scan study of public signal-ML repos (docs/study.md).

## [0.3.0] - 2027-01-01
### Added
- `futurecut scan https://github.com/owner/repo` — audit any public repo
  (or a .zip) without cloning.
- `--fix` conservative autofixes (centered rolling, backward fill,
  merge_asof direction) with `--dry-run`.
- MCP server (`futurecut mcp`): scan_code / scan_path / explain_rule /
  list_rules for any MCP-capable agent.
- pytest plugin + `futurecut.testing.assert_no_leakage`, Jupyter magic
  (`%%futurecut`), VS Code extension with inline diagnostics.
- Web playground on GitHub Pages (runs entirely in the browser).
- Contributor rule recipe and good-first-issue surface.

## [0.2.0] - 2027-01-01
### Added
- Rules FC012–FC020: whole-recording normalization, augmentation before
  split, target encoding on all data, overlapping windows + random split,
  model selection on test, resampling before cut, centered smoothing,
  spatial filters (ICA/CSP) fitted on all data, merge_asof from the future.
- FC002 now catches backward fill; FC009 catches models fitted on test.
- Data checks DC005 near-duplicates, DC006 conflicting labels,
  DC007 distribution shift (PSI).
- Output formats: SARIF (GitHub code scanning), GitHub annotations,
  single-file HTML report, JUnit XML.
- `futurecut rules`, `futurecut explain <RULE>`, `futurecut demo`.
- `--select/--ignore/--exclude`, `--baseline/--write-baseline`,
  `--output`, and `[tool.futurecut]` config in pyproject.toml.
- pre-commit hook, issue/PR templates, CITATION.cff, rule reference docs,
  benchmark corpus, PyPI trusted-publishing workflow.

## [0.1.0] - 2027-01-01
### Added
- First release: zero-dependency CLI with 11 code rules (FC001–FC011) and
  4 CSV split checks (DC001–DC004), Agent Skill, GitHub Action,
  English/Persian READMEs, leaky/clean examples.
