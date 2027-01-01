# FutureCut for VS Code

Inline data-leakage diagnostics for ML pipelines. Requires the CLI:
`pip install git+https://github.com/AM-mirzanejad/FutureCut`
(or `pip install futurecut` once on PyPI).

Audits Python files on save; command palette: **FutureCut: Audit current
file for leakage**. Findings appear as errors/warnings with the rule id
(FC001…) and the concrete fix.
