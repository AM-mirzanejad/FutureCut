# Contributing

False positives are bugs. The most useful contributions, in order:

1. **A minimal snippet FutureCut flags wrongly** — open an issue with the
   smallest code that triggers it and why it is actually safe.
2. **A leak pattern it misses** — ideally from a real pipeline (anonymized).
   Include the mechanism: what information crosses which boundary?
3. **A new rule** — add it to `src/futurecut/scanner.py` or
   `data_checks.py`, a test in `tests/`, and a row in
   `skills/futurecut/references/rules.md`. Rules must prefer silence over
   noise: a correct pipeline stays clean, and every finding states evidence
   and a concrete fix.

Run tests: `python -m unittest discover -s tests -v`
No runtime dependencies — keep it that way.
