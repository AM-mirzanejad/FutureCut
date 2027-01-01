# Contributing to FutureCut

FutureCut grows by rules, and rules grow from real pipelines. The most
useful contributions, in order:

1. **A minimal snippet FutureCut flags wrongly** — false positives are bugs.
   Open a false-positive issue with the smallest triggering code and why it
   is actually safe.
2. **A leak pattern it misses** — ideally from a real pipeline (anonymized).
   Include the mechanism: what information crosses which boundary?
3. **A new rule** — the highest-impact contribution. See the recipe below.
4. **Examples & benchmark cases** — a leaky/clean pair in `examples/` or
   `benchmarks/cases/` that teaches one leak clearly.
5. **Integrations** — editor, CI, notebook or agent surfaces that reuse the
   CLI's JSON/SARIF output.

## Adding a rule (30–60 minutes)

1. Register it in `src/futurecut/rules.py`: id (next free FC/DC number),
   name, severity, one-sentence summary, concrete fix.
2. Detect it in `src/futurecut/scanner.py` (code) or
   `src/futurecut/data_checks.py` (CSV). Prefer silence over noise: a
   correct pipeline must stay clean, and every finding states evidence and
   a fix. When unsure, emit `medium`, not `high`.
3. Add tests in `tests/`: one leaky snippet that must fire, one clean
   snippet that must stay silent.
4. Regenerate docs: `docs/rules.md` and
   `skills/futurecut/references/rules.md` mirror the registry.
5. Run `python -m unittest discover -s tests` — including the self-scan
   test (FutureCut must stay clean on its own source).

Ground rules:

- **Zero runtime dependencies.** Standard library only, forever. That is
  why FutureCut installs anywhere and never executes scanned code.
- **No trust scores.** Findings with mechanisms, not a 0–100 number.
- **Honesty over coverage.** A rule that cries wolf costs more trust than a
  leak it misses; when in doubt, ask in an issue first.

New here? Issues labeled `good first issue` are scoped to one rule or one
example and include the exact snippet to start from.
