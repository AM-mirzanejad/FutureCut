# Benchmark corpus

Labeled leaky/clean snippets. `tests/test_benchmark.py` asserts every leaky
case triggers its rule and every clean case stays silent, so false-positive
regressions fail CI. Add a case here whenever a rule is added or a false
positive is reported: name it `<rule>_<slug>.py` for leaky cases and
`clean_<slug>.py` for clean ones.
