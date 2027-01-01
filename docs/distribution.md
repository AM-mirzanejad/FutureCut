# Distribution checklist

Sequenced by leverage. PyPI first: MCP Registry and awesome-python judge
by package presence/downloads.

## Prerequisite (maintainer, one-time)
- [x] PyPI pending publisher for `futurecut` → releases publish automatically
- [x] GitHub Pages (main, /docs) → playground live
- [ ] Repo social preview upload (docs/social-preview.png)
- [ ] Pin FutureCut on the profile

## Registries (no review / instant)
- [x] Official MCP Registry (io.github.AM-mirzanejad/futurecut, v0.4.4): `mcp-publisher publish` with `server.json`
      (name `io.github.AM-mirzanejad/futurecut`); Glama/PulseMCP auto-ingest
- [ ] Glama: claim listing at glama.ai/mcp/servers (needed for awesome-mcp badge)
- [ ] awesomeskills.dev/en/submit — paste repo-root URL
- [ ] mcp.so/submit (free tier)

## Awesome-list PRs (one alphabetical line each)
- [ ] punkpeye/awesome-mcp-servers — Data/ML category + Glama badge
- [ ] Sagargupta16/awesome-skills — Testing & QA table row (no star minimum)
- [ ] kelvins/awesome-mlops — Model Testing & Validation:
      `* [FutureCut](https://github.com/AM-mirzanejad/FutureCut) - Causality-first data-leakage audit for ML pipelines: CLI, Agent Skill, MCP server, GitHub Action.`
- [ ] awelist/awesome-mlops — CI/CD for ML, same one-liner
- [ ] vinta/awesome-python — later (repo ≥1 month + PyPI + traction)
- [ ] pre-commit featured hooks — later (>500 stars); topic `pre-commit-hooks` set

## Launch week (after PyPI + playground live)
- [ ] Show HN: `Show HN: FutureCut – audit ML pipelines for data leakage`
      + hand-written first comment (why, how, what's rough, feedback wanted)
- [ ] r/MachineLearning + r/mlops: post the mechanism, demo output, link last
- [ ] DataTalks.Club / MLOps.community Slack: share scan-study results
- [ ] Persian dev channels: mechanism post in Persian (README.fa.md exists)
