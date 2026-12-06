## What this changes

<!-- One or two sentences. Link the issue it closes: "Closes #12" -->

## How to check it

<!-- The command(s) you ran, with seed/config, and what you saw. -->

```bash
pytest -q
multi-crane-rl ...
```

## Checklist

- [ ] Tests pass locally (`pytest -q`) and new behaviour has a test
- [ ] `ruff check src tests examples` is clean
- [ ] No new runtime dependency (numpy / torch / PyYAML only), no `.pt` files outside `artifacts/`
- [ ] Docs or `--help` text updated when the API or CLI changed
- [ ] If the scenario generator or a metric changed, the browser implementation in `dashboard/curriculum_runs/crane_script.js` was updated too
