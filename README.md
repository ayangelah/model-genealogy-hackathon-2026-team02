# Model genealogy starter

Workspace for the Constellation Model Genealogy Hackathon. Use
[WRITEUP.md](WRITEUP.md) to record your method and results.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and set up
the locked Python environment and local Git hooks:

```sh
uv sync --locked --python 3.11
uv run --locked pre-commit install --hook-type pre-commit --hook-type pre-merge-commit
```

The hooks run `ty` for commits and merge commits. GitHub Actions runs Ruff and
`ty` on pushes and pull requests. Run the same checks locally with:

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning
```
