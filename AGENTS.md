# Agent Guide

This repository holds the code that finds and tracks the "heat storms" shown in
the Reuters Climate Monitor. It is a Python package (`reuters_temperature_storms`)
with a command line tool named `rts`. Read the [README](README.md) first for
what the project does and where its data comes from.

## Repository Structure

- `src/reuters_temperature_storms/`: The package and its command line interface.
- `tests/`: Tests for the package and for the helper scripts.
- `scripts/`: Development helpers (release artifact check, worktree setup,
  suppression ratchet). They are not part of the published package.
- `data/`: The catalog of storms published with the analysis.
- `notebooks/`: Example analysis notebooks.
- `pyproject.toml`: Package metadata and tool configuration.
- `.github/workflows/`: Continuous integration and the tag-triggered PyPI release.
- `Makefile`: Common development and verification commands.

## Development Workflow

Install dependencies with:

```sh
make bootstrap
```

It is safe to run again at any time. It installs only what `uv.lock` lists,
installs the pre-commit hooks, and links the agent skills. In a linked worktree
it also creates an ignored `.env.worktree` with a stable `WORKTREE_ID`.

Use these commands while making changes:

```sh
make check   # Fast, non-mutating lint, format, type, dependency and workflow checks
make test    # Run the tests
make verify  # Everything CI runs: checks, tests, manifest, build and wheel smoke test
```

`make hooks` runs every pre-commit hook and may modify files.

If your shell sets `UV_ENV_FILE=.env` but a fresh worktree has no `.env`, plain
`uv run` stops with "No environment file found". The `make` targets handle this.
For other commands use `make run ARGS="..."`. Never create or copy a `.env` just
to silence the error.

### Lint and type suppressions

`make check` includes `make suppression-check`. It lists every `# noqa`,
`# ty: ignore[...]` and `# type: ignore` comment and compares the list with
`scripts/suppression_baseline.json`. It fails when a suppression is new, or when
the baseline lists one that is gone.

Never add a suppression just to make a check pass. Fix the code first. If one is
truly needed, name the rule and write the reason after it, for example
`# noqa: S603 - fixed argument list`. To remove entries after cleaning up, run
`uv run python scripts/check_suppression_inventory.py --write-baseline`. To
approve a new one, get a reviewer to agree, then add `--allow-growth` and commit
the baseline in the same pull request.

### Agent skills

Skills live in `.github/skills/<name>/SKILL.md` (`code-review`, `work-safely`).
`make link-skills` links `.claude/skills` to that folder. Each skill starts with
front matter holding `name` (same as its folder) and `description`.
`tests/test_skills.py` checks the layout.

## Worktrees and Parallel Agents

Start new work from the remote copy of `main`, never from local `main`:

```sh
git fetch origin main
git worktree add -b my-branch ../my-repo-my-branch origin/main
cd ../my-repo-my-branch
make bootstrap
```

- Edit only the current checkout. Never modify the primary checkout or sibling
  worktrees. Give each agent its own worktree.
- Do not run `git stash`, `git reset`, `git clean`, or `git checkout -- .` where
  another session may be working. The stash list is shared by every worktree. Make
  a temporary WIP commit on your own branch instead.
- Avoid broad clean or delete operations.
- Edit files with editor tools, not `sed -i`.
- Coordinate ownership of conflict-prone files such as `uv.lock` and generated
  data.
- After a pull request merges, remove its worktree and local branch.
  `make prune-worktrees` lists what is safe to remove; add `ARGS=--apply` to
  remove them. Never delete a worktree with uncommitted or unpushed work.

## Change Guidelines

- Keep code, tests, README and package configuration in step.
- Add tests under `tests/` for new behavior.
- Write Google-style docstrings for every function, including private ones. List
  every argument under `Args`, add `Returns` and `Raises` when they apply, and
  add an `Examples` section for new code. Ruff checks the sections it can.
- Use short type hints (`list`, `X | None`) and prefer classes, dataclasses and
  Pandera or Pydantic models over piles of loose functions in new code.
- Storm identity and naming are fixed by design (see `CHANGELOG.md`). Do not
  change how IDs, names, ordering or cell digests are produced without an explicit
  request, and update the tests that pin them.
- Shapely is pinned to an exact version and footprint ordering accepts only GEOS
  releases verified to give byte-identical shapes (3.13.1 and 3.14.1). Do not
  loosen either casually; check any new release with real outputs first.
- Use the configured Ruff and ty checks; do not add duplicate tooling.
- Do not commit generated build output, virtual environments, `.env` files,
  `.env.worktree`, or credentials.

## Changelog

For user-facing behavior, compatibility, or security changes, add a concise entry
under `Unreleased` in `CHANGELOG.md`. Skip internal-only changes.

## Releases

Agents may prepare and validate a release but must not create tags, releases, or
package publications without explicit human approval. The continuous deployment
workflow publishes to PyPI when a version tag such as `2.0.0` is pushed, and only
when the `PYPI_PUBLISH_ENABLED` repository variable is `true`.
