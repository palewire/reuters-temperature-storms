# Contributing

Clone the repository, move into the directory, and install dependencies:

```sh
make bootstrap
```

The command works in the primary checkout or a linked worktree and installs the
pre-commit hooks.

Run the fast, non-mutating checks:

```sh
make check
```

Run the complete local verification suite before opening a pull request:

```sh
make verify
```

User-facing changes need an entry under `Unreleased` in `CHANGELOG.md`.
See `AGENTS.md` for the worktree rules and the lint suppression policy that
apply to people and assistants alike.

## Type checking with ty

The version of ty lives in `uv.lock`, and the pre-commit hook runs that copy.
Rule names in `[tool.ty.rules]` must exist, and any `# ty: ignore[...]` comment
that is no longer needed is reported by `unused-ignore-comment`.
