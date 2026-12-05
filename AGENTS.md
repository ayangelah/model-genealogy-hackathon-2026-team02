# Repo instructions

- Ask explicitly before using non-empty GPUs. Do not run jobs on a GPU that already has processes or memory in use without asking the user first.
- By default, keep each separate implementation or experiment in its own
  `src/experiments/<experiment_name>/` directory. Keep experiment-specific code,
  configuration, and documentation together there; put reusable shared code in
  `src/genealogy/`. Use `src/experiments/example/` as the initial example.

Before working in this repository, read `AGENTS.local.md` in the repository root
if it exists. It contains private, repo-scoped instructions that supplement this
shared file. Do not commit that file or copy its contents into tracked files.

Never print, log, or commit `.env` secrets.
