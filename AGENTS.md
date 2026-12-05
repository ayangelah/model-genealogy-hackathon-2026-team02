# Repo instructions

- Ask explicitly before using non-empty GPUs. Do not run jobs on a GPU that already has processes or memory in use without asking the user first.
- By default, keep each separate implementation or experiment in its own
  `src/experiments/<experiment_name>/` directory. Keep experiment-specific code,
  configuration, and documentation together there; put reusable shared code in
  `src/genealogy/`. Use `src/experiments/example/` as the initial example.

## Model weights cache (shared team02 account)

- Use one shared Hugging Face cache for all model weights. Before any download or
  model load, set:
    export HF_HOME=/home/team02/hf-cache
- Do not set HF_HOME, HF_HUB_CACHE or TRANSFORMERS_CACHE to any other path, and do
  not pass cache_dir or local_dir to download or load calls. local_dir makes a
  second full copy.
- Before downloading a model, check whether it is already in the shared cache and
  reuse it. If another process is already downloading the same model, wait for it
  instead of starting a second download.
- Download students at the pinned revision listed in src/genealogy/models.py.
- Never delete, move or modify anything inside the shared cache. Never copy weights
  out of it, and never call save_pretrained on a full model.
- Run `df -h /home/team02` before any download over 5 GB. If less than 500 GB would
  remain afterwards, stop and ask your user.
- Small outputs such as text generations, features and results go in your own
  workstream folder, not in the cache.

Before working in this repository, read `AGENTS.local.md` in the repository root
if it exists. It contains private, repo-scoped instructions that supplement this
shared file. Do not commit that file or copy its contents into tracked files.

Never print, log, or commit `.env` secrets.

## Shared server account

Everyone uses the same `team02` account. Keep work in your own workstream folder.
Never delete, move, or overwrite other people's files, and never switch branches
in a shared working folder.

## Keys and submissions

Never print, log, or commit API keys or tokens. Dry runs are free. Never make an
official submission without human authorization; it locks the team out for 30 minutes.

## Git

Add files by name, not with `git add -A` or `git add .`. Never commit model weights,
caches, or large data files.
