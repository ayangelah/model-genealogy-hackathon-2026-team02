# Team rules for coding agents

## Shared account
Everyone on the team uses the same `team02` account on this node. Only create or
change files inside your own workstream folder. Never delete, move or overwrite
other people's files, and never switch branches in a shared working folder.

## Model weights cache
- Use one shared Hugging Face cache for all model weights. Before any download or
  model load, set: `export HF_HOME=/home/team02/hf-cache`
- Do not set HF_HOME, HF_HUB_CACHE or TRANSFORMERS_CACHE to any other path, and do
  not pass cache_dir or local_dir to download or load calls.
- Before downloading a model, check whether it is already in the shared cache. If
  another process is downloading the same model, wait for it.
- Download students at the pinned revision listed in src/genealogy/models.py.
- Never delete, move or modify anything inside the shared cache. Never copy weights
  out of it, and never call save_pretrained on a full model.
- Run `df -h /home/team02` before any download over 5 GB. If less than 500 GB would
  remain afterwards, stop and ask your user.

## Keys and submissions
- Never print, log or commit API keys or tokens.
- Dry runs are free. Never make an official submission without a human saying so;
  it locks the whole team out for 30 minutes.

## Git
- Add files by name. Never use `git add -A` or `git add .`.
- Never commit model weights, caches or large data files.
