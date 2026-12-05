# tier01_style_clf (method A)

Output-style teacher classifier after Sun et al., "Idiosyncrasies in LLMs" (arXiv
2502.12150), in a cheap form. Results and dry-run scores: `notes/style_clf.md`.

- `text.py`: answer extraction. gpt-oss outputs are parsed from `raw`: the final channel,
  else the analysis channel. Everything is cut to 1500 characters (about Gemma's 400-token
  budget) so length and endings are comparable.
- `run.py`: per capability, TF-IDF (word 1-2 + char_wb 2-5) multinomial LR over the 8
  teachers, GroupKFold(5) by prompt. Each fold also scores student and base texts for its
  held-out prompts (out-of-fold), then paired student-minus-base shifts give a z per teacher.
  `--field reasoning` trains on teacher reasoning traces and scores the gpt-oss analysis
  channel (maverick and large3 return no reasoning). `--emb` uses `embed.py` vectors instead.
- `embed.py`: BAAI/bge-base-en-v1.5 CLS embeddings on CPU (project env, shared HF cache).
- `predict.py`: maps evidence to presence probabilities (mapping in the notes).

On the team02 host (W = outputs/tier01/work/style_clf, venv with scikit-learn there):

    $W/venv/bin/python src/experiments/tier01_style_clf/run.py
    $W/venv/bin/python src/experiments/tier01_style_clf/run.py --field reasoning
    $W/venv/bin/python src/experiments/tier01_style_clf/predict.py $W/tfidf_answer.json \
        --reasoning $W/tfidf_reasoning.json --out $W/pred_tfidf_combo.json
