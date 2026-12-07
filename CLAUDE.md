# Agent rules for this repository

- Write everything in English: code, comments, docs, logs, and commit messages. This is the most important rule.
- This repository reproduces one paper (FlashBoB, arXiv 2609.24089, Table 1 d=64 on A100 80GB) for the NeurIPS 2026 x ML Intern Repro Hackathon. Keep it self-contained and re-runnable with `./reproduce.sh`.
- Keep `third_party/FlashBoB` an exact upstream copy. Add behavior in this repo (for example `scripts/cell.py`), never by editing vendored files.
- Committed evidence is the latest complete A100 run, `results/nvidia_a100_sxm4_80gb.json` and `logs/a100/`, plus the N=65,536 cell in `results/nvidia_a100_80gb_pcie.json` and `logs/a100-pcie/`, and the software-stack A/B in `results/stack-ab/` and `logs/stack-ab/`. Never hand-edit them; re-run instead.
- Never commit tokens, e-mail addresses, home-folder paths, or Modal workspace names. Run `./reproduce.sh --check` before every commit.
- Do not commit while a Modal run is uploading or running.
- The verdict rule lives in `scripts/make_report.py`. Do not change it to fit a result.
