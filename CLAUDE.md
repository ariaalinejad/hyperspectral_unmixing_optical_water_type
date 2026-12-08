# CLAUDE.md

Hyperspectral unmixing (EDAA) for optical water types (OWTs). Started as a poster (PACE, Baltic
Sea), now being developed into a journal paper for Limnology and Oceanography: Methods.

## Repo layout

- `common/`: code shared by the poster and the journal work (`edaa.py`, `spectra_selection.py`).
  Config-free; settings are passed in as arguments. Installed as an editable package, so
  `from common.edaa import BlindEDAA` works from any folder.
- `poster/`: the poster pipeline (`config.py`, `download_pace.py`, `run_edaa.py`,
  `visualize_owt.py`, `interpret_endmembers.py`) and its fitted `endmembers.npz`. Keep it
  reproducible: do not change its behavior. The exact poster code is also tagged `poster-v1`.
- `journal/`: the journal project. `PLAN.md` (plan, status, key results for the paper),
  `LOG.md` (log of important changes), `references/` (papers, git-ignored).
- `external/pyOWT`: Bi & Hieronymi's pyOWT as a pinned git submodule, put on the path by
  `dev-mode-dirs` in `pyproject.toml` (`import pyowt`). Do not edit it. After cloning, run
  `git submodule update --init` and `uv sync --inexact`.
- Each folder has its own `config.py`; scripts import the one next to them.
- Move code into `common/` only when both projects actually use it.
- Data lives outside the repo, under `/home/ariaa/smallSatLab/data/`.

## Documents to keep up to date

- `journal/PLAN.md`: short and concise. Update status, decisions and key numbers when they change;
  remove what is outdated rather than appending.
- `journal/LOG.md`: add a dated entry for every important change (what, why, where).
- Design rationale for the poster code stays in `poster/working-notes/design_notes.md`.

## Writing (paper text)

- Keep the author's writing style. When improving text, make only motivated changes and state
  the motivation; do not re-formulate text that already works.
- Style references: the WHISPERS paper (`../WHISPERS-DR-for-WQP/main.tex`), the calibration
  paper (`../IEEE-Calibration-paper/`), and the poster. Concise, "we", quantitative claims with
  numbers, acronyms defined at first use, American spelling, `Chl-a` hyphenated.
- No em dashes; use comma or semicolon.
- Do not invent results, numbers or citations; leave a clear placeholder instead.
- L&O Methods structure: Introduction, Materials and procedures, Assessment, Discussion,
  Comments and recommendations.

## Code

- Keep the existing style of this repo: snake_case functions, `# %%` cells, imports at the top,
  shared settings in `config.py`, f-strings, printed summaries of the numbers that matter.
- Keep comments to a minimum; only where the reason is not obvious from the code.
- Prefer the simplest readable solution (Occam's razor). No abstractions, options or error
  handling for cases that do not occur. Reuse `common/` and existing functions before writing
  new ones.
- Figures for the paper are authored at their final printed size (see `journal/paper_style.py`
  once it exists).
