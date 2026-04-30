# RuleGAD (NeurIPS Open-Source Friendly Layout)

This repository contains two experimental code paths (`rule1_code`, `rule2_code`) for graph anomaly detection experiments.

## Why this reorganization

To make this project easier to open-source and submit with a NeurIPS paper, this repo now includes:

- A clear top-level README (this file)
- Standard open-source metadata (`LICENSE`, `CONTRIBUTING`, `.gitignore`)
- A reproducibility checklist and directory migration plan in `docs/`

## Current layout (non-breaking)

```text
.
├── rule1_code/                 # baseline / earlier pipeline
├── rule2_code/                 # main experiments and scripts
├── docs/
│   ├── OPEN_SOURCE_CHECKLIST.md
│   └── REORG_PROPOSAL.md
├── REPRODUCIBILITY.md
└── MANIFEST*.txt
```

## Suggested target layout (for camera-ready open source)

```text
.
├── src/rulegad/                # reusable package code
├── scripts/                    # train/eval/reproduce entry scripts
├── configs/                    # experiment configs
├── tests/                      # unit/integration tests
├── data/README.md              # data acquisition & preprocessing only
├── docs/                       # method + reproducibility docs
├── README.md
├── pyproject.toml
└── requirements.txt
```

See details in `docs/REORG_PROPOSAL.md`.

## Reproducibility first

Please read:

- `REPRODUCIBILITY.md`
- `docs/OPEN_SOURCE_CHECKLIST.md`

These two files should be updated before public release.

## Compatibility entrypoints

To keep behavior unchanged while moving toward an OSS layout, new wrappers were added:

- `python scripts/rule1/train.py` -> delegates to `rule1_code/main_train.py`
- `python scripts/rule2/train.py` -> delegates to `rule2_code/main_train.py`
- `python scripts/rule2/eval_best.py` -> delegates to `rule2_code/run_best_eval.py`

These wrappers do not change model/training logic; they only provide cleaner public entrypoints.

## Unified config index

For open-source readability, a top-level `configs/` index was added without moving runtime configs.
See `configs/README.md`, `configs/rule1/INDEX.md`, and `configs/rule2/INDEX.md`.

## Quick checks

- `make check-structure`
- `make smoke`

For reproducibility commands, see `docs/COMMANDS.md`.
