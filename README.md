# Does the NFL Put Too Much Weight on Athleticism?

Dhvan Shah, Hong Zhang

Final project using the [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) data. We compare the NGS athleticism and college production scores on how many extra games players start beyond what their draft slot predicts.

**Read the report:** [c13-nfl-final-report.md](c13-nfl-final-report.md)

## Files

- `c13-nfl-final-report.md`: the knitted report, with figures in `c13-nfl-final-report_files/`.
- `c13-nfl-final-report.ipynb`: the notebook the report was knitted from.
- `nfl-big-bowl-2027.ipynb`: our full exploratory project notebook (supplemental), including the analyses cut from the final report.
- `pyproject.toml`, `uv.lock`: the Python environment.

## Reproducing the report

The data is licensed CC BY-NC 4.0, and the competition rules don't allow redistributing it, so it isn't in this repo. To reproduce:

1. Join the competition on Kaggle and create an API token.
2. Set your Kaggle credentials (`KAGGLE_USERNAME` and `KAGGLE_KEY`, or a `KAGGLE_API_TOKEN`). The notebook downloads the data with `kagglehub` on its first run.
3. Install [uv](https://docs.astral.sh/uv/), then knit the report:

```bash
uv sync
uv run jupyter nbconvert --to markdown --execute c13-nfl-final-report.ipynb
```
