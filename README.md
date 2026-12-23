# NBA playoff shot selection

How much should a team's first few playoff games change the prediction of where it will shoot next?

This Python pipeline estimates the share of attempts in five court regions. It combines the offense's regular-season profile, adjusted for the opposing defense, with attempts from the current series. Backcourt shots are excluded. It compares one common weight and separate weights for Game 2 and later games against ridge, lasso, random forests and gradient boosting.

## Run

Use Python 3.12 and GNU Make from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
make all
```

The first run needs internet access for the [NBA Data Archive](https://huggingface.co/datasets/cdechoch/nba-data-archive) and [SportsDataverse schedules and box scores](https://github.com/sportsdataverse/sportsdataverse-data/releases). With a populated raw cache, use `make all FLAGS=--offline`. Downloaded data and generated outputs stay local.

| Stage | Function |
|---|---|
| `make prepare` | Download and reconcile shot totals, construct profiles and pair consecutive verified games. |
| `make validate` | Fit baselines, estimate weights, tune models with nested chronological splits and check predictions. |
| `make evaluate` | Freeze settings, fit on development seasons and score both test seasons without retraining. |
| `make figures` | Generate the error curves, shot profiles, PCA and clustering plots, and venue-adjusted tensor analysis. |

Run stages in order. Unit tests require no downloads. The validation search and bootstrap resampling are the most compute-intensive steps.

## Inspect results

The development period spans 2015–16 through 2022–23. Each of five outer validation seasons uses only earlier seasons for fitting and tuning. The final test covers the 2024 and 2025 playoffs, with 272 team forecasts in 30 series. The primary metric is mean absolute error across five regional shares in percentage points. Lower values indicate more accurate forecasts.

Start with `reports/shot_selection/final/comparison.csv`. The selected two-weight rule is `stage_nested`. Its weights are stored in `frozen.json`. In `intervals.csv`, positive differences favor the selected rule. Intervals resample whole series within each season. The descriptive four-game tensor never enters the predictors.

The pipeline writes plots to `reports/figures/` and `reports/shot_selection/game_errors.pdf`. The generated settings lock rejects a changed selection on rerun so that a new experiment cannot silently replace it.

The evaluation stage also writes `reports/shot_selection/final/training_errors.csv`. Its train column scores the final fits on the same 1,062 development observations used for fitting. Validation scores are chronological out-of-fold predictions. Only the validation scores were used for model selection.
