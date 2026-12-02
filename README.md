# Hillstrom Email Experiment: A/B Analysis and Uplift Modeling

**Question.** In a randomized email experiment on 64,000 customers (Hillstrom, 3 arms: Womens email, Mens email, no email; 2-week outcome window):
1. Does email increase visits, conversions and spend, and by how much?
2. If only part of the list can be emailed, does an uplift model pick better customers than a simple baseline?

## Key Results

- **Email clearly increases visits.** `Womens E-Mail` vs `No E-Mail`: **+4.52 pp** visit rate (95% CI [3.89, 5.16], Holm-adjusted p < 1e-40), and **+$0.42 spend per customer** (95% CI [0.15, 0.69]) on the full data.
- **Effects vary across customers, but only weakly.** On the held-out test set (8,539 customers), the X-learner's Qini coefficient is **0.038** (95% CI [0.003, 0.072]), so it ranks customers better than random.
- **The uplift model does not beat a simple response model.** The Qini difference between the X-learner and "target likely visitors" is **+0.003** (95% CI [−0.035, 0.041]). With a 20% budget, the response model captures **28%** of the incremental visits versus **14%** for the X-learner. The X-learner only pulls ahead at a 50% budget (+0.87 pp visits, CI [0.08, 1.67]).
- **Winner's curse made visible.** The X-learner's lead over the response model shrinks from +0.017 Qini on validation to +0.003 on test, which is why the test set was kept locked until the end.
- **Spend at test scale is inconclusive.** With only 65 buyers in the test pair, the send-all spend lift is +$0.43 (CI [−0.11, 0.91]). The CI is wider because the sample is 5× smaller, not because it contradicts the full-data result.

![Qini curves on test](reports/figures/qini_test.png)

## Approach

- **Pre-registered plan.** The outcome, comparison pair, α, and multiple-testing families were [locked before any outcome by arm was viewed](docs/analysis_plan.md). Every later change is logged with its timing in [docs/decisions.md](docs/decisions.md).
- **Validity first.** SRM check (χ², p = 0.904) and covariate balance (max |SMD| = 0.016).
- **A/B analysis.** Wald CIs, delta-method lift, Welch test and bootstrap for spend, Holm/BH correction, MDE, and Lin/HC2 covariate adjustment. A peeking simulation shows false-positive inflation and calibrates a Pocock boundary.
- **Uplift modeling.** S-, T- and X-learners on LightGBM, compared against response and random baselines. The data are split 60/20/20; the number of trees is chosen by 5-fold CV inside train, and the model is selected on valid.
- **One-shot test evaluation.** The test set is opened once, behind a code lock. Metrics are the Qini coefficient (bootstrap and paired-bootstrap CIs) and IPW estimates of the incremental visits and spend from targeting the top-k% of customers.

Details: [A/B results](docs/ab_results.md) · [peeking](docs/peeking.md) · [uplift models](docs/uplift_models.md) · [test results](docs/test_results.md) · [one-page summary (Vietnamese)](docs/report_one_page.md). All output tables are in [`reports/tables/`](reports/tables).

## Limitations

- Data are from 2008, and there is no cost or margin data, so the analysis estimates gross revenue, not profit or a break-even budget.
- Models rank on `visit`. The test set is too small to draw conclusions about `spend` per budget level.
- The `Mens E-Mail` uplift analysis was added after the A/B results were seen, so it is exploratory only.

## How to Run (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

```powershell
.venv\Scripts\python scripts\download_data.py
.venv\Scripts\python scripts\run_validity.py
.venv\Scripts\python scripts\run_ab.py
.venv\Scripts\python scripts\run_peeking.py
.venv\Scripts\python scripts\make_split.py
.venv\Scripts\python scripts\run_baselines.py
.venv\Scripts\python scripts\run_uplift.py
.venv\Scripts\python scripts\run_test_eval.py --rerun
.venv\Scripts\python -m pytest tests -q
```

`run_test_eval.py` logs every opening of the test set in [`reports/tables/TEST_OPENED.txt`](reports/tables/TEST_OPENED.txt). Re-running it requires `--rerun`.

## Repository Structure

- `src/uplift_ab/`: Python package (statistics, peeking simulation, learners, Qini, IPW policy value)
- `scripts/`: pipeline runners
- `sql/`: DuckDB queries
- `tests/`: pytest suite, including hand-computed checks for the core functions
- `docs/`: analysis plan, decision log, and phase reports
- `reports/`: output tables (CSV) and figures

## Note

This project was built with AI assistance (Claude) for both the underlying knowledge and the code. Every reported number comes from the scripts in this repository and was re-run independently during review.

## References

- Hillstrom, K. (2008). *MineThatData E-Mail Analytics and Data Mining Challenge.*
- Künzel, S. et al. (2019). Metalearners for estimating heterogeneous treatment effects. *PNAS.*
- Radcliffe, N. (2007). Using control groups to target on predicted lift. *Direct Marketing Analytics Journal.*
- Lin, W. (2013). Agnostic notes on regression adjustments to experimental data. *Annals of Applied Statistics.*
