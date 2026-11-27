# drift-monitoring

What weekly drift checks on a churn model actually catch, and what they miss. Twelve weeks of model inputs
have known events planted in them, and each check (Evidently's data-drift preset, PSI, prediction drift,
plain data-quality rules, and performance once labels arrive) is judged against what really happened.

| weeks | what was planted |
|---|---|
| 1–4 | nothing |
| 5–6 | harmless shift: customers use 10% more data, churn behaviour unchanged |
| 7 | upstream bug: `monthly_charges` arrives in cents instead of dollars |
| 8 | bug fixed |
| 9–12 | concept drift: a competitor targets month-to-month customers. The inputs look exactly the same, but those customers now churn far more |
| 11 | on top of that, `support_calls` is missing for 25% of rows |

The model is a gradient-boosted classifier trained on 20,000 reference customers; each week has 5,000.
Churn labels only arrive four weeks later.

## Results

`python -m driftmon` (with `PYTHONPATH=src`):

| week | planted | Evidently drift | PSI > 0.2 | prediction PSI | mean score | quality rules | actual churn | AUC |
|---|---|---|---|---|---|---|---|---|
| 1–4 | – | – | – | ≤0.002 | 0.20–0.21 | – | 0.21 | 0.80–0.81 |
| 5 | harmless shift | data_gb | – | 0.002 | 0.206 | – | 0.207 | 0.798 |
| 6 | harmless shift | data_gb | – | 0.002 | 0.203 | – | 0.205 | 0.819 |
| 7 | units bug | monthly_charges | monthly_charges | **0.527** | **0.315** | monthly_charges 100% above 213 | 0.205 | 0.782 |
| 8 | – | – | – | 0.002 | 0.207 | – | 0.211 | 0.812 |
| 9 | concept drift | – | – | 0.001 | 0.204 | – | **0.348** | 0.884 |
| 10 | concept drift | – | – | 0.003 | 0.209 | – | **0.346** | 0.876 |
| 11 | concept drift + nulls | – | – | 0.005 | 0.203 | support_calls 25% null | **0.343** | 0.870 |
| 12 | concept drift | – | – | 0.003 | 0.206 | – | **0.361** | 0.878 |

What this shows:

- **The units bug is easy.** Every check catches it: input drift, PSI, prediction drift (0.527, where 0.2
  is the usual line), and a simple "nothing in training was ever this big" rule. The range rule is the one
  I'd trust most, because it says *what* is wrong.
- **Evidently flags the harmless shift; PSI doesn't.** A 10% rise in data use has a normed Wasserstein
  distance above Evidently's 0.1 threshold but a PSI of only 0.03. Neither is wrong; the shift is real. The
  prediction PSI (0.002) is what says it doesn't matter to the model.
- **Concept drift is invisible to every input check.** Weeks 9–12 look identical to the reference: no
  column drifts, prediction PSI stays at or below 0.005, the mean score stays at 0.20. Meanwhile
  real churn has gone from 21% to 35%. The first sign arrives when labels do, four weeks late.
- **AUC goes *up* during the concept drift** (0.80 → 0.88). The competitor's targets were customers the model
  already ranked as risky, so the *ordering* got easier. What broke is calibration: the model predicts 20%
  churn against 35% real. A team watching only AUC would miss it. Compare the mean score with the realised
  rate too.
- **Missing values aren't drift.** The drift test ignores the nulls here, so 25% nulls in `support_calls`
  doesn't flag; only the null-rate rule catches it.

### Sample size

Evidently picks its test from the size of the reference set. With more than 1,000 reference rows numeric
columns get a normed Wasserstein distance, so a statistical test isn't used at all. For a 2% rise in data use
(not something anyone would act on):

| rows per batch | Wasserstein (normed) | Evidently flags | KS p-value | PSI |
|---|---|---|---|---|
| 500 | 0.036 | no | 0.996 | 0.016 |
| 1,000 | 0.052 | no | 0.455 | 0.012 |
| 5,000 | 0.025 | no | 0.543 | 0.002 |
| 50,000 | 0.032 | no | **0.001** | 0.001 |

A KS test calls the trivial shift significant once batches are large enough, while distance measures
don't depend on batch size. That is why the default switches.

On 40 batches drawn from the reference distribution itself, the default raised no false alarms; KS at
p < 0.05 raised two (1.3% of column checks). That is under the nominal 5% because `tenure_months` and
`support_calls` are whole numbers, which makes KS conservative.

## Layout

```
src/driftmon/data.py          reference set and the twelve weeks, with planted events
src/driftmon/monitor.py       model, PSI, Evidently drift, quality rules, weekly table
src/driftmon/experiments.py   sample size and false alarms
tests/                        pytest
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m driftmon
pytest -q
```

Pinned to Evidently 0.7; the API changed a lot from 0.4.

## Limits

Synthetic data, one seed per week, and one model. The quality rules are deliberately simple. In practice
you'd add schema checks and per-segment rates (e.g. churn by contract type), which is where this concept drift
would show first once labels arrive.
