# Model card: flight delay risk (carrier x airport x month)

## What it predicts
For a carrier at an airport in a given calendar month, **before the month starts**:
1. `probability_delayed_month`: probability that more than 10% of that carrier's arrivals at that airport arrive 15+ minutes late.
2. `expected_avg_delay_minutes`: typical (median-loss) average arrival delay per arriving flight.

It does **not** predict whether one particular flight will be late.

## Inputs (all known in advance)
Carrier, airport, month, expected number of arrivals, and optionally last month's and the same month last year's delay rate and
average delay. Same-month cancellations, diversions and per-cause delay counts are deliberately excluded: they are only known after the
month and leak the answer (the original notebook's regressor used them; see README and issue #5).

## Data and validation
BTS Airline_Delay_Cause, 2015 to 2023, 29 carriers, 393 airports, 178,747 usable rows (341 rows without flights dropped).
**Chronological split**: train on the earliest 80% of months, test on the latest 20% (March 2022 to December 2023). Hyper-parameters
were chosen on a validation window inside the training months; the test months were scored once. The shipped model is refit on all months.

## Results on the future test months
| | Model | Baselines |
|---|---|---|
| Classifier ROC-AUC | **0.812** (train 0.869) | 0.675 carrier-airport historical rate; 0.733 last month's rate; 0.50 constant |
| Classifier PR-AUC / Brier | 0.956 / 0.124 | Brier of a constant: 0.149 |
| Classifier without history inputs | 0.750 | |
| Regressor MAE (min per flight) | **6.49** (train 4.94) | 7.76 train mean; 7.96 train median; 8.11 last month's value |
| Regressor R-squared | 0.01 | |

## Known limits (read before using)
* **The regressor is weak.** It beats the baselines on typical error (about 16% lower MAE than predicting the mean) but explains almost none of
  the variance (R-squared 0.01) because delay minutes are heavy-tailed (one row has 1,916 min/flight). Use it as a rough typical-delay estimate only.
  The notebook's MAE 3.10 / R-squared 0.36 was inflated by same-month leakage.
* **Probabilities drift.** The share of delayed months rose from 74.5% (train) to 82.9% (test). The classifier ranks well but under-predicts the
  level on the newest months (mean predicted 0.766 vs observed 0.829). Retrain regularly on recent data and monitor predicted vs observed rates.
* F1 and accuracy are misleading here: with about 80% positives, "always delayed" scores F1 0.90. Use AUC / PR-AUC / calibration.
* Trained only on pairs seen in the data; `known_route=false` in the response means the pair never occurred in training and the score is an extrapolation.
* Small months (a handful of flights) are noisy; the scores are not reliable for them.
* No information on weather forecasts, schedules or events; US domestic carriers only; data ends in 2023.
