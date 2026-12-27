# Synthetic credit risk explorer

## Run the demonstration

Use the [Windows setup](../README.md#run-on-windows) from the repository root.
After a Phase 6 installation, rerun the editable install to add Streamlit.
The local API needs the trusted Phase 5 model bundle and report. Run Phase 6
after training to produce the matching inference report. The repository
does not distribute these private artifacts.

In PowerShell, start the API and wait for application startup to complete.

```powershell
.\.venv311\Scripts\python.exe -m uvicorn home_credit.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Open another PowerShell terminal in the same directory.

```powershell
.\.venv311\Scripts\python.exe -m streamlit run dashboard/app.py
```

Visit [the simulator](http://127.0.0.1:8501). The project configuration
binds Streamlit to loopback, disables telemetry and file watching, and runs
without automatically opening a browser. Stop both processes with Ctrl+C.
Use only invented inputs. These local services have no authentication.

## A short walkthrough

1. Start with **Reference profile**, the [public example](../examples/application.json).
   Note the raw probability of payment difficulties and its leading contributions.
2. Select **No bureau loans**. The count becomes zero and the bureau statistics
   become missing. A missing measurement can move a tree prediction even when
   the profile supplies no value for that field.
3. Choose **Late payments**. This restores the reference bureau history and
   adds twelve invented payment records, three late. The starting financial
   amounts are identical across cases. Differences between profiles reflect
   all fields changed together.
4. Move **Credit amount**. Inspect the 48 inputs to see credit divided by
   income, annuity divided by credit and credit divided by goods price change
   together. Annuity divided by income stays fixed. Reset restores all four
   starting amounts and keeps the selected history.
5. Open **Model evaluation**. The performance numbers describe a fixed
   validation population. They should stay the same as the simulator changes.

## How to read the output

The UI validates a complete prepared application with the same Pydantic
schema as the [API](inference.md). It sends one request to `POST /explain`
on loopback. The server reuses the fitted pipeline and returns one raw
probability, a base value and local TreeSHAP terms. The dashboard never
loads the model or queries applicant tables.

The six largest nonzero terms by magnitude appear on a shared scale for
the current profile. A negative term lowers log odds relative to the base
value and a positive term raises them. Compare the signed numbers across
profiles because the scale can change. Expand the calculation to inspect
all terms, including the encoded contract columns.

```text
log_odds = base_log_odds + sum(all_contributions)
raw_probability = 1 / (1 + exp(-log_odds))
```

The bars are neither percentage points nor causal effects. Correlated inputs,
missing histories and external scores can encode unequal access to credit.
The sliders enforce numeric constraints but cannot guarantee that every
combination reflects a plausible loan. No score constitutes a lending
recommendation. Real use would require independent validation, subgroup
assessment, governance and monitoring.

## Validation and troubleshooting

- The evaluation view selects only aggregate fields from the configured
  `reports/phase5.json`. It checks the winner against the running model and
  verifies its digest and raw probability mode against `reports/inference.json`.
  Phase 5 does not independently record a model digest. Keep reports from
  the same training run together and restart FastAPI after retraining.
- ROC-AUC measures ranking. PR-AUC uses average precision. Precision,
  recall and F1 use the raw 0.50 diagnostic cutoff. Brier score measures
  mean squared probability error. Sigmoid calibration is shown for comparison.
  The validation split has been inspected before and is separate from the
  unlabeled Kaggle test population.
- If the API is offline, the simulator still exposes the prepared inputs.
  Check [API readiness](http://127.0.0.1:8000/health), then choose **Retry
  connection**. An HTTP 404 can indicate a server started before the upgrade.
  Missing or incompatible reports hide the validation metrics.
- The [offline tests](../README.md#run-on-windows) use a temporary synthetic
  model and a loopback server on an ephemeral port. Streamlit AppTest exercises
  changes, reset and disconnection without a browser or Kaggle files.
