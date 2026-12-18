# Milestone 3: executed software tests

The original checkpoint is loaded on CPU; the reference implementation is copied from the supplied notebook.
Environment: Python 3.12.16, PyTorch 2.7.1+cpu, CPU.

## Synthetic (unseen) input parity

| Input | Notebook reference | Flask | Difference | Output |
|---|---:|---:|---:|---|
| Routine simulation | 0.000017 | 0.000017 | 0.00e+00 | Legitimate |
| Variable simulation | 0.005262 | 0.005262 | 0.00e+00 | Legitimate |
| Anomalous simulation | 0.909626 | 0.909626 | 0.00e+00 | Potential fraud |

Synthetic examples are independently constructed and have no verified labels; results demonstrate software behaviour only.

## Additional original validation-only parity

| Input | Notebook reference | Flask | Difference | Output |
|---|---:|---:|---:|---|
| Validation row 198608 | 0.000031 | 0.000031 | 2.91e-11 | Legitimate |
| Validation row 198609 | 0.000004 | 0.000004 | 8.19e-12 | Legitimate |
| Validation row 199180 | 0.861656 | 0.861656 | 0.00e+00 | Potential fraud |

## Checks

- PASS: Home page loads
- PASS: Health endpoint reports CPU readiness
- PASS: Three synthetic inputs match notebook reference to 3 decimals
- PASS: Three original validation-only rows match notebook reference
- PASS: Saved training means match original CSV
- PASS: Saved training standard deviations match original CSV
- PASS: Empty transaction returns HTTP 400 and message
- PASS: Missing component returns HTTP 400 and message
- PASS: Non-numeric component returns HTTP 400 and message
- PASS: Non-finite component returns HTTP 400 and message
- PASS: Negative amount returns HTTP 400 and message
- PASS: Negative time returns HTTP 400 and message
- PASS: Valid CSV batch: 3 results
- PASS: Batch agrees with single predictions
- PASS: Wrong extension returns HTTP 400 and message
- PASS: Wrong headers returns HTTP 400 and message
- PASS: Empty file returns HTTP 400 and message
- PASS: Header-only returns HTTP 400 and message
- PASS: Invalid UTF-8 returns HTTP 400 and message
- PASS: Invalid row returns HTTP 400 and message

## CPU timing
100 warmed single predictions: median 0.118 ms; mean 0.150 ms; p95 0.201 ms.
Measured in the execution environment, not the student's laptop; rerun locally for submission.
