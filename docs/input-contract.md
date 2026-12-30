# Prediction input contract

The trained model expects these nine raw fields with the same semantics and measurement window as the UCI source. Header whitespace and capitalization are normalized in CSVs. JSON API field names must match exactly.

| Column | Meaning | Accepted values |
|---|---|---|
| `call_failure` | Number of call failures | Non-negative integer |
| `complains` | Complaint indicator | 0 or 1 |
| `subscription_length` | Subscription duration, months | Integer ≥ 1 |
| `charge_amount` | Ordinal charge band, not currency | 0–10 |
| `seconds_of_use` | Total call duration, seconds | Non-negative integer |
| `frequency_of_use` | Number of calls | Non-negative integer |
| `frequency_of_sms` | Number of SMS messages | Non-negative integer |
| `distinct_called_numbers` | Distinct called numbers | Non-negative integer |
| `tariff_plan` | Tariff type | 1 = pay as you go, 2 = contractual |

All accepted integer fields are bounded by 1 billion. Missing, non-finite, fractional, Boolean, and invalid categorical values are rejected. Required columns must be present. Other CSV columns are ignored, including target labels and identifiers. Duplicate normalized headers are rejected. CSV data must be UTF-8, at most 10 MB and 50,000 records; the JSON batch limit is 1,000 records.

## Output

- `risk_score`: estimated score between 0 and 1, not a guaranteed or externally calibrated probability.
- `retention_review`: true if the score meets the frozen review threshold.
- `outside_training_range`: true if any raw feature lies outside the observed training min/max.
- `record_number`: one-based row number in exported CSVs.

See [example CSV](../examples/customer_features.csv) and [example JSON](../examples/customer.json). Both are transformed from actual source records and demonstrate the interface, not external validation.
