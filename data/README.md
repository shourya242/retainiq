# Data source

**Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository.**
DOI: https://doi.org/10.24432/C5JW3Z
Dataset documentation: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
Original ZIP: https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip
License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The file `Customer Churn.csv` is the unmodified CSV from the official ZIP. SHA-256:
`90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`.

Each row corresponds to a historical customer from an Iranian telecom company. Predictor data summarizes the first nine months; the target records churn at the end of month twelve. This project uses normalized column names and engineered ratios. The charge amount is an ordinal field, not currency; the downloaded file includes value 10 even though documentation describes 0–9. The source has no explicit customer ID in the CSV. The derived SQLite database, reports and model are adaptations of this source. Do not interpret score estimates as actual revenue.
