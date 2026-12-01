# Dataset provenance

Source: [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv), in IBM's Apache-2.0 licensed code-pattern repository. See the [upstream license](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/LICENSE).

Run `python -m churnlens.download` to retrieve the sample. Raw CSV files are excluded from Git. Each training report records the exact downloaded file SHA-256. The sample represents a fictional telecommunications company. Its target is `Churn` and its identifier is `customerID`; neither is a predictor. Blank `TotalCharges` values become missing values, imputed using training medians inside each CV fold.

This is a static sample without event timestamps or a documented future prediction horizon. The random holdout demonstrates methodology, not prospective accuracy at a real telecom provider. Do not claim retention revenue or production validation from these results.
