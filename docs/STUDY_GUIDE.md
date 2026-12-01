# Learning and interview guide

## Explain the problem

The target is whether a customer in IBM's sample is labeled as having churned. Each row is one customer. The model learns relationships between account/service features and the binary target. It cannot prove why a person churned or guarantee what will happen next.

## Follow one training run

1. `load_data` checks columns, IDs, categories, and numeric validity. Blank total charges become missing values.
2. `split_data` separates train, validation, and test rows. Inspect `reports/splits.csv` to see each assignment.
3. The pipeline imputes numeric values, scales them, and one-hot encodes categories. The pipeline is fitted inside each CV fold, preventing preprocessing from learning from validation folds.
4. Logistic regression learns a linear relationship in log-odds. A random forest combines decision trees to capture nonlinear interactions. CV compares their average precision.
5. The training winner predicts on the validation set. A fixed grid chooses the score threshold that maximizes F2.
6. The held-out test set produces the final report. The estimator and preprocessing are saved together for inference.

## Explain the metrics

Accuracy can look good by predicting the majority class. Recall is the fraction of actual churners caught; precision is the fraction of flagged customers who actually churned. Lowering a threshold usually increases recall and false positives. F2 weights recall more strongly than precision. ROC-AUC measures ranking over true/false-positive rates. Average precision summarizes precision at recall changes and should be compared against the positive class prevalence. Brier score measures squared probability error; lower is better. None establishes business benefit by itself.

Read the confusion matrix in `reports/metrics.json` as true negatives, false positives, false negatives, true positives. Explain all four numbers in plain language before discussing a percentage.

## Guided exercises

1. Run training and find the selected model, train CV score, threshold, test average precision, and dummy baseline. Explain why each uses different data.
2. Send the example request through `/docs`. Change `tenure` to a negative value and explain the 422 response. Omit `TotalCharges` and inspect how the training median fills it.
3. Run the tests. Explain why the partition test checks customer IDs and why the preprocessing test checks the median from training rows.
4. Inspect the most important features in `importance.csv`. Explain why a negative importance can arise from sampling variation or redundant features.
5. On a fresh experimental branch, compare F1 and F2 threshold objectives using training/validation only. Use a new untouched holdout for an independent final comparison if repeated test-driven experimentation occurs.

## Questions to prepare

- Why is customer ID excluded? It is an identifier rather than a generalizable predictor.
- Why is scaling important for logistic regression? It puts numeric inputs on comparable scales for optimization and regularization.
- Why keep preprocessing inside the pipeline? Training and inference use the same transformations, and CV fits transformations only on each training fold.
- Why not fit the imputer on the entire dataset? That would allow holdout information to influence training.
- Why not choose a threshold on the test set? It would turn the test set into development data and bias the reported result.
- Why not promise calibrated probabilities? A classifier score can be useful for ranking while being poorly calibrated; Brier score alone is not a full calibration study.
- Why not claim retention impact? There is no intervention experiment or real customer deployment.
- What should improve next? Define a real prediction horizon, obtain time-indexed data, evaluate temporal generalization, assess calibration and subgroups, and agree on intervention costs before choosing a production threshold.

## Resume claims

Describe this as a personal machine learning project. Claim implemented pipelines, comparison, measured held-out results, and local API inference. Do not claim production deployment, real customers, live monitoring, remote CI success, or retention revenue unless those steps are separately completed and verified.
