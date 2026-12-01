# Recorded local verification

Executed 1 December 2026 on Windows with Python 3.13.17 and scikit-learn 1.9.1.

- IBM dataset validated: 7,043 rows; SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
- Reproducible stratified split: 4,225 train / 1,409 validation / 1,409 test.
- Compared seven candidate parameter settings with three-fold training-only CV.
- Random forest selected: CV average precision 0.67446; logistic regression 0.66493.
- Validation F2 selected threshold 0.16; test ROC-AUC 0.84411 and average precision 0.65191.
- Eleven pytest cases passed, including disjoint partitions, train-only imputation statistics, unknown-category handling, artifact serialization, real-artifact API inference equivalence, validation failures, and missing-model readiness.
- FastAPI was verified in-process through its test client, not as a cloud deployment.
- Published repository: [Saurav-Kiron/churnlens](https://github.com/Saurav-Kiron/churnlens).
- [GitHub Actions run 46662944644](https://github.com/Saurav-Kiron/churnlens/actions/runs/46662944644) passed on Ubuntu: dependency installation, dataset verification, model training, all eleven tests, and evaluation artifact upload. This run verified implementation commit `2332bc3`.

Training was repeated after an output-format cleanup; it produced the same model choice and test metrics. This was not a search using test results. Full results are in `reports/metrics.json`. The installed Starlette test client emits a deprecation warning recommending a future HTTP client migration; all eleven checks pass with the recorded dependency set.
