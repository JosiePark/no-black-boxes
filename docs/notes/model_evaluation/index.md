# Model evaluation

How to tell whether a model is any good, compare models fairly, and keep
checking once it is deployed.

**Prerequisites:** the first few notebooks of
[Supervised learning](../supervised_learning/index.md).

Evaluation specific to one domain lives in that domain's section: posterior
predictive checks in [Bayesian inference](../bayesian_inference/index.md),
sampler diagnostics in [MCMC](../mcmc/index.md), backtesting in
[Time series](../time_series/index.md), ranking metrics in
[Recommender systems](../recommender_systems/index.md), and so on.

```{toctree}
:maxdepth: 1

3.1 Data splitting and leakage <data_splitting_and_leakage>
3.2 Bias-variance trade-off <bias_variance>
3.3 Cross-validation <cross_validation>
```

## Planned

1. Cross-validation variants (`cross_validation_variants.ipynb`): stratified, grouped, nested
2. Classification metrics (`classification_metrics.ipynb`): confusion matrix, precision/recall, F-beta, ROC-AUC, PR-AUC, log loss
3. Regression metrics (`regression_metrics.ipynb`): MSE, MAE, MAPE, R², quantile loss
4. Imbalanced data (`imbalanced_data.ipynb`): resampling, class weights, threshold choice
5. Calibration (`calibration.ipynb`): reliability diagrams, Platt scaling, isotonic regression
6. Hyperparameter tuning (`hyperparameter_tuning.ipynb`): grid, random, Bayesian optimisation
7. Comparing models (`comparing_models.ipynb`): hypothesis testing (p-values, type I and II
   errors, confidence intervals), bootstrap CIs, paired tests, McNemar, multiple comparisons
8. Interpretability (`interpretability.ipynb`): permutation importance, partial dependence, SHAP
9. Fairness (`fairness.ipynb`): group metrics, trade-offs between fairness definitions
10. Monitoring and drift (`monitoring_and_drift.ipynb`): data and concept drift after deployment
