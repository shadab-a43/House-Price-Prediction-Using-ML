# Hyperparameter Tuning Report

## 1. Objective

The objective of hyperparameter tuning was to improve the performance of the selected Gradient Boosting Regressor by finding a better combination of hyperparameters.

Gradient Boosting was selected because it achieved the lowest Mean Absolute Error (MAE) among the five models evaluated during model comparison.

## 2. Tuning Method

GridSearchCV was used with 5-fold cross-validation.

- Training samples: 3,500
- Untouched test samples: 1,500
- Cross-validation folds: 5
- Parameter combinations: 48
- Total model fits: 240
- Scoring metric: Negative Mean Absolute Error
- Random state: 42

The preprocessing pipeline was included in GridSearchCV to prevent data leakage. Each fold fitted preprocessing only on its training portion.

## 3. Hyperparameter Search Grid

| Hyperparameter | Values Tested |
|---|---|
| n_estimators | 100, 200, 300 |
| learning_rate | 0.05, 0.1 |
| max_depth | 2, 3 |
| min_samples_split | 2, 5 |
| min_samples_leaf | 1, 2 |

Total combinations: 3 × 2 × 2 × 2 × 2 = 48.

## 4. Best Hyperparameters

The best combination found by GridSearchCV was:

| Hyperparameter | Best Value |
|---|---:|
| n_estimators | 300 |
| learning_rate | 0.1 |
| max_depth | 3 |
| min_samples_split | 5 |
| min_samples_leaf | 1 |

## 5. Best Cross-Validation Results

- Mean CV MAE: 1,222,082.65
- Standard Deviation of CV MAE: 47,155.55

These values represent cross-validation performance, not final test-set performance.

## 6. Performance Improvement

| Configuration | Mean CV MAE |
|---|---:|
| Before tuning | 1,246,037.64 |
| After tuning | 1,222,082.65 |

The tuned model reduced Mean CV MAE by approximately 1.92%.

This is a modest improvement over the original Gradient Boosting configuration.

## 7. Model Saving

The best fitted pipeline was saved at:

`models/best_gradient_boosting.joblib`

It contains both:
- The fitted preprocessing pipeline
- The tuned Gradient Boosting Regressor

The pipeline was refitted on all 3,500 training samples by GridSearchCV.

## 8. Test Set Protection

The 1,500 test samples were not used during hyperparameter tuning.

They will be used later for independent final model evaluation.

## 9. Conclusion

Gradient Boosting achieved the best performance among the five models tested.

Hyperparameter tuning improved its cross-validation MAE from 1,246,037.64 to 1,222,082.65.

The tuned Gradient Boosting pipeline has been saved and selected for the next evaluation stage.

**Note:** The dataset's currency and real-world price provenance are unverified. Therefore, price values are reported without assigning a currency.