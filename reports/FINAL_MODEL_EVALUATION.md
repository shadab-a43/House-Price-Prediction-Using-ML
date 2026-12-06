# Final Model Evaluation Report

## 1. Objective

The objective of final model evaluation was to measure the performance of the tuned Gradient Boosting Regressor on previously unseen test data.

The saved model was evaluated without retraining or further hyperparameter tuning.

## 2. Evaluation Setup

- Dataset: Indian_House_Price_Dataset.csv
- Total samples: 5,000
- Training samples: 3,500 (70%)
- Testing samples: 1,500 (30%)
- Input features: 13
- Model: Tuned Gradient Boosting Regressor
- Random state: 42

The test set was kept separate during model training and hyperparameter tuning.

## 3. Final Evaluation Metrics

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1,164,382.68 |
| Root Mean Squared Error (RMSE) | 1,540,305.31 |
| R-squared (R²) | 0.971890 |

The R² score indicates that the model explains approximately 97.19% of the variation in the target variable on the test set.

The MAE represents an average absolute prediction error of approximately 1.16 million dataset units.

## 4. Prediction Validation

- Total predictions generated: 1,500
- All predictions were finite.
- No NaN or infinite predictions were found.
- Final evaluation completed successfully.

## 5. Prediction Analysis

Three visualizations were generated using the test-set predictions.

### 5.1 Actual vs Predicted

The scatter plot shows points generally close to the diagonal reference line, indicating that predicted values are generally close to actual values.

### 5.2 Residual Distribution

The residual histogram shows a high concentration of errors around the center, with fewer observations toward the extremes.

This suggests that most prediction errors are relatively concentrated around zero.

### 5.3 Residuals vs Predicted

Most residual points appear close to the zero-error horizontal line, with points distributed both above and below it.

This is generally a favourable pattern. A more detailed visual inspection would be needed to rule out subtle systematic patterns.

## 6. Generated Visualizations

The following graphs were saved in `reports/figures/`:

1. `actual_vs_predicted.png`
2. `residual_distribution.png`
3. `residuals_vs_predicted.png`

## 7. Model Selection

The tuned Gradient Boosting Regressor was retained as the selected model because it achieved the best cross-validation performance among the models evaluated and produced strong results on the untouched test set.

## 8. Limitations

- The dataset's currency and real-world provenance are unverified.
- Performance results apply to this dataset and its test split.
- Strong test performance does not guarantee the same results on real-world housing data.
- Further validation on independent real-world datasets would be needed before practical deployment.

## 9. Conclusion

The tuned Gradient Boosting Regressor achieved an MAE of 1,164,382.68, an RMSE of 1,540,305.31, and an R² score of 0.971890 on 1,500 unseen test samples.

The prediction analysis graphs also showed generally favourable patterns.

The model has successfully completed final evaluation and is ready for the next project stage.

**Note:** All price values are reported in dataset units because the currency has not been verified.