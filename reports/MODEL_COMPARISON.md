# Model Comparison Report

## 1. Objective

The objective of this experiment was to train and compare multiple regression algorithms to identify the most suitable model for the Indian House Price Prediction project.

Five regression models were evaluated using 5-fold cross-validation to compare their prediction performance and consistency.

## 2. Dataset Preparation

- **Dataset:** Indian_House_Price_Dataset.csv
- **Total records:** 5,000
- **Input features:** 13
- **Target variable:** Price
- **Excluded columns:** Property_ID and Property_Age

The dataset was divided into:

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 3,500 | 70% |
| Untouched Test | 1,500 | 30% |
| **Total** | **5,000** | **100%** |

The split was performed using `train_test_split` with `random_state=42`.

The test dataset was kept untouched during model training and cross-validation.

## 3. Data Preprocessing

A reusable preprocessing pipeline was integrated with every regression model.

The pipeline included:

- Median imputation for numerical features.
- Standard scaling for numerical features.
- Most frequent value imputation for categorical features.
- One-Hot Encoding for categorical features.
- Handling of previously unseen categories using `handle_unknown="ignore"`.

Preprocessing was fitted separately within each cross-validation training fold to prevent data leakage.

## 4. Models Evaluated

The following five regression algorithms were compared:

1. Linear Regression
2. Ridge Regression
3. Decision Tree Regressor
4. Random Forest Regressor
5. Gradient Boosting Regressor

### Model Configuration

| Model | Configuration |
|---|---|
| Linear Regression | Default parameters |
| Ridge Regression | alpha = 1.0 |
| Decision Tree | random_state = 42 |
| Random Forest | 200 estimators, random_state = 42 |
| Gradient Boosting | 200 estimators, learning_rate = 0.1, max_depth = 3 |

## 5. Evaluation Metrics

Three evaluation metrics were used:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted prices. Lower values are better.
- **Root Mean Squared Error (RMSE):** Penalizes larger prediction errors more heavily. Lower values are better.
- **R² Score:** Measures how much variation in the target variable is explained by the model. Higher values are better.

Each model was evaluated using 5-fold cross-validation on the training dataset.

## 6. Cross-Validation Results

The following table shows the average performance across five folds.

| Model | Mean MAE | Std MAE | Mean RMSE | Mean R² |
|---|---:|---:|---:|---:|
| Gradient Boosting | 1,246,037.64 | 47,653.67 | 1,689,634.47 | 0.967445 |
| Ridge Regression | 1,535,074.61 | 22,616.87 | 2,092,447.42 | 0.950162 |
| Linear Regression | 1,536,076.10 | 22,219.87 | 2,092,543.16 | 0.950158 |
| Random Forest | 1,762,089.37 | 24,823.95 | 2,385,124.89 | 0.935258 |
| Decision Tree | 2,674,632.96 | 44,992.97 | 3,575,440.37 | 0.854538 |

## 7. Best Performing Model

**Gradient Boosting Regressor** achieved the best overall performance.

Its average cross-validation results were:

- Mean MAE: 1,246,037.64
- Mean RMSE: 1,689,634.47
- Mean R²: 0.967445
- Standard Deviation of MAE: 47,653.67

The model achieved the lowest MAE and RMSE and the highest R² score among all five evaluated models.

## 8. Model Selection Decision

Gradient Boosting Regressor was selected for further development because:

- It achieved the lowest average prediction error.
- It produced the highest R² score.
- It consistently performed well across all five folds.
- It outperformed the other evaluated algorithms on the selected evaluation metrics.

It will be used as the primary candidate for hyperparameter tuning.

## 9. Important Observations

- Ridge Regression and Linear Regression produced very similar results.
- Random Forest performed better than Decision Tree.
- Gradient Boosting significantly outperformed the other evaluated models.
- Cross-validation helped evaluate model consistency across different training and validation folds.

## 10. Limitations

- The dataset's original price currency and real-world provenance have not been verified.
- The results represent performance on this particular educational dataset and do not guarantee real-world property price accuracy.
- Hyperparameter tuning has not yet been performed.
- The untouched test dataset has not yet been used for final evaluation.

## 11. Conclusion

Five regression algorithms were successfully compared using a leakage-controlled preprocessing pipeline and 5-fold cross-validation.

Gradient Boosting Regressor emerged as the best-performing model, achieving a mean MAE of 1,246,037.64 and an R² score of 0.967445.

Therefore, Gradient Boosting was selected as the primary candidate for the next stage: hyperparameter tuning and model optimization.

**Status:** Initial Model Comparison Completed.