# 🏡 House Price Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)

A Machine Learning-based web application that predicts house prices using property details and location-related features. The project uses multiple regression algorithms, model evaluation, and hyperparameter tuning to select the best-performing model.

## 📌 Project Overview

The **House Price Prediction** project aims to estimate property prices based on features such as city, locality, property type, BHK, property size, furnishing status, parking availability, nearby facilities, and location ratings.

The project follows a complete Machine Learning workflow, including:

- Dataset inspection and exploratory data analysis
- Data preprocessing and validation
- Feature engineering experiments
- Regression model comparison
- Hyperparameter tuning
- Final model evaluation
- Interactive web application using Streamlit

## ✨ Features

- Predict property prices using user-provided details.
- Select city, locality, and property type.
- Enter property size, BHK, year built, and furnishing status.
- Include parking and nearby facility distances.
- Consider location ratings and amenities scores.
- Validate user inputs before prediction.
- View predicted prices through an interactive Streamlit interface.
- Reset inputs and try different property configurations.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model saving and loading |
| Streamlit | Web application |

## 📂 Project Structure

```text
House-Price-Prediction-Using-ML/
│
├── app/
│   ├── assets/
│   └── streamlit_app.py
│
├── data/
│   └── Indian_House_Price_Dataset.csv
│
├── models/
│   ├── best_gradient_boosting.joblib
│   └── preprocessor.joblib
│
├── notebooks/
│   ├── 01_dataset_inspection.py
│   ├── 02_exploratory_data_analysis.py
│   ├── 03_preprocessing_validation.py
│   ├── 04_engineered_feature_validation.py
│   ├── 05_engineered_feature_cv.py
│   ├── 06_model_comparison.py
│   ├── 07_hyperparameter_tuning.py
│   ├── 08_model_pipeline_validation.py
│   ├── 09_final_model_evaluation.py
│   ├── 10_prediction_analysis.py
│   ├── 11_prediction_function_test.py
│   ├── 12_input_validation_test.py
│   └── 13_edge_case_validation.py
│
├── reports/
│   ├── figures/
│   ├── DATASET_ANALYSIS.md
│   ├── FEATURE_ENGINEERING.md
│   ├── PREPROCESSING.md
│   ├── MODEL_COMPARISON.md
│   ├── HYPERPARAMETER_TUNING.md
│   ├── FINAL_MODEL_EVALUATION.md
│   └── DEPLOYMENT_PREPARATION.md
│
├── screenshots/
│   ├── home.png
│   ├── prediction.png
│   └── property_summary.png
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   └── prediction.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 📊 Dataset Information

The project uses `Indian_House_Price_Dataset.csv`.

- **Total records:** 5,000
- **Input features:** 13
- **Target variable:** `Price`
- **Training samples:** 3,500 (70%)
- **Testing samples:** 1,500 (30%)
- **Random state:** 42

### Input Features

The model uses the following 13 features:

1. City
2. Locality
3. Property_Type
4. BHK
5. Size_sqft
6. Year_Built
7. Furnishing_Status
8. Parking
9. Metro_Distance_km
10. School_Distance_km
11. Hospital_Distance_km
12. Location_Rating
13. Amenities_Score

`Property_ID` and `Property_Age` are excluded from model inputs.

**Note:** The original currency and real-world provenance of the dataset have not been independently verified. Therefore, evaluation results are reported in dataset units.

## 🔍 Machine Learning Workflow

### 1. Data Inspection and Exploratory Data Analysis

- Examined dataset structure and data types.
- Analysed numerical and categorical features.
- Studied price distributions and relationships.
- Generated visualizations to understand the dataset.

### 2. Data Preprocessing

The preprocessing pipeline includes:

- Median imputation for numerical features.
- Standard scaling for numerical features.
- Most-frequent-value imputation for categorical features.
- One-Hot Encoding for categorical features.
- Handling previously unseen categories.

Preprocessing is fitted within cross-validation folds to help prevent data leakage.

### 3. Model Comparison

Five regression algorithms were evaluated using 5-fold cross-validation:

- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

**Gradient Boosting Regressor** achieved the best overall cross-validation performance and was selected for hyperparameter tuning.

### 4. Hyperparameter Tuning

GridSearchCV with 5-fold cross-validation was used to optimize the Gradient Boosting model.

Best hyperparameters:

| Parameter | Value |
|---|---:|
| n_estimators | 300 |
| learning_rate | 0.1 |
| max_depth | 3 |
| min_samples_split | 5 |
| min_samples_leaf | 1 |

### 5. Final Model

The tuned Gradient Boosting pipeline was saved as:

`models/best_gradient_boosting.joblib`

The saved pipeline contains the fitted preprocessing steps and the trained regression model.

## 📈 Model Performance

The final model was evaluated on 1,500 previously unseen test samples.

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1,164,382.68 |
| Root Mean Squared Error (RMSE) | 1,540,305.31 |
| R² Score | 0.971890 |

## 🖥️ Application Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Prediction Result

![Prediction Result](screenshots/prediction.png)

### Property Summary

![Property Summary](screenshots/property_summary.png)

### Understanding the Results

- **MAE:** Measures the average absolute difference between actual and predicted prices.
- **RMSE:** Gives greater weight to larger prediction errors.
- **R² Score:** Indicates how much variation in the target variable is explained by the model.

The model achieved an R² score of approximately 97.19% on the test dataset.

### Evaluation Visualizations

The following visualizations are available in `reports/figures/`:

- Actual vs Predicted
- Residual Distribution
- Residuals vs Predicted
- Price Distribution
- Size vs Price
- Correlation Heatmap

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip
- Git (required for cloning the repository)

Alternatively, you can download the repository as a ZIP file from GitHub.

### Step 1: Clone the Repository

```bash
git clone https://github.com/shadab-a43/House-Price-Prediction-Using-ML.git
```

### Step 2: Navigate to the Project Folder

```bash
cd House-Price-Prediction-Using-ML
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Install Dependencies

**Windows PowerShell:**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 5: Run the Application

**Windows PowerShell:**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The application will open in your browser. If it does not open automatically, visit:

```text
http://localhost:8501
```

### Note

- The virtual environment keeps project dependencies separate from other Python projects.
- No manual virtual environment activation is required with the commands above.
- Make sure Python is installed before following these steps.

## 💻 How to Use

1. Launch the Streamlit application.
2. Enter the property location and details.
3. Provide property size, BHK, furnishing, and parking information.
4. Enter nearby facility distances and location ratings.
5. Submit the details to generate a price prediction.
6. Review the predicted result.
7. Try different inputs to compare predictions.

## ⚠️ Limitations

- Model performance is based on the available dataset and its train-test split.
- The dataset's original currency and real-world provenance are unverified.
- Strong test performance does not guarantee equivalent performance on real-world properties.
- Predictions outside the training data distribution may be unreliable.
- Independent validation using verified real-world housing data is required before practical use.

This project is intended for educational and demonstration purposes and should not be treated as a professional property valuation.

## 🔮 Future Improvements

- Validate the model using additional verified real-world datasets.
- Explore additional regression algorithms.
- Improve prediction reliability for unseen locations.
- Deploy the application on a cloud platform.
- Add more interactive visualizations and prediction insights.

## 👨‍💻 Author

**Shadab**

B.Tech – Computer Science and Engineering (AI/ML)

- GitHub: [shadab-a43](https://github.com/shadab-a43)
- LinkedIn: [in/shadab606681](https://www.linkedin.com/in/shadab606681/)

## 📄 License

No license has been specified for this project.  
All rights are reserved by the author.

---

**Built with Python, Machine Learning, and Streamlit.**