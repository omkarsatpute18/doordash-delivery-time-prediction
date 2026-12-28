# DoorDash Delivery Time Prediction

An end-to-end machine learning project that estimates food delivery times from order, restaurant, route, courier, weather, and temporal information. The project compares regression models against a mean-based baseline, evaluates robustness, explains influential predictors, and generates predictions for 2,000 held-out orders.

> **Key result:** The selected HistGradientBoosting model reduced development-validation MAE from **7.6308 to 3.1677 minutes**, a **58.49% improvement** over the mean baseline. All **60 automated tests passed**, and predictions were generated for all **2,000 test orders**.

This is an independent educational machine learning project based on the supplied DoorDash-style delivery prediction challenge, not a claim about DoorDash's production systems or actual commercial performance.

---

## Project Overview

| Item | Details |
|---|---|
| Problem Type | Supervised Regression |
| Target Variable | `delivery_minutes` |
| Training Dataset | 8,000 labeled orders |
| Test Dataset | 2,000 unlabeled orders |
| Order Period | March–August 2025 |
| Primary Evaluation Metric | Mean Absolute Error (MAE) |
| Selected Model | HistGradientBoostingRegressor |
| Selected Feature Configuration | All engineered features without restaurant ID |
| Validation MAE | 3.1677 minutes |
| Baseline Improvement | 58.49% |
| Automated Tests | 60 passed |
| Final Deliverable | [predictions.csv](predictions.csv) |

---

## 1. Business Problem

Customers receive an estimated delivery time when they place an order. A single average delivery time cannot account for differences in route distance, food preparation, courier transportation, weather, or peak-hour demand.

The objective is to develop a data-driven ETA estimator that:

- Improves prediction accuracy compared with an average-based baseline.
- Uses order-level information assumed to be available when the estimate is generated.
- Identifies the factors associated with longer delivery times.
- Evaluates performance honestly, including rare and unusually delayed deliveries.
- Produces predictions for every held-out test order.

The model is intended to support ETA estimation. Actual improvements in customer satisfaction, refunds, or operational efficiency would require separate real-world evaluation.

---

## 2. Dataset

The supplied challenge contains two CSV files:

| File | Rows | Columns | Description |
|---|---:|---:|---|
| `deliveries_train.csv` | 8,000 | 13 | Labeled historical delivery orders |
| `deliveries_test.csv` | 2,000 | 12 | Held-out orders without actual delivery time |

### Data Dictionary

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `order_placed_at` | Local date and time of order placement |
| `restaurant_id` | Restaurant identifier |
| `cuisine` | Restaurant cuisine category |
| `restaurant_avg_prep_minutes` | Historical average restaurant preparation time |
| `city_zone` | Restaurant's city zone |
| `distance_km` | Route distance from restaurant to customer |
| `items_count` | Number of items in the order |
| `order_subtotal` | Food subtotal in USD, before fees |
| `courier_vehicle` | Assigned courier's mode of transportation |
| `courier_trips_completed` | Courier's previous completed deliveries |
| `weather` | Weather at order placement |
| `delivery_minutes` | Actual delivery duration; target available only in training |

The dataset contains 160 distinct restaurants. Order IDs are unique within each dataset and do not overlap between training and testing.

### Data Availability Assumption

The challenge provides courier vehicle and previous completed trips as predictors. The selected model assumes that these details are known when the ETA is generated.

If a courier has not yet been assigned, these inputs are unavailable at order placement. The no-courier ablation model provides an alternative configuration for that situation.

Raw datasets are not included in the public repository unless redistribution permission is established. Obtain the original CSV files from the challenge and place them in `data/raw/`.

---

## 3. Project Architecture

The implementation uses modular Python scripts and Scikit-learn pipelines to ensure reproducibility and consistent model inference.

```mermaid
flowchart TD
    A[Training Dataset] --> B[Data Validation]
    B --> C[Exploratory Data Analysis]
    B --> D[Development Split]
    D --> E[Feature Engineering]
    E --> F[Train-Only Preprocessing]
    F --> G[Baseline and Regression Models]
    G --> H[Five-Fold Cross-Validation]
    H --> I[Feature Ablation and Optimization]
    I --> J[Selected Development Model]
    J --> K[Explainability and Error Analysis]
    I --> L[Final Training on 8000 Orders]
    M[Test Dataset] --> N[Test Data Validation]
    N --> O[Generate Predictions]
    L --> O
    O --> P[predictions.csv]
```

Every fitted candidate consists of feature transformations, preprocessing, and a regression estimator in a single pipeline. Development model selection and final model training are deliberately separated.

---

## 4. Exploratory Data Analysis

### Target Distribution

| Statistic | Delivery Time |
|---|---:|
| Minimum | 8 minutes |
| Mean | 32.05 minutes |
| Median | 31 minutes |
| First Quartile | 25 minutes |
| Third Quartile | 37 minutes |
| 95th Percentile | 49 minutes |
| 99th Percentile | 62 minutes |
| Maximum | 139 minutes |

The target distribution is right-skewed, with a small number of unusually long deliveries.

The upper IQR boundary is 55 minutes, with 146 training orders above this boundary.

A total of 88 deliveries exceeded 60 minutes, including 37 above 90 minutes.

![Delivery Time Distribution](reports/figures/target_distribution.png)

### Missing Value Analysis

| Feature | Training Missing | Test Missing |
|---|---:|---:|
| Courier Trips Completed | 329 (4.11%) | 75 (3.75%) |
| Weather | 228 (2.85%) | 51 (2.55%) |
| Other Features | 0 | 0 |

There are no missing training targets or duplicate records.

![Missing Values](reports/figures/missing_values.png)

### Numerical Feature Relationships

| Feature | Pearson Correlation with Delivery Time |
|---|---:|
| Distance | 0.531 |
| Historical Preparation Time | 0.406 |
| Items Count | 0.124 |
| Order Subtotal | 0.109 |
| Courier Experience | -0.037 |

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

### Key Exploratory Findings

- Route distance shows the strongest observed numerical relationship with delivery time.
- Historical restaurant preparation time is another important predictor.
- Orders within 2 km average 25.85 minutes.
- Orders over 8 km average 46.86 minutes.
- Orders during heavy rain average 36.89 minutes, compared with 31.42 minutes during clear weather.
- Lunch and dinner periods show higher average delivery times.
- Weekend orders are slightly slower on average than weekday orders.

These observations represent exploratory associations rather than causal relationships.

---

## 5. Data Validation and Preprocessing

### Automated Data Validation

The data validation module checks:

- Expected dataset schema and dimensions.
- Required column availability.
- Duplicate records and order IDs.
- Training and testing order ID overlap.
- Missing values.
- Numerical constraints.
- Valid order timestamps.
- Valid courier vehicle categories.
- Target availability.

### Missing Value Handling

**Numerical Features**

Median imputation is used, with missing-value indicators where missing values occur during fitting.

Median imputation is preferred because courier experience has a strongly skewed distribution.

**Categorical Features**

Missing categorical values are represented by an `Unknown` category.

All records are retained instead of removing orders with missing information.

### Extreme Delivery Time Handling

Valid extreme delivery times are retained.

Automatically removing unusually long deliveries would hide the operational delays that this project aims to investigate.

The selected boosting model uses absolute-error loss, and performance is evaluated against the original, unmodified delivery durations.

### Encoding and Scaling

- StandardScaler for numerical features.
- Consistent categorical data types.
- OneHotEncoder for categorical features.
- Unknown category handling using `handle_unknown="ignore"`.
- Dense numerical output for HistGradientBoosting compatibility.

### Data Leakage Prevention

- Order IDs are excluded from model inputs.
- The target variable is kept separate from predictors.
- Raw timestamps are transformed into temporal features.
- Imputation statistics are learned from training partitions only.
- Encoders and scalers are fitted inside the training folds.
- Validation and test records are transformed using already-fitted pipelines.
- Test labels are not used or available during model development.

---

## 6. Feature Engineering

The deterministic feature engineering module derives the following features:

| Feature | Description |
|---|---|
| `hour` | Local hour of order placement |
| `day_of_week` | Day of week, Monday = 0 |
| `month` | Month of order placement |
| `is_weekend` | Saturday or Sunday indicator |
| `is_lunch_rush` | Orders placed from 11:00 to before 14:00 |
| `is_dinner_rush` | Orders placed from 18:00 to before 21:00 |
| `subtotal_per_item` | Order subtotal divided by number of items |
| `courier_experience_log` | Natural logarithm of one plus courier's previous deliveries |
| `distance_bike` | Distance multiplied by bike indicator |
| `distance_scooter` | Distance multiplied by scooter indicator |
| `distance_car` | Distance multiplied by car indicator |
| `distance_rain` | Distance multiplied by rain/heavy-rain indicator |

Missing weather produces no confirmed-rain interaction; its unknown status remains represented in the separate weather category.

### Feature Engineering Pipeline

The initial all-engineered configuration contains:

- 13 numerical features.
- 8 categorical features.
- 21 selected and engineered features.
- 222 numerical columns after fitting the preprocessing pipeline on the development split.

The final feature configuration removes restaurant ID to reduce reliance on individual restaurant identities.

No target-derived or future-order features are used in the model.

---

## 7. Validation Strategy and Baseline

### Development Split

An 80:20 split with random seed 42 separates the labeled dataset into:

| Partition | Orders |
|---|---:|
| Development Training | 6,400 |
| Development Validation | 1,600 |
| Separate Held-Out Test Dataset | 2,000 |

### Cross-Validation

Shuffled five-fold cross-validation is performed within the 6,400-order development training partition.

Models are compared and selected using mean cross-validation MAE.

Each cross-validation fold independently fits the complete feature engineering, preprocessing, and regression pipeline.

The 2,000 unlabeled test orders are reserved for final prediction generation.

### Baseline Model

The baseline is implemented using:

```python
DummyRegressor(strategy="mean")
```

It predicts the average delivery time learned from the relevant training partition.

### Evaluation Metric

The primary evaluation metric is Mean Absolute Error (MAE), measured in minutes.

```text
MAE = mean(abs(actual_minutes - predicted_minutes))

Improvement (%) =
100 × (baseline_MAE - model_MAE) / baseline_MAE
```

Additional evaluation metrics include:

- Root Mean Squared Error (RMSE).
- R² score.
- Cross-validation standard deviation.
- Percentage improvement over the mean baseline.

The challenge requires at least 30% improvement over the baseline. On the development-validation split, this corresponds to a target MAE of 5.3416 minutes or lower.

---

## 8. Model Comparison

The following results were obtained during the initial model comparison using the all-engineered feature pipeline.

| Model | Mean CV MAE | Validation MAE | Validation RMSE | Validation R² | Validation Improvement |
|---|---:|---:|---:|---:|---:|
| Mean Baseline | 7.8422 | 7.6308 | 10.6122 | -0.0015 | — |
| Ridge Regression | 3.4555 | 3.2919 | 6.7071 | 0.6000 | 56.86% |
| Gradient Boosting | 3.3827 | 3.2313 | 6.7096 | 0.5997 | 57.65% |
| **HistGradientBoosting** | **3.3502** | **3.1785** | **6.6344** | **0.6086** | **58.35%** |

HistGradientBoostingRegressor was selected for additional feature ablation and optimization because it achieved the lowest mean cross-validation MAE among the initial candidate models.

---

## 9. Feature Ablation and Hyperparameter Optimization

Six feature configurations were evaluated using the same development cross-validation strategy.

### Feature Ablation Results

| Feature Configuration | Mean CV MAE (Minutes) |
|---|---:|
| Raw Features | 3.6887 |
| Operational Features | 3.6998 |
| Operational + Temporal Features | 3.3627 |
| All Engineered Features | 3.3502 |
| **Without Restaurant ID** | **3.3439** |
| Without Courier Information | 3.9006 |

### Ablation Findings

- Time-based features provided a meaningful reduction in MAE relative to the operational-only configuration.
- Removing restaurant ID produced a small improvement while reducing dependence on individual restaurant identities.
- This marginal improvement is not evidence of statistical significance.
- Courier-related information improved performance in this experiment.
- The no-courier configuration remains useful when courier information is unavailable at prediction time.

### Hyperparameter Optimization

RandomizedSearchCV was used to evaluate 12 hyperparameter configurations with five-fold cross-validation.

| Configuration | Mean CV MAE |
|---|---:|
| Original Selected Configuration | **3.3439** |
| Best Hyperparameter Search Result | 3.3544 |

The tuned configuration did not outperform the existing model.

Therefore, the original configuration was retained instead of adopting unnecessary model complexity.

### Selected Model Configuration

```python
HistGradientBoostingRegressor(
    loss="absolute_error",
    max_iter=180,
    learning_rate=0.08,
    max_leaf_nodes=15,
    random_state=42,
)
```

All unspecified parameters retain their Scikit-learn defaults.

---

## 10. Selected Model Performance

| Metric | Result |
|---|---:|
| Baseline Mean CV MAE | 7.8422 minutes |
| Selected Mean CV MAE | 3.3439 minutes |
| Baseline Development Validation MAE | 7.6308 minutes |
| Selected Development Validation MAE | **3.1677 minutes** |
| Development Validation Improvement | **58.49%** |

The result exceeds the challenge's 30% improvement threshold on the labeled development-validation partition.

### Chronological Robustness Testing

The selected model configuration was also refitted on earlier orders and evaluated on August orders.

| Metric | Result |
|---|---:|
| March–July Training Orders | 6,639 |
| August Validation Orders | 1,361 |
| Mean Baseline MAE | 7.5059 minutes |
| Model MAE | **2.8745 minutes** |
| Improvement | **61.70%** |

This is a retrospective robustness check rather than a fully independent temporal test.

Although the model was fitted only on earlier orders, the configuration was previously selected using random cross-validation over the overall March–August period.

The random development-validation partition was also previously explored during model development.

Neither result should be presented as an untouched external or hidden-test score.

---

## 11. Model Explainability

Permutation importance is calculated on the 1,600-order development-validation partition using the complete fitted pipeline and original raw predictors.

A positive importance value indicates the increase in MAE when a feature is randomly shuffled.

### Feature Importance Results

| Original Input Feature | Mean Increase in MAE (Minutes) |
|---|---:|
| Route Distance | 4.9980 |
| Historical Restaurant Preparation Time | 3.3794 |
| Courier Vehicle | 0.8912 |
| Order Placement Time | 0.5923 |
| Weather | 0.3867 |
| Items Count | 0.2112 |
| Courier Experience | 0.0887 |
| City Zone | 0.0363 |
| Order Subtotal | 0.0288 |
| Cuisine | 0.0046 |
| Restaurant ID | 0.0000 |

![Permutation Feature Importance](reports/figures/feature_importance.png)

Distance and historical preparation time are the dominant predictive factors.

Restaurant ID has zero measured importance because it was excluded from the selected model.

Permutation importance measures predictive reliance rather than causal effects. Correlated predictors and unrealistic combinations created through shuffling can influence the results.

### Model Sensitivity Analysis

To investigate the direction of model behaviour, individual raw features are varied across the validation inputs while the remaining features are held fixed.

| Scenario | Mean Predicted Delivery Time |
|---|---:|
| Distance = 1 km | 23.32 minutes |
| Distance = 3 km | 29.55 minutes |
| Distance = 5 km | 36.79 minutes |
| Distance = 8 km | 42.72 minutes |
| Distance = 10 km | 48.21 minutes |
| Preparation Time = 8 minutes | 24.20 minutes |
| Preparation Time = 20 minutes | 38.24 minutes |
| Clear Weather | 30.72 minutes |
| Heavy Rain | 35.34 minutes |

![Model Sensitivity Analysis](reports/figures/model_sensitivity.png)

These results show that the model generally predicts longer deliveries for greater distances, longer preparation times, and adverse weather.

They describe predictive behaviour rather than guaranteed real-world outcomes of changing individual factors.

---

## 12. Error Analysis

Overall MAE is useful but does not fully describe model performance across different delivery scenarios.

### Actual vs Predicted Delivery Time

![Actual vs Predicted](reports/figures/actual_vs_predicted.png)

### Residual Distribution

Residual is defined as:

```text
Residual = Actual Delivery Time - Predicted Delivery Time
```

- Positive residual: The model underestimates delivery time.
- Negative residual: The model overestimates delivery time.
- Absolute error: Magnitude of the prediction error.

![Residual Distribution](reports/figures/residual_distribution.png)

### Error by Actual Delivery Duration

| Actual Delivery Duration | Validation Orders | MAE | Mean Residual |
|---|---:|---:|---:|
| Up to 30 minutes | 786 | 2.7306 | -1.1335 |
| 31–45 minutes | 691 | 2.5922 | 0.7180 |
| 46–60 minutes | 109 | 3.8073 | 3.1100 |
| Above 60 minutes | 14 | 51.1257 | 51.1257 |

![Error by Delivery Duration](reports/figures/error_by_duration.png)

### Error by Delivery Distance

![Error by Distance](reports/figures/error_by_distance.png)

### Error by Weather Condition

![Error by Weather](reports/figures/error_by_weather.png)

### Largest Model Errors

The model performs well for ordinary deliveries but has difficulty recognizing unusually delayed orders.

For the 14 validation orders lasting more than 60 minutes:

- Average actual delivery duration: 87.14 minutes.
- Average predicted delivery duration: 36.02 minutes.
- Mean absolute error: 51.13 minutes.

The largest individual validation error was approximately 106.03 minutes.

Although the long-duration segment accounts for only 0.875% of validation orders, it contributes approximately 14% of the total absolute error.

Potential explanations include:

- Missing real-time traffic information.
- Restaurant order queue length.
- Courier arrival delays.
- Courier assignment changes.
- Unexpected operational disruptions.

The supplied dataset does not establish which of these events occurred.

Per-order error records are retained locally rather than committed to the public repository. Aggregate error analyses and visualizations are available in the `reports/` directory.

---

## 13. Business Recommendations

Based on the exploratory analysis and model explainability results:

### Prioritize Route Distance and Preparation Time

Distance and historical restaurant preparation time should be prioritized when building ETA estimation systems because they provide the strongest predictive signal in this dataset.

### Incorporate Temporal Patterns

Lunch hours, dinner hours, and weekends should be considered when estimating delivery duration.

### Account for Weather Conditions

Adverse weather is associated with longer predicted delivery times. Incorporating weather information supports more context-aware ETA estimates.

### Investigate Real-Time Operational Features

Future datasets could incorporate:

- Live traffic congestion.
- Restaurant queue length.
- Courier availability.
- Courier arrival time.
- Order assignment status.
- Real-time route information.

### Consider Uncertainty-Aware Predictions

The underestimation of unusually delayed deliveries suggests evaluating calibrated prediction intervals or quantile-based ETA estimates instead of relying exclusively on a single point prediction.

### Monitor Model Performance

Track overall MAE, prediction bias, and extreme-delay errors separately across distance, weather, vehicle type, and other operational segments.

---

## 14. Limitations

The project has the following limitations:

1. Assigned courier information may not be available at the earliest order-placement ETA. The selected configuration assumes these inputs are available.
2. Extreme delivery delays are difficult to predict using the supplied features.
3. The dataset covers only six months and may not generalize to other cities, time periods, or operating conditions.
4. Feature importance and sensitivity analysis do not establish causal relationships.
5. The development-validation and chronological robustness experiments are not completely independent of model development.
6. Real-time traffic, restaurant workload, and courier assignment delays are not available in the supplied dataset.
7. Hidden test labels are unavailable. Therefore, the final submission's test MAE and grading outcome cannot be verified locally.

---

## 15. Final Prediction Submission

The selected pipeline was cloned and refitted on all 8,000 labeled training orders before generating test predictions.

### Submission Validation Results

| Validation Check | Result |
|---|---|
| Predictions Generated | 2,000 |
| Expected Columns | `order_id`, `predicted_minutes` |
| Missing Predictions | 0 |
| Duplicate Order IDs | 0 |
| Infinite Predictions | 0 |
| Non-Positive Predictions | 0 |
| Minimum Prediction | 12.7507 minutes |
| Maximum Prediction | 63.6490 minutes |
| Mean Prediction | 31.4271 minutes |
| Saved Model Consistency | Passed |

### Prediction File Format

```csv
order_id,predicted_minutes
700002,31.001704
700007,30.066241
700013,52.086939
700029,31.275866
700030,33.230697
```

The values above are rounded for display.

The complete output is available in [predictions.csv](predictions.csv).

Predictions are estimated delivery times rather than actual test delivery durations.

---

## 16. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12.7 | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| JupyterLab | Exploratory data analysis |
| Joblib | Model serialization |
| Pytest | Automated testing |
| Git and GitHub | Version control |

---

## 17. Project Structure

```text
doordash-delivery-time-prediction/
│
├── data/
│   └── raw/
│       ├── deliveries_train.csv
│       └── deliveries_test.csv
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── evaluate.py
│   ├── train.py
│   ├── optimize.py
│   ├── explain.py
│   └── predict.py
│
├── models/
│   ├── development_model.joblib
│   ├── selected_development_model.joblib
│   └── best_model.joblib
│
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── evaluation_metrics.json
│   ├── feature_ablation.csv
│   ├── hyperparameter_search.csv
│   ├── optimization_summary.json
│   ├── feature_importance.csv
│   ├── error_by_segment.csv
│   ├── model_sensitivity.csv
│   ├── explainability_summary.json
│   ├── prediction_summary.json
│   └── local/
│
├── tests/
│   ├── test_data_validation.py
│   ├── test_preprocessing.py
│   ├── test_features.py
│   ├── test_evaluation.py
│   ├── test_optimization.py
│   ├── test_explainability.py
│   └── test_predictions.py
│
├── predictions.csv
├── requirements.txt
├── .gitignore
└── README.md
```

Raw datasets, virtual environments, private row-level analysis files, and generated model binaries are excluded from version control.

The source code, aggregate reports, visualizations, automated tests, and required predictions remain reproducible.

---

## 18. Installation and Usage

### Step 1: Create a Virtual Environment

Open the terminal in the project root.

**Windows PowerShell**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

Python 3.12 is recommended for consistency with the development environment.

### Step 3: Add the Datasets

Download the original challenge datasets and place them in the following directory:

```text
data/raw/
├── deliveries_train.csv
└── deliveries_test.csv
```

### Step 4: Run Exploratory Data Analysis

```bash
jupyter lab
```

Open:

```text
notebooks/01_exploratory_data_analysis.ipynb
```

Select the project's Python environment and execute the notebook cells.

### Step 5: Validate the Datasets

```bash
python -m src.data_validation
```

### Step 6: Verify Preprocessing

```bash
python -m src.preprocessing
```

### Step 7: Execute Feature Engineering

```bash
python -m src.feature_engineering
```

### Step 8: Train Regression Models

```bash
python -m src.train
```

### Step 9: Optimize the Selected Model

```bash
python -m src.optimize
```

The optimization step performs feature ablation and randomized hyperparameter search. Execution time depends on the available CPU resources.

### Step 10: Perform Explainability and Error Analysis

```bash
python -m src.explain
```

### Step 11: Generate Final Test Predictions

```bash
python -m src.predict
```

This generates:

```text
predictions.csv
models/best_model.joblib
reports/prediction_summary.json
```

Execute the modules in the specified order because later stages depend on saved model artifacts from earlier stages.

Model binaries are generated locally by the training scripts. Only load trusted model artifacts.

Small numerical differences may occur across library versions or platforms.

---

## 19. Automated Testing

The project includes automated tests covering the machine learning workflow.

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

### Test Results

| Test Suite | Tests Passed |
|---|---:|
| Data Validation | 10 |
| Preprocessing | 10 |
| Feature Engineering | 10 |
| Evaluation | 7 |
| Optimization | 6 |
| Explainability | 7 |
| Prediction Generation | 10 |
| **Total** | **60** |

Final local test result:

```text
60 passed in 7.11s
```

No warnings were reported in the final test run.

---

## Future Improvements

- Evaluate additional order-placement information when available.
- Implement quantile regression for uncertainty-aware ETA predictions.
- Investigate rare and extreme delivery delays.
- Evaluate the model on completely independent future data.
- Develop monitoring for data drift and prediction error.
- Explore a production configuration that does not depend on assigned courier information.
- Evaluate whether improved ETA accuracy translates into better customer satisfaction through a controlled operational experiment.

---

## Conclusion

This project demonstrates an end-to-end approach to delivery ETA prediction, combining exploratory data analysis, leakage-safe preprocessing, feature engineering, regression model comparison, feature ablation, hyperparameter optimization, temporal robustness testing, explainability, and validated submission generation.

The selected HistGradientBoosting model achieved a **58.49% reduction in development-validation MAE** relative to the mean-based baseline.

The model was subsequently refitted on all 8,000 labeled training orders and generated valid predictions for all 2,000 held-out test orders.

Route distance and historical restaurant preparation time were identified as the strongest predictive factors. The main remaining challenge is accurately identifying rare and extreme delivery delays.

The final result is a reproducible machine learning solution whose performance, assumptions, and limitations are explicitly documented.

---

## Author

**Omkar Satpute**

Electronics and Telecommunication Engineering Student

Interests: Data Science, Machine Learning, Artificial Intelligence, and Generative AI

GitHub: [omkarsatpute18](https://github.com/omkarsatpute18)

---