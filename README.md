# Credit card fraud detection

**[Launch the live Streamlit demo →](https://muhammad-asifkhan.github.io/credit-card-fraud-detection/)**

The demo runs in your browser using stlite. The first visit downloads the Python runtime and model, which may take a minute. Choose sample #51 to try a known fraud case, then adjust the threshold or transaction features to see how the decision changes.

[Executed notebook](Fraud_Detection.ipynb) · [Run the dashboard](#run-the-dashboard) · [Presentation](Fraud_Detection.pptx) · [Study guide](Fraud_Study_Guide.pdf) · [Code walkthrough](Notebook_Walkthrough.pdf)

How many fraudulent payments can a review team catch with a limited number of alerts? This project compares five model configurations on 284,807 anonymized transactions and uses a Streamlit dashboard to explore that decision one payment at a time.

**LightGBM with SMOTE achieved 0.8699 average precision.** At the threshold selected on validation data, it flagged 87 of 56,962 test payments. Reviewers would have found **81 of the 98 frauds** and investigated **6 false alerts**.

## Model performance

Only 492 transactions (0.173%) were fraudulent. Labeling every payment legitimate would yield 99.83% accuracy while missing every fraud. Average precision (AP) measures how well a model ranks frauds across decision thresholds.

| Model | AP | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| **LightGBM + SMOTE** | **0.8699** | **0.9751** | **0.8218** | 0.8469 | **0.8342** |
| Logistic regression + SMOTE | 0.7432 | 0.9687 | 0.2047 | 0.8878 | 0.3327 |
| Logistic regression, weighted | 0.7175 | 0.9720 | 0.0609 | **0.9184** | 0.1142 |
| Isolation Forest | 0.1717 | 0.9539 | 0.2913 | 0.3061 | 0.2985 |
| LightGBM, weighted | 0.0662 | 0.9021 | 0.0758 | 0.8265 | 0.1389 |

The [test results CSV](outputs/model_comparison.csv) labels AP as PR-AUC. The code uses `average_precision_score`. Precision, recall and F1 use a 0.50 classifier cutoff. Isolation Forest flags negative decision function values.

![Precision–recall curves for all five models. LightGBM with SMOTE has the highest average precision.](outputs/03_pr_curves_comparison.png)

## What changes when the cutoff rises?

The validation search maximized F1 at **0.79**. Moving from 0.50 to 0.79 reduced the review queue by 14 payments. Twelve were false alerts and two were actual frauds.

| Test cutoff | Alerts | Fraud caught | Missed fraud | False alerts | Precision | Recall | F1 | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 101 | 83 | 15 | 18 | 82.18% | 84.69% | 0.8342 | $1,836 |
| 0.79 | 87 | 81 | 17 | 6 | 93.10% | 82.65% | 0.8757 | $2,052 |

| Validation threshold search | Test outcomes at 0.79 |
|:---:|:---:|
| ![Validation precision, recall and F1 by cutoff](outputs/04_threshold_tuning.png) | ![Confusion matrix with 56,858 true negatives, 6 false alerts, 17 misses and 81 true positives](outputs/confusion_matrix.png) |

The [cost scenario](outputs/06_business_cost_summary.txt) assumes $120 per missed fraud and $2 per false alert. The higher cutoff saved $24 in reviews but added $240 in missed fraud, **increasing estimated cost by $216**. Issuing no alerts would cost $11,760 under these assumptions. A team optimizing for cost could select a cutoff using validation costs and assess it on fresh data.

## How the experiment works

1. **Split the data.** A stratified 80/20 split with seed 42 reserves 56,962 payments for testing. A second split sets aside 45,569 training rows for validation.
2. **Prepare the features.** Fit RobustScaler on training values of `Time` and `Amount`. Keep the 28 anonymized components unchanged. SMOTE creates synthetic minority examples only during fitting.
3. **Select the model.** Compare weighted and oversampled LightGBM by validation AP. Use the winning variant’s validation scores to search 91 thresholds from 0.05 through 0.95.
4. **Evaluate.** Refit on all 227,845 training rows. Compare against two logistic regressions and an unsupervised Isolation Forest on the same test set.

<details>
<summary>Explore class balance, transaction distributions and feature scaling</summary>

![Transaction counts for legitimate and fraudulent payments](outputs/01_class_imbalance.png)

![Amount and elapsed hour distributions by class](outputs/02_amount_time_dist.png)

Time measures seconds since the first recorded payment. The hour chart wraps elapsed time every 24 hours. The original clock time is unknown.

![Box plots of Time and Amount before and after robust scaling](outputs/scaling.png)

</details>

## Explaining predictions

SHAP summarizes how each feature moved the raw model score across 1,500 test payments. Each dot represents one payment. Points to the right raised the score. High V4 and low V14 values often pushed predictions toward fraud. The anonymized components limit real-world interpretation.

![SHAP summary with V4 and V14 ranked highest by mean absolute contribution](outputs/05_shap_summary.png)

## Run the dashboard

For the hosted version, [open the live demo](https://muhammad-asifkhan.github.io/credit-card-fraud-detection/). GitHub Pages serves the files in `docs/`. After retraining, run `python build_demo.py` in the project environment to rebuild the browser version and check its predictions against the saved classifier before publishing.

The repository includes the fitted classifier, scaler and 75 anonymized examples. The full dataset is only needed for retraining. Run these commands in PowerShell from a directory where you want to clone the project.

```powershell
git clone https://github.com/muhammad-asifkhan/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Choose a transaction and move the threshold to see when the alert changes. Edit Amount or a component to see the model recalculate its score. The original label applies only to the unedited payment. The charts show the saved experiment.

## Reproduce the results

Download the [ULB Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and extract `creditcard.csv` into `data/`. With Kaggle authentication configured, you can use the CLI instead.

```powershell
.venv\Scripts\kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
```

Run the scripts in order, or open [Fraud_Detection.ipynb](Fraud_Detection.ipynb) with the project’s Python kernel for the full walkthrough and scaling plot. Retraining replaces the saved artifacts.

```powershell
.venv\Scripts\python src/01_eda.py
.venv\Scripts\python src/02_train.py
.venv\Scripts\python src/03_evaluate.py
```

## Limitations

- The demo deliberately contains 25 frauds among 75 samples. Use the held-out test results to judge performance.
- Oversampling and class weights can affect probability calibration. Treat the dashboard score as a ranking signal.
- The random split can place similar payments on both sides. A time-ordered evaluation would better measure future performance.
- Costs are illustrative. A deployment study would need observed losses, review capacity and fresh validation data.
