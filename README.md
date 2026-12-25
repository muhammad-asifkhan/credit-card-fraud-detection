# Credit card fraud detection

Run these PowerShell commands from the project directory. Skip setup and download if the environment and CSV are already present.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
```

If Kaggle asks for credentials, configure your account locally or extract [creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into data manually.

```powershell
.venv\Scripts\python src/01_eda.py
.venv\Scripts\python src/02_train.py
.venv\Scripts\python src/03_evaluate.py
.venv\Scripts\python -m streamlit run app.py
```

## Reading the experiment

The stratified 80/20 split uses seed 42. An inner stratified split reserves 20% of training for LightGBM selection by average precision and threshold tuning by maximum F1. Each fit learns its own Time and Amount scaling from training rows only. SMOTE runs inside training pipelines. Final fits use all outer training rows.

The comparison uses average precision for PR-AUC, a 0.5 classifier cutoff and negative decision function above zero for Isolation Forest. The confusion matrix and cost report use the selected validation cutoff. Each miss costs $120 and each false alert costs $2. Savings compare with missing every fraud. Maximizing F1 may differ from minimizing cost.

Time measures seconds from the first transaction. Clock hour is unavailable. SHAP shows contributions to raw model scores for 1,500 test rows. The demo deliberately overrepresents fraud and uses unscaled samples. Weighting and oversampling can distort probability estimates. Use this for teaching only. A random split does not measure performance on future transactions.

## Included materials

Open [the executed notebook](Fraud_Detection.ipynb), [slides](Fraud_Detection.pptx), [study guide](Fraud_Study_Guide.pdf) or [line-by-line walkthrough](Notebook_Walkthrough.pdf).

The repository includes the fitted model, scaler, 75 anonymized demo samples and evaluation figures. After installing dependencies you can run the dashboard directly with `.venv\Scripts\python -m streamlit run app.py`. For retraining, download the original dataset as above. Run the training script before standalone evaluation to regenerate intermediate scores and SHAP inputs.
