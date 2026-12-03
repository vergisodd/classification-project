# Heart Disease Classification App

Machine Learning Classification Application deployed using Streamlit Community Cloud.

**BDA700 Health Analytics, Project Milestone 2**
Group members: Harleen Kaur, Mahdi Rasoulitilehnoei

**Live app:** https://bda700-heart-disease-classifier.streamlit.app

**GitHub repository:** https://github.com/vergisodd/classification-project

The app predicts whether a patient has heart disease from 13 clinical measurements. It uses a logistic regression model trained on the UCI Heart Disease dataset (Cleveland cohort). The user fills in a form, presses **Predict**, and gets:

- the prediction and the estimated probability of heart disease
- a chart showing which inputs raised or lowered the estimate
- warnings when the estimate is close to the threshold or an input is outside the training range

Two more tabs show the model's performance on unseen patients and explain the data and pipeline.

## Run locally

```
pip install -r requirements.txt
streamlit run classification_app.py
```

To retrain the model and regenerate `classification_model.joblib` and `model_metrics.json`:

```
python train_model.py
```

## Repository structure

```
classification-project/
│
├── classification_app.py        Streamlit app (Part B)
├── classification_model.joblib  Trained pipeline: preprocessing + logistic regression
├── requirements.txt             Packages for Streamlit Community Cloud (Part C)
├── README.md                    This file (Part D)
├── train_model.py               Part A as a script: load, split, pipeline, train, evaluate, save
├── model_training.ipynb         Part A as a notebook, with outputs and charts
├── model_metrics.json           Test-set metrics and model comparison shown in the app
├── heart_cleveland.csv          Local copy of the UCI Cleveland data (303 patients)
└── .streamlit/
    └── config.toml              App theme
```

## Dataset

- UCI Machine Learning Repository, Heart Disease dataset, Cleveland Clinic cohort: 303 patients, 13 inputs
- Target: `num` 0 = no heart disease, `num` 1 to 4 = heart disease (164 vs 139 patients)
- Missing values: `ca` (4 patients) and `thal` (2 patients), imputed inside the pipeline
- Source: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

## Model

| Step | Details |
|---|---|
| Split | Stratified 80/20 train/test split (242 / 61 patients), random_state 42 |
| Numeric inputs (age, trestbps, chol, thalach, oldpeak, ca) | Median imputation, standardization |
| Yes/no inputs (sex, fbs, exang) | Most frequent imputation |
| Categorical inputs (cp, restecg, slope, thal) | Most frequent imputation, one-hot encoding |
| Model selection | 5 classifiers compared with 5-fold cross-validated ROC AUC on the training set |
| Chosen model | Logistic regression, C = 0.3 (tuned by cross-validation) |

Cross-validated comparison (training set):

| Model | ROC AUC | Accuracy | Sensitivity |
|---|---|---|---|
| Logistic regression | 0.907 | 0.839 | 0.766 |
| Random forest | 0.893 | 0.814 | 0.765 |
| Support vector machine | 0.886 | 0.835 | 0.783 |
| k-nearest neighbours | 0.882 | 0.810 | 0.721 |
| Gradient boosting | 0.854 | 0.802 | 0.784 |

Held-out test set (61 patients, threshold 0.5), with 95% bootstrap confidence intervals:

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 88.5% | 80.3% to 95.1% |
| ROC AUC | 0.959 | 0.899 to 0.998 |
| Sensitivity (recall) | 92.9% | 81.5% to 100% |
| Specificity | 84.8% | 71.4% to 96.3% |
| Precision | 83.9% | 70.0% to 95.8% |
| F1 score | 0.881 | 0.778 to 0.957 |
| Brier score | 0.084 | lower is better; 0.25 = always guessing 50% |

Confusion matrix: 26 of 28 heart disease patients caught, 28 of 33 patients without heart disease correctly cleared.

The test set is small, so the intervals are wide. The cross-validated AUC on the training set (0.909) is the more conservative estimate for new patients.

## Limitations

- 303 patients from one clinic, collected in the 1980s from patients referred for angiography.
- About two thirds of the patients are men, so the model has less information about women.
- No data on medication, fitness or other conditions, which also affect these measurements. The model's explanations show associations, not causes.
- Not validated on other hospitals or on today's patients.

## Deploy on Streamlit Community Cloud

1. Upload all files above to a public GitHub repository (Add file, Upload files, Commit changes).
2. Go to https://share.streamlit.io and select **Create app**.
3. Fill in: Repository = your GitHub repository, Branch = `main`, Main file path = `classification_app.py`.
4. Select **Deploy**.

## Disclaimer

For learning purposes only. The model was trained on a small 1980s dataset from one clinic and is not a medical device or medical advice.
