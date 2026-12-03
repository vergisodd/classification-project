# Heart Disease Risk Classifier

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bda700-heart-disease-classifier.streamlit.app)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit 1.68](https://img.shields.io/badge/streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)

A machine learning web app that estimates a patient's probability of heart disease from 13 clinical measurements. It was built for **BDA700 Health Analytics, Project Milestone 2** and is deployed on Streamlit Community Cloud.

- **Live app:** https://bda700-heart-disease-classifier.streamlit.app
- **Authors:** Harleen Kaur, Mahdi Rasoulitilehnoei (Seneca Polytechnic)

![The app's input form, with the model's test results in the sidebar](images/app_overview.png)

## Contents

- [How to use the app](#how-to-use-the-app)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Run locally](#run-locally)
- [Deployment](#deployment)
- [Limitations](#limitations)
- [Authors and acknowledgements](#authors-and-acknowledgements)

## How to use the app

1. **Pick a starting point.** Keep the typical values, or load a real patient from the test set (one with heart disease, one without).
2. **Enter the patient's values.** The form has four labelled sections: patient, symptoms and resting tests, exercise stress test, and imaging. Each field has a help tooltip.
3. **Press Predict.** The app shows:
   - the prediction and the estimated probability of heart disease, with the 50% decision threshold marked
   - the inputs that raised or lowered the estimate most for this patient
   - a warning when the estimate is close to 50% or an input is outside the range seen in training

![A prediction with the probability bar and the chart of what drove it](images/app_prediction.png)

Two more tabs explain the model:

- **Model performance:** test-set metrics with 95% confidence intervals, the confusion matrix, the ROC curve and the comparison of five algorithms.
- **About the data and model:** the dataset, every preprocessing step, which inputs matter most, the link to our Milestone 1 analysis, and limitations.

## Repository structure

```
classification-project/
├── classification_app.py        Streamlit app (Part B)
├── classification_model.joblib  Trained pipeline: preprocessing + logistic regression (Part A)
├── requirements.txt             Pinned packages for Streamlit Community Cloud (Part C)
├── README.md                    This file (Part D)
├── train_model.py               Part A as a script: load, split, build pipeline, train, evaluate, save
├── model_training.ipynb         Part A as a notebook, with outputs and charts
├── model_metrics.json           Test results and model comparison read by the app
├── heart_cleveland.csv          Local copy of the UCI Cleveland data (303 patients)
├── images/                      Screenshots used in this README
├── .streamlit/config.toml       App theme
└── .gitignore
```

How the repository maps to the milestone instructions:

| Part | Requirement | Where |
|---|---|---|
| A | Train and save the model | `train_model.py`, `model_training.ipynb`, `classification_model.joblib` |
| B | Streamlit app with user inputs, a prediction button and a prediction | `classification_app.py` |
| C | `requirements.txt` | `requirements.txt` |
| D | `README.md` | this file |
| E | Upload to GitHub | this repository |
| F | Deploy on Streamlit Community Cloud | https://bda700-heart-disease-classifier.streamlit.app |

## Dataset

- **Source:** UCI Machine Learning Repository, Heart Disease dataset, Cleveland Clinic cohort
- **Size:** 303 patients and 13 clinical inputs
- **Target:** `num` 0 = no heart disease (164 patients); `num` 1 to 4 grouped as heart disease (139 patients), the same rule used in Milestone 1
- **Missing values:** `ca` (4 patients) and `thal` (2 patients), filled in inside the pipeline so no patient is dropped

| Input | Meaning | Input | Meaning |
|---|---|---|---|
| `age` | Age in years | `thalach` | Maximum heart rate reached (bpm) |
| `sex` | 1 = male, 0 = female | `exang` | Chest pain brought on by exercise |
| `cp` | Chest pain type | `oldpeak` | ST depression during exercise |
| `trestbps` | Resting blood pressure (mm Hg) | `slope` | Slope of the peak exercise ST segment |
| `chol` | Serum cholesterol (mg/dl) | `ca` | Major vessels seen on fluoroscopy (0 to 3) |
| `fbs` | Fasting blood sugar above 120 mg/dl | `thal` | Thallium stress test result |
| `restecg` | Resting ECG result | | |

## Method

1. **Split:** stratified 80/20 split into training (242) and test (61) patients, `random_state = 42`. The test set is used once, at the end.
2. **Preprocessing pipeline** (scikit-learn `ColumnTransformer`, saved together with the model):

   | Inputs | Steps |
   |---|---|
   | Numeric: age, trestbps, chol, thalach, oldpeak, ca | median imputation, standardization |
   | Yes/no: sex, fbs, exang | most frequent imputation |
   | Categories: cp, restecg, slope, thal | most frequent imputation, one-hot encoding |

3. **Model selection:** five classifiers compared with stratified 5-fold cross-validation on the training set, ranked by ROC AUC.

   | Model | ROC AUC | Accuracy | Sensitivity | Precision | F1 |
   |---|---|---|---|---|---|
   | **Logistic regression** | **0.907** | **0.839** | **0.766** | **0.877** | **0.814** |
   | Random forest | 0.893 | 0.814 | 0.765 | 0.826 | 0.789 |
   | Support vector machine | 0.886 | 0.835 | 0.783 | 0.858 | 0.813 |
   | k-nearest neighbours | 0.882 | 0.810 | 0.721 | 0.843 | 0.777 |
   | Gradient boosting | 0.854 | 0.802 | 0.784 | 0.786 | 0.783 |

   Logistic regression scored highest and is also the easiest to explain: its coefficients drive the app's "What drove this prediction" chart.

4. **Tuning:** the regularization strength `C` was tuned by 5-fold cross-validation (best `C = 0.3`, cross-validated AUC 0.909).
5. **Saving:** the whole pipeline is saved with `joblib` as `classification_model.joblib`, so the app applies exactly the same preprocessing to new inputs.

**Why all 13 inputs?** In Milestone 1 we found that maximum heart rate alone separates the groups only moderately because the groups overlap (cross-validated AUC 0.74 on its own). Using all 13 inputs raises this to 0.91.

## Results

Held-out test set (61 patients, threshold 0.5), with 95% bootstrap confidence intervals (2,000 resamples):

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 88.5% | 80.3% to 95.1% |
| ROC AUC | 0.959 | 0.899 to 0.998 |
| Sensitivity (recall) | 92.9% | 81.5% to 100% |
| Specificity | 84.8% | 71.4% to 96.3% |
| Precision | 83.9% | 70.0% to 95.8% |
| F1 score | 0.881 | 0.778 to 0.957 |
| Brier score | 0.084 | lower is better; always guessing 50% scores 0.25 |

The model caught **26 of 28** patients with heart disease and correctly cleared **28 of 33** without it. In screening, a missed case usually costs more than a false alarm, so the high sensitivity matters most.

The test set is small, so the intervals are wide. The cross-validated AUC on the training set (0.909) is lower than the test AUC and is the more conservative estimate for new patients.

![Test-set metrics, confusion matrix and ROC curve from the app](images/app_performance.png)

**What the model relies on most:** the number of vessels seen on fluoroscopy, sex, asymptomatic chest pain, a reversible thallium defect and exercise-induced chest pain. A higher maximum heart rate lowers the estimate, which agrees with our Milestone 1 finding.

## Run locally

Requires Python 3.12.

```bash
git clone https://github.com/vergisodd/classification-project.git
cd classification-project
pip install -r requirements.txt
streamlit run classification_app.py
```

To retrain the model and regenerate `classification_model.joblib` and `model_metrics.json`:

```bash
python train_model.py
```

The script downloads the data from the UCI repository and falls back to `heart_cleveland.csv` if it is offline. With the same package versions it reproduces the saved model exactly.

## Deployment

The app is deployed on Streamlit Community Cloud from this repository:

| Setting | Value |
|---|---|
| Repository | `vergisodd/classification-project` |
| Branch | `main` |
| Main file path | `classification_app.py` |
| Python version | 3.12 |

Every push to `main` redeploys the app automatically. Package versions are pinned in `requirements.txt` so the saved model loads with the same scikit-learn version it was trained with. If the model file cannot be read, the app rebuilds the same model from the data on startup and says so in the sidebar.

## Limitations

- 303 patients from one clinic, collected in the 1980s from patients referred for angiography, so not representative of the general population.
- About two thirds of the patients are men, so the model has less information about women.
- No data on medication (for example beta blockers, which lower maximum heart rate), fitness or other conditions. The app's explanations show associations the model learned, not causes.
- Not validated on other hospitals or on today's patients.

**For learning purposes only. This is not a medical device and not medical advice.**

## Authors and acknowledgements

- **Harleen Kaur** and **Mahdi Rasoulitilehnoei**, BDA700 Health Analytics, Seneca Polytechnic
- Data: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
