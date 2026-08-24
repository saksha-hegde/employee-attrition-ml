# Employee Attrition Prediction

MBA ZG582 — Applied Machine Learning and Deep Learning

## Project overview

**Business problem:** Predict whether an employee will leave the
organization (attrition) so that HR can take proactive retention actions.

**ML framing:** Supervised binary classification.

**Dataset:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
— 1,470 employees, 35 columns. Target: `Attrition` (Yes/No).
Included at `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`.

**Models:**
1. Gradient Boosting Classifier
2. Logistic Regression

## Repository structure

```
employee-attrition-ml/
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # IBM HR Analytics dataset
├── notebooks/
│   └── 02_attrition_modeling.ipynb             # Assignment 2 notebook
├── reports/
│   └── figures/                                # Saved plots (PNG)
├── requirements.txt
└── README.md
```

## Assignment 2 — what the notebook covers

`notebooks/02_attrition_modeling.ipynb` runs end-to-end:

1. Data preparation — dropping non-informative columns, encoding the
   target, one-hot encoding categorical features, stratified train/test
   split, feature scaling.
2. Baseline training of both committed models.
3. Evaluation — Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion
   matrices, and ROC curves.
4. Hyperparameter tuning with `GridSearchCV` (5-fold stratified CV,
   optimizing F1-score) for both models.
5. Model comparison and final model selection with justification.
6. A PCA (2D) view of the feature space for interpretability, and a note
   on Gradient Boosting as the ensemble-technique component.
7. Feature importance (Gradient Boosting) and coefficients (Logistic
   Regression), and a business interpretation write-up with recommended
   HR actions.

All plots are saved to `reports/figures/`.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Running the notebook

```bash
jupyter notebook notebooks/02_attrition_modeling.ipynb
```

Or re-run headlessly and refresh all outputs in place:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_attrition_modeling.ipynb
```
