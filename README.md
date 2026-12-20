# CodeAlpha_VitalScan

Completed as part of the **CodeAlpha Machine Learning Internship** (Task 4: Disease Prediction from Medical Data).

**VitalScan** screens for **liver disease** and **chronic kidney disease** from lab values, shows a green/yellow/red result, explains the top reasons raising the risk, and creates a downloadable summary card.

## Live Demo
[Try VitalScan](YOUR_APP_LINK)

## Data (real patient data, UCI repository)
- Indian Liver Patient Dataset: 583 patients, 10 features
- Chronic Kidney Disease Dataset: 400 patients, numeric lab values

## What it does
- Compares Logistic Regression, SVM, Random Forest and XGBoost on both diseases
- Uses cross-validation, ROC-AUC and confusion matrices
- Handles class imbalance with balanced class weights
- Traffic-light risk result with plain-language advice
- "Top reasons" panel from model coefficients
- Streamlit app with a mint and teal theme

## Results
| Disease | Best ROC-AUC | Note |
|---|---|---|
| Liver | 0.84 (SVM) | Noisy real-world data, so scores are moderate |
| Kidney | about 0.98 | Cleaner lab values, near-perfect separation |

![Model comparison](vitalscan_model_comparison.png)
![Confusion matrices](vitalscan_confusion_matrices.png)

## Files
- `vitalscan.ipynb`: full notebook
- `app.py`: Streamlit app
- `vitalscan_models.joblib`: trained models
- `vitalscan_results.csv`: results table

## Tech stack
Python, scikit-learn, XGBoost, Streamlit, pandas, matplotlib

*For learning only. Not medical advice.*
