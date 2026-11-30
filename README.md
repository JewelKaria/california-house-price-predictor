# California House Price Predictor (Linear Regression)

**Author:** Jewel Kariya  
AI & ML Internship – Task 1. An end-to-end machine-learning workflow: data loading, EDA, preprocessing, training,
evaluation and reporting, using the **California Housing** dataset.

## Results (20% test set)

| Metric | Value |
|---|---|
| MAE | 0.534 (about $53k) |
| RMSE | 0.746 |
| R² | 0.576 (5-fold CV: 0.601 ± 0.017) |

The linear model is an interpretable baseline that **underfits**. Median income and location are the main price drivers.
In the improvement experiments, Gradient Boosting reaches R² ≈ 0.83 and Random Forest ≈ 0.80.

![Predicted vs actual](outputs/fig_pred_resid.png)

## Project structure

```
├── task1_ml_linear_regression.ipynb   # main notebook (code, plots, comments)
├── Task1_Report.pdf                   # short report (EDA, model, metrics, improvements)
├── Task1_Slides.pdf                   # slide deck summarising findings
├── predict_app.py                     # command-line UI to predict prices with the saved model
├── make_report.py / make_slides.py    # rebuild the PDFs from the notebook results
├── outputs/                           # saved model (model.pkl), results.json, figures
├── data/housing.csv                   # CSV fallback if scikit-learn cannot download the dataset
└── requirements.txt
```

## How to run

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook task1_ml_linear_regression.ipynb   # run all cells
python make_report.py && python make_slides.py      # optional: rebuild PDFs
python predict_app.py                               # predict on new inputs (or --demo)
```

## Workflow

1. Load data (`fetch_california_housing`, with CSV fallback)
2. EDA: distributions, correlations, missing values, geography
3. Pipeline: median imputation, standard scaling, `LinearRegression`
4. Evaluate with MAE, RMSE, R²; plot predicted vs actual and residuals
5. Compare Ridge, log-target, Random Forest, Gradient Boosting
6. Save the model (`pickle`) and use it for new predictions

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter, ReportLab
