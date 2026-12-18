# Digital Banking User Behaviour Segmentation

An end-to-end unsupervised machine-learning project that groups **3,600 synthetic digital banking users** by engagement and transaction behaviour.

## Project question
Can digital banking users be grouped into a small number of understandable behaviour segments, and what responsible engagement approach might suit each group?

## Methods
- Exploratory data analysis (EDA)
- Median imputation for missing numeric values
- `log1p` transformation for skewed monetary/count variables
- `StandardScaler`
- PCA for 2D visualization
- K-Means clustering (k=2..8; final k=3)
- Ward Agglomerative Clustering
- Silhouette score and Adjusted Rand Index

## Repository structure
```text
data/       synthetic source data and clustered output
figures/    report and analysis figures
notebooks/  complete Jupyter workflow
reports/    project report PDF
src/        reproducible Python script
```

## Quick start
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate
pip install -r requirements.txt
python src/run_analysis.py
```
Open `notebooks/digital_banking_segmentation.ipynb` and run cells from top to bottom for the full analysis.

## Dataset
`data/digital_banking_users.csv` contains 3,600 simulated users and 17 numeric behavioural features plus `USER_ID`. Missing values are intentionally included in two columns. Monetary values are illustrative units, not a real currency. The dataset contains no real personal information.

## Main outputs
- `data/digital_banking_users_clustered.csv`
- `figures/`
- `reports/digital_banking_user_segmentation_report.pdf`

## GitHub
Repository URL: **[ADD YOUR GITHUB REPOSITORY LINK HERE]**

## Important limitations
This is a coursework demonstration using synthetic data. It is not a credit-risk, fraud-detection, churn-prediction, or customer eligibility model. Do not use the clusters for consequential decisions. Real deployment would require representative data, privacy controls, fairness assessment, temporal validation, and controlled evaluation.

## Reproducibility
Data generation seed: `2026`. Clustering seed: `42`. Monetary fields are synthetic illustrative units.
