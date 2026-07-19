# Titanic Data Science Project

## Project Overview

This repository contains a complete exploratory data analysis, statistical
analysis, and machine learning project built on the Kaggle Titanic dataset.
The goal is to predict passenger survival and to demonstrate practical
competence in Python data science tooling: Pandas, NumPy, Matplotlib,
Seaborn, and Scikit-Learn.

## Repository Contents

| File / Folder | Description |
|---|---|
| `Titanic_Data_Science_Project.ipynb` | Main Jupyter Notebook with all analysis, code, and output (data acquisition, cleaning, visualisation, statistics, ML model). |
| `titanic_analysis.py` | Standalone Python script version of the full analysis. |
| `train.csv` | The Titanic training dataset used for this project (Kaggle license permits redistribution for educational use). |
| `Titanic_Project_Report.pdf` | Full project report in PDF format, following the required report structure (cover page, TOC, introduction, methodology, results, discussion, conclusion, references, appendix). |
| `README.md` | This file. |

## How to Run

1. Ensure Python 3 is installed along with: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`.
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
2. Open the notebook:
   ```bash
   jupyter notebook Titanic_Data_Science_Project.ipynb
   ```
   or run the standalone script:
   ```bash
   python titanic_analysis.py
   ```
3. Ensure `train.csv` is in the same directory as the notebook/script before running.

## Summary of Key Results

- **Dataset:** 891 passengers, 12 original columns.
- **Missing data:** Cabin (77.1%), Age (19.9%), Embarked (0.2%) — handled via
  a `HasCabin` indicator + column drop, subgroup median imputation, and mode
  imputation respectively.
- **Strongest correlations:** SibSp–Parch (+0.415, positive); Pclass–Fare
  (−0.549, negative).
- **Survival patterns:** Women survived at 74.2% vs. 18.9% for men; survival
  fell from 63.0% (1st class) to 24.2% (3rd class).
- **Machine Learning model:** Logistic Regression classifier, 81.0% test
  accuracy, using Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, and
  HasCabin as predictors.

See `Titanic_Project_Report.pdf` for the full write-up, including
limitations and recommendations.


