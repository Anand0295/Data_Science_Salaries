# Data Science Salaries 2023

## About Dataset

The **Data Science Salaries 2023** dataset (`ds_salaries.csv`) contains **3,755 compensation records** across data science, machine learning, analytics, and AI engineering roles worldwide (`2020–2023`). Every salary is normalized to USD (`salary_in_usd`) alongside experience level, employment type, remote ratio, company location, and company size.

It is ideal for comparing how seniority, specialization, remote work, and geography affect compensation and for building an interactive salary dashboard and estimator.

## Dataset Features

- **work_year:** Year the salary was paid.
- **experience_level:** `EN` (Entry), `MI` (Mid), `SE` (Senior), `EX` (Executive).
- **employment_type:** `FT` (Full-time), `PT`, `CT`, `FL`.
- **job_title:** Role title (e.g., Data Scientist, Machine Learning Engineer, Data Analyst).
- **salary / salary_currency / salary_in_usd:** Local compensation and USD-normalized compensation.
- **employee_residence / company_location:** ISO country codes.
- **remote_ratio:** `0` (On-site), `50` (Hybrid), `100` (Remote).
- **company_size:** `S` (<50), `M` (50–250), `L` (>250).

## Potential Applications

- Compensation Benchmarking by Role & Experience
- Remote vs. Hybrid vs. On-Site Salary Analysis
- Tabular Salary Regression (`RandomForestRegressor`)
- Interactive Executive & Candidate Dashboards in Streamlit

## Learning Objectives

- Clean duplicates and compare compensation distributions across groups.
- Encode categorical roles/locations and scale numeric features inside `ColumnTransformer`.
- Train and evaluate a salary predictor using `Xtrain, Xtest, ytrain, ytest` (`test_size=0.3, random_state=42`).
- Turn analysis into an interactive Streamlit dashboard.

## Dataset Characteristics

- Number of Records: **3,755**
- Number of Features: **11**
- File Format: **CSV**
- Data Type: Structured Tabular Data
- Domain: Compensation and Workforce Analytics

This dataset is ideal for learners turning exploratory salary analysis into an interactive dashboard product.

## Live App

[Data Science Salaries (Streamlit)](https://datasciencesalaries-k4vepww3yyqlqlwrndrjou.streamlit.app)
