# Titanic Exploratory Data Analysis (EDA)

An exploratory data analysis of the classic Titanic passenger dataset (891 passengers) using Python and pandas, built as **InternCircle Project 01 | Data Science & AI**. The project answers one main question: *who was most likely to survive?*

## Questions I set out to answer
1. Did women survive more than men?
2. Did ticket class matter?
3. Was age related to survival?

## What I did
- Loaded and inspected the data with `shape`, `head()`, `info()` and `describe()`
- Found missing values: age (177), deck (688), embarked (2)
- Fixed them with a reason: age filled with the median of the same class and sex, deck dropped because it was mostly empty, embarked filled with the most common port
- Checked duplicates and data types, and kept the duplicate rows because the dataset has no passenger ID
- Compared survival rates using `groupby` by sex, class and age band

## Key findings
- **Sex:** Women survived at about 74.2% compared with 18.9% for men.
- **Class:** Survival fell with class: 63.0% (1st), 47.3% (2nd), 24.2% (3rd).
- **Age:** Children (0-12) had the highest survival at 58.0%. The overall age-survival correlation is weak (about -0.06).

*Note: age was estimated for about 20% of passengers, and these findings show association, not cause.*

## Tools
Python, pandas, NumPy, Matplotlib, seaborn, Jupyter Notebook

## How to run
```bash
pip install -r requirements.txt
jupyter notebook titanic_eda.ipynb
```

## Files
- `titanic_eda.ipynb`: the full analysis notebook
- `titanic_eda.html`: exported version you can open in a browser
