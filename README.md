# Linear Regression: Gradient Descent vs. OLS (and beyond)

A hands-on notebook comparing different ways to solve regression — and what happens when a regression target gets fed into a classifier by mistake.

Built while revising concepts from Andrew Ng's Machine Learning Specialization, using the [Student Performance (Kaggle) dataset](https://www.kaggle.com/datasets/nikhil7280/student-performance-multiple-linear-regression) — hours studied, previous scores, extracurricular activities, sleep hours, and practice papers, predicting a student's Performance Index.

## What's in the notebook

**1. OLS vs. Gradient Descent**
Same linear regression equation, solved two different ways — sklearn's `LinearRegression` (closed-form Normal Equation) vs. `SGDRegressor` (iterative gradient descent). Both converge to nearly identical weights and R² scores, since the cost surface for linear regression is convex.

```
OLS Matrix Formula R² Score: 0.9890
Gradient Descent Loop R² Score: 0.9890
```

**2. Classification done wrong, then right**
An early run fed the continuous `Performance Index` score directly into a classifier — treating ~85 distinct score values as unrelated categories. Result: 5.45% accuracy, barely better than random guessing.

The fix: engineer a binary target (above/below median) before classifying, then compare a solver-based `LogisticRegression` against a gradient-descent `SGDClassifier`.

```
Solver-based Logistic Regression: 97.65%
Gradient Descent Logistic Regression: 97.55%
```

**3. Beyond OLS vs. GD — Ridge, Lasso, Polynomial Regression**
Three genuinely different regression models compared against the OLS baseline:

- **Ridge** — adds an L2 penalty, shrinking weights to reduce overfitting
- **Lasso** — adds an L1 penalty, capable of shrinking weights to *exactly* zero (automatic feature selection)
- **Polynomial Regression** — engineers squared/interaction features so a linear model can fit curved relationships

```
OLS R² Score:     0.9890
Ridge R² Score:   0.9890
Lasso R² Score:   0.9797
Polynomial (deg=2) R² Score: 0.9890
```

Lasso zeroed out `Extracurricular Activities`, `Sleep Hours`, and `Sample Question Papers Practiced` entirely — confirming `Hours Studied` and `Previous Scores` are doing nearly all the predictive work.

## Model comparison

| Model | Changes the equation? | Changes the cost function? | Good for |
|---|---|---|---|
| OLS / GD Linear Regression | — | — | Baseline; two ways to solve the same problem |
| Ridge | No | Yes (L2 penalty) | Reducing overfitting, keeping all features |
| Lasso | No | Yes (L1 penalty) | Automatic feature selection |
| Polynomial Regression | Yes (new features) | No | Capturing curved, non-linear relationships |

## Running it

```bash
pip install pandas scikit-learn
jupyter notebook Student_Performance_Analysis.ipynb
```

Dataset expected at `archive/Student_Performance.csv`.

## Related

Part of an ongoing [Machine Learning series on Medium](https://medium.com/@sandhyakasthuri) — starting with the fundamentals of regression, continuing here with how models actually find their fit.
