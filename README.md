# Hyperparameter Optimization Tutorial

**MCDA 5511: Current Practices in Computing and Data Science**

A tutorial on hyperparameter optimization covering Grid Search, Random Search, and Bayesian Optimization with Optuna.

## Setup

```bash
git clone https://github.com/smuotoe/mcda-hpo-tutorial.git
cd mcda-hpo-tutorial
uv sync
```

### Slides

View the presentation at [smuotoe.github.io/mcda-hpo-tutorial](https://smuotoe.github.io/mcda-hpo-tutorial/)

## Exercises

The `exercises/` folder contains hands-on practice materials:

| File | Description |
|------|-------------|
| `hpo-exercises.ipynb` | Main exercise notebook covering all HPO strategies |
| `hpo-bonus-exercises.ipynb` | Advanced exercises (pipelines, multi-objective) |

### Exercise Topics

1. **Grid & Random Search** - Tune a classifier with scikit-learn
2. **Cross-Validation** - Stratified K-Fold and scoring metrics
3. **Bayesian Optimization** - Optuna study for regression
4. **Comparison Challenge** - Grid vs Random vs Optuna convergence

To run the exercises:

```bash
uv run jupyter lab exercises/
```

## Project Structure

```
├── slides/           # Slidev presentation
├── exercises/        # Hands-on Jupyter notebooks
├── data/             # Sample datasets
├── pyproject.toml
└── README.md
```
