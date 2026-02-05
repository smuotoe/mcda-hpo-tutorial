---
layout: image-right
image: /images/04-bayesian-optimization.jpg
backgroundSize: cover
backgroundPosition: center
class: flex flex-col justify-center
---

# Bayesian Optimization

Intelligent search that learns from every trial.

---
layout: default
---

# The Problem with Grid and Random Search

<div class="text-sm opacity-70 mb-3">
Both grid search and random search treat every trial independently -- they don't learn from previous evaluations. If trial 3 found a great region, trials 4 and 5 will still sample randomly elsewhere, wasting computational budget.
</div>

<div class="grid grid-cols-2 gap-6">

<div>

```python
from sklearn.model_selection import RandomizedSearchCV

search = RandomizedSearchCV(
    model, param_distributions, n_iter=50, cv=5,
)
search.fit(X_train, y_train)
```

<div class="mt-3 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
Each trial is independent -- trial 4 has no knowledge that trial 3 scored highest.
</div>

</div>

<div>

<div class="text-sm space-y-2 mt-1">

<div class="p-2 rounded bg-gray-500/10 font-mono text-xs">Trial 1: accuracy = 0.82</div>
<div class="p-2 rounded bg-gray-500/10 font-mono text-xs">Trial 2: accuracy = 0.79</div>
<div class="p-2 rounded bg-green-500/10 border border-green-500/30 font-mono text-xs">Trial 3: accuracy = 0.91</div>
<div class="p-2 rounded bg-gray-500/10 font-mono text-xs">Trial 4: accuracy = 0.80 <span class="opacity-50">(random, ignores trial 3)</span></div>
<div class="p-2 rounded bg-gray-500/10 font-mono text-xs">Trial 5: accuracy = 0.77 <span class="opacity-50">(random, ignores trial 3)</span></div>

</div>

<div class="mt-4 p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
What if we could use past results to guide future trials?
</div>

</div>

</div>

---
layout: default
---

# Bayesian Optimization: The Core Idea

<div class="mt-4 space-y-4">

<div class="flex items-start gap-4">
  <div class="shrink-0 w-10 h-10 rounded-lg bg-blue-500/20 border border-blue-500/40 flex items-center justify-center font-bold text-blue-400 text-lg">1</div>
  <div>
    <div class="font-semibold text-blue-400">Build a Surrogate Model</div>
    <div class="text-sm opacity-70">Approximate the objective function from observed results -- which hyperparameters gave which scores.</div>
  </div>
</div>

<div class="flex justify-center">
  <div class="text-gray-500 text-xl">|</div>
</div>

<div class="flex items-start gap-4">
  <div class="shrink-0 w-10 h-10 rounded-lg bg-green-500/20 border border-green-500/40 flex items-center justify-center font-bold text-green-400 text-lg">2</div>
  <div>
    <div class="font-semibold text-green-400">Use an Acquisition Function</div>
    <div class="text-sm opacity-70">Decide where to sample next, balancing exploration (untested regions) vs. exploitation (promising regions).</div>
  </div>
</div>

<div class="flex justify-center">
  <div class="text-gray-500 text-xl">|</div>
</div>

<div class="flex items-start gap-4">
  <div class="shrink-0 w-10 h-10 rounded-lg bg-orange-500/20 border border-orange-500/40 flex items-center justify-center font-bold text-orange-400 text-lg">3</div>
  <div>
    <div class="font-semibold text-orange-400">Evaluate and Update</div>
    <div class="text-sm opacity-70">Train the model with the chosen hyperparameters, observe the score, and update the surrogate.</div>
  </div>
</div>

</div>

<div class="mt-4 flex justify-center">
  <div class="px-4 py-2 rounded border border-purple-500/30 bg-purple-500/10 text-sm text-purple-400 font-medium">
    Repeat -- each trial is informed by all previous trials
  </div>
</div>

---
layout: default
---

# How Bayesian Optimization Converges

<div class="text-sm opacity-70 mb-4">
The surrogate model gets more accurate with each trial, focusing search on the most promising regions.
</div>

<div class="grid grid-cols-2 gap-4">

<div class="p-3 rounded border border-gray-500/30 bg-gray-500/5">
  <div class="text-xs font-semibold text-blue-400 mb-2">Iteration 1 --> 3 random points</div>
  <div class="h-24 rounded bg-gray-800/50 flex items-center justify-center relative overflow-hidden">
    <div class="absolute bottom-0 left-0 right-0 h-12 opacity-30" style="background: linear-gradient(90deg, #3b82f6 0%, #22c55e 25%, #3b82f6 50%, #ef4444 75%, #3b82f6 100%)"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 20%; bottom: 30%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 50%; bottom: 50%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 80%; bottom: 20%"></div>
    <div class="text-xs opacity-50">Rough surrogate -- high uncertainty</div>
  </div>
</div>

<div class="p-3 rounded border border-gray-500/30 bg-gray-500/5">
  <div class="text-xs font-semibold text-blue-400 mb-2">Iteration 2 --> 5 points</div>
  <div class="h-24 rounded bg-gray-800/50 flex items-center justify-center relative overflow-hidden">
    <div class="absolute bottom-0 left-0 right-0 h-12 opacity-50" style="background: linear-gradient(90deg, #3b82f6 0%, #22c55e 20%, #22c55e 35%, #3b82f6 50%, #ef4444 75%, #3b82f6 100%)"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 15%; bottom: 30%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 28%; bottom: 55%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-green-400" style="left: 38%; bottom: 65%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 55%; bottom: 40%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 80%; bottom: 20%"></div>
    <div class="text-xs opacity-50">Surrogate improving</div>
  </div>
</div>

<div class="p-3 rounded border border-gray-500/30 bg-gray-500/5">
  <div class="text-xs font-semibold text-green-400 mb-2">Iteration 3 --> 7 points, acquisition narrows</div>
  <div class="h-24 rounded bg-gray-800/50 flex items-center justify-center relative overflow-hidden">
    <div class="absolute bottom-0 left-0 right-0 h-12 opacity-60" style="background: linear-gradient(90deg, #3b82f6 0%, #22c55e 18%, #22c55e 40%, #3b82f6 55%, #ef4444 75%, #3b82f6 100%)"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 15%; bottom: 30%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 22%; bottom: 52%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-green-400" style="left: 30%; bottom: 70%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-green-400" style="left: 38%; bottom: 68%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 50%; bottom: 42%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 65%; bottom: 25%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 82%; bottom: 22%"></div>
    <div class="text-xs opacity-50">Focusing on promising region</div>
  </div>
</div>

<div class="p-3 rounded border border-green-500/30 bg-green-500/5">
  <div class="text-xs font-semibold text-green-400 mb-2">Iteration 4 --> converging on optimum</div>
  <div class="h-24 rounded bg-gray-800/50 flex items-center justify-center relative overflow-hidden">
    <div class="absolute bottom-0 left-0 right-0 h-12 opacity-70" style="background: linear-gradient(90deg, #3b82f6 0%, #22c55e 18%, #22c55e 42%, #3b82f6 55%, #ef4444 75%, #3b82f6 100%)"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 15%; bottom: 30%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-green-400" style="left: 25%; bottom: 58%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-green-400" style="left: 30%; bottom: 72%"></div>
    <div class="absolute w-3 h-3 rounded-full bg-green-400 ring-2 ring-green-400/50" style="left: 34%; bottom: 75%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-green-400" style="left: 38%; bottom: 68%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 50%; bottom: 42%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 65%; bottom: 25%"></div>
    <div class="absolute w-2 h-2 rounded-full bg-blue-400" style="left: 82%; bottom: 22%"></div>
    <div class="text-xs opacity-50">Surrogate closely approximates true function</div>
  </div>
</div>

</div>

---
layout: default
---

# Introducing Optuna

<div class="grid grid-cols-2 gap-6 mt-4">

<div>

<div class="space-y-3 text-sm">
  <div class="flex items-start gap-2">
    <span class="text-blue-400 font-bold shrink-0">--</span>
    <span>Modern Python HPO framework (2019, Preferred Networks)</span>
  </div>
  <div class="flex items-start gap-2">
    <span class="text-blue-400 font-bold shrink-0">--</span>
    <span><strong>Define-by-run</strong> API -- define search space inside the objective function</span>
  </div>
  <div class="flex items-start gap-2">
    <span class="text-blue-400 font-bold shrink-0">--</span>
    <span>Built-in <strong>pruning</strong> (early stopping of bad trials)</span>
  </div>
  <div class="flex items-start gap-2">
    <span class="text-blue-400 font-bold shrink-0">--</span>
    <span>Rich visualization dashboard (plotly-based)</span>
  </div>
  <div class="flex items-start gap-2">
    <span class="text-blue-400 font-bold shrink-0">--</span>
    <span>Supports distributed optimization across machines</span>
  </div>
  <div class="flex items-start gap-2">
    <span class="text-blue-400 font-bold shrink-0">--</span>
    <span>Default sampler: <strong>TPE</strong> (Tree-structured Parzen Estimator)</span>
  </div>
</div>

<div class="mt-4">

```python
import optuna

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)
```

</div>

</div>

<div>

<div class="p-3 border-l-4 border-green-500 bg-green-500/10 text-sm">
<strong>Why Optuna?</strong> Unlike GridSearchCV and RandomizedSearchCV, Optuna learns from previous trials to focus on the most promising regions of the search space.
</div>

<div class="mt-4 p-3 rounded border border-purple-500/30 bg-purple-500/5 text-sm">
<div class="font-semibold text-purple-400 mb-1">TPE Algorithm</div>
<div class="opacity-70 text-xs">On each trial, TPE fits two density estimators -- one for the best-performing hyperparameters and one for the rest -- then samples where the ratio favors the best performers.</div>
</div>

</div>

</div>

<div class="mt-4 text-xs opacity-70">
Source: Akiba et al. (2019), <a href="https://arxiv.org/abs/1907.10902">"Optuna: A Next-generation Hyperparameter Optimization Framework"</a>, KDD 2019
</div>

---
layout: default
---

# Your First Optuna Study

```python
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

def objective(trial):
    n_estimators = trial.suggest_int("n_estimators", 50, 500)
    max_depth = trial.suggest_int("max_depth", 2, 30)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 20)

    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_split=min_samples_split, random_state=42)
    score = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    return score.mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)
```

<div class="mt-3 p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
<strong>Key pattern:</strong> The objective function receives a <code>trial</code> object, samples hyperparameters via <code>suggest_*</code> methods, trains the model, and returns a score. Optuna uses past results to choose the next trial's parameters intelligently.
</div>

---
layout: default
---

# The Define-by-Run API

<div class="text-sm opacity-70 mb-3">
Parameters are defined naturally inside Python code -- no separate configuration file required.
</div>

<div class="grid grid-cols-2 gap-6">

<div>

```python
def objective(trial):
    # Integer parameter
    n_estimators = trial.suggest_int(
        "n_estimators", 50, 500
    )

    # Float parameter (log-uniform scale)
    learning_rate = trial.suggest_float(
        "lr", 1e-4, 1e-1, log=True
    )

    # Categorical parameter
    kernel = trial.suggest_categorical(
        "kernel", ["linear", "rbf"]
    )
    ...
```

</div>

<div>

<div class="space-y-3 text-sm">

<div class="p-2 rounded border border-blue-500/30 bg-blue-500/5">
  <code class="text-xs text-blue-400">suggest_int("name", low, high)</code>
  <div class="text-xs opacity-70 mt-1">Integer range, uniform sampling</div>
</div>

<div class="p-2 rounded border border-green-500/30 bg-green-500/5">
  <code class="text-xs text-green-400">suggest_float("name", low, high)</code>
  <div class="text-xs opacity-70 mt-1">Float range; add <code>log=True</code> for log-uniform</div>
</div>

<div class="p-2 rounded border border-orange-500/30 bg-orange-500/5">
  <code class="text-xs text-orange-400">suggest_categorical("name", [...])</code>
  <div class="text-xs opacity-70 mt-1">Choose from a list of discrete options</div>
</div>

<div class="p-2 rounded border border-purple-500/30 bg-purple-500/5">
  <code class="text-xs text-purple-400">suggest_int("name", low, high, step=N)</code>
  <div class="text-xs opacity-70 mt-1">Integer with step size (e.g., multiples of 10)</div>
</div>

</div>

<div class="mt-3 p-3 border-l-4 border-green-500 bg-green-500/10 text-sm">
The search space is defined naturally inside Python code -- no separate config needed.
</div>

</div>

</div>

---
layout: default
---

# Accessing Study Results

<div class="text-sm opacity-70 mb-3">
After optimization completes, Optuna stores all results in the study object. Here are the most useful attributes for inspecting what the optimizer found.
</div>

```python
# Best hyperparameters
print(study.best_params)
# {'n_estimators': 287, 'max_depth': 12, 'min_samples_split': 5}

# Best score achieved
print(f"Best accuracy: {study.best_value:.4f}")

# Best trial object (contains full metadata)
best = study.best_trial
print(f"Trial #{best.number}: {best.value:.4f}")

# All trials as a DataFrame for analysis
import polars as pl
df = pl.from_pandas(study.trials_dataframe())
df.select("number", "value", "params_n_estimators", "params_max_depth").head(5)
```

<div class="grid grid-cols-2 gap-4 mt-3">

<div class="p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
<strong>study.best_params</strong> -- returns the best hyperparameters as a dictionary.
</div>

<div class="p-3 border-l-4 border-green-500 bg-green-500/10 text-sm">
<strong>study.trials_dataframe()</strong> -- exports all trials as a pandas DataFrame.
</div>

</div>

---
layout: default
---

# Optuna for Regression

<div class="text-sm opacity-70 mb-3">
The same Optuna pattern works for regression -- only the model, scoring metric, and direction change. Here we tune a GradientBoostingRegressor and use <code>neg_mean_squared_error</code> as the objective.
</div>

```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0)}
    model = GradientBoostingRegressor(**params, random_state=42)
    return cross_val_score(model, X_train, y_train,
                           cv=5, scoring="neg_mean_squared_error").mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)
```

<div class="mt-3 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
<strong>Why maximize?</strong> <code>neg_mean_squared_error</code> returns negative MSE, so maximizing it minimizes actual MSE.
</div>

---
layout: default
---

# Optimization History

<div class="grid grid-cols-2 gap-4 mt-2">

<div>

<div class="text-sm opacity-70 mb-2">
Plot how scores evolve across trials to confirm Optuna is learning.
</div>

```python
from optuna.visualization import (
    plot_optimization_history,
)

fig = plot_optimization_history(study)
fig.show()
```

<div class="mt-3 text-sm opacity-70">
The <code>study</code> object from the previous slide already contains all 100 trials. This one-liner generates an interactive Plotly chart.
</div>

<div class="mt-3 p-2 rounded bg-gray-500/10 text-xs">
<strong>Other useful plots:</strong>
<code>plot_param_importances(study)</code>,
<code>plot_slice(study)</code>,
<code>plot_contour(study)</code>
</div>

</div>

<div>

<!-- CSS mockup of an optimization history plot -->
<div class="rounded border border-gray-600 bg-gray-900 p-3 relative" style="height: 240px;">
  <div class="text-xs text-gray-400 mb-1 font-semibold">Optimization History</div>
  <!-- Y-axis labels -->
  <div class="absolute text-xs text-gray-500" style="left: 8px; top: 30px;">0.86</div>
  <div class="absolute text-xs text-gray-500" style="left: 8px; top: 70px;">0.84</div>
  <div class="absolute text-xs text-gray-500" style="left: 8px; top: 110px;">0.82</div>
  <div class="absolute text-xs text-gray-500" style="left: 8px; top: 150px;">0.80</div>
  <div class="absolute text-xs text-gray-500" style="left: 8px; top: 190px;">0.78</div>
  <!-- Y-axis title -->
  <div class="absolute text-xs text-gray-500" style="left: 2px; top: 115px; transform: rotate(-90deg) translateX(-50%); transform-origin: left center;">Score</div>
  <!-- X-axis labels -->
  <div class="absolute text-xs text-gray-500" style="left: 44px; bottom: 8px;">0</div>
  <div class="absolute text-xs text-gray-500" style="left: 105px; bottom: 8px;">25</div>
  <div class="absolute text-xs text-gray-500" style="left: 170px; bottom: 8px;">50</div>
  <div class="absolute text-xs text-gray-500" style="left: 233px; bottom: 8px;">75</div>
  <div class="absolute text-xs text-gray-500" style="right: 12px; bottom: 8px;">100</div>
  <!-- X-axis title -->
  <div class="absolute text-xs text-gray-500" style="left: 50%; bottom: 0px; transform: translateX(-50%);">Trial</div>
  <!-- Chart area -->
  <div class="absolute" style="left: 40px; right: 12px; top: 28px; bottom: 24px;">
    <!-- Grid lines -->
    <div class="absolute w-full border-t border-gray-700/50" style="top: 0%;"></div>
    <div class="absolute w-full border-t border-gray-700/50" style="top: 25%;"></div>
    <div class="absolute w-full border-t border-gray-700/50" style="top: 50%;"></div>
    <div class="absolute w-full border-t border-gray-700/50" style="top: 75%;"></div>
    <div class="absolute w-full border-t border-gray-700/50" style="top: 100%;"></div>
    <!-- Scattered trial dots (blue, noisy, trending upward) -->
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 2%; top: 82%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 5%; top: 90%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 8%; top: 70%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 11%; top: 60%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 14%; top: 75%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 18%; top: 55%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 21%; top: 65%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 25%; top: 50%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 28%; top: 72%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 32%; top: 45%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 35%; top: 58%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 38%; top: 40%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 42%; top: 52%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 45%; top: 35%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 48%; top: 48%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 52%; top: 30%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 55%; top: 42%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 58%; top: 55%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 62%; top: 28%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 65%; top: 38%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 68%; top: 22%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 72%; top: 35%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 75%; top: 20%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 78%; top: 30%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 82%; top: 18%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 85%; top: 25%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 88%; top: 15%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 92%; top: 22%;"></div>
    <div class="absolute rounded-full bg-blue-400/70" style="width: 5px; height: 5px; left: 95%; top: 12%;"></div>
    <!-- Best value step line (red/orange, stepping up) -->
    <svg class="absolute inset-0 w-full h-full" viewBox="0 0 100 100" preserveAspectRatio="none">
      <polyline points="0,82 8,70 11,60 18,55 25,50 32,45 38,40 45,35 52,30 62,28 68,22 75,20 82,18 88,15 100,12" fill="none" stroke="#f97316" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
    </svg>
  </div>
  <!-- Legend -->
  <div class="absolute flex items-center gap-3 text-xs" style="right: 12px; top: 12px;">
    <span class="flex items-center gap-1"><span class="inline-block rounded-full bg-blue-400/70" style="width: 6px; height: 6px;"></span><span class="text-gray-400">Trial</span></span>
    <span class="flex items-center gap-1"><span class="inline-block bg-orange-500" style="width: 12px; height: 2px;"></span><span class="text-gray-400">Best</span></span>
  </div>
</div>

<div class="mt-2 text-xs opacity-70">
Each dot is one trial's score. The line tracks the best score found so far -- a rising line confirms the search is learning.
</div>

</div>

</div>

<div class="mt-2 text-xs opacity-70">
Source: <a href="https://optuna.readthedocs.io/en/stable/reference/visualization/index.html">Optuna Visualization Documentation</a>
</div>

---
layout: default
---

# Pruning: Stop Bad Trials Early

<div class="grid grid-cols-2 gap-4 mt-2">

<div>

<div class="text-xs opacity-70 mb-1">
Pruning works best with iterative models (Gradient Boosting, neural networks) where intermediate performance can be checked. Stopping bad trials early frees budget for more promising configurations.
</div>

```python
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 500),
        "learning_rate": trial.suggest_float(
            "lr", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int(
            "max_depth", 2, 10),
    }
    model = GradientBoostingRegressor(
        **params, warm_start=True,
        random_state=42,
    )
    for step in range(1, params["n_estimators"] + 1):
        model.n_estimators = step
        model.fit(X_train, y_train)
        score = model.score(X_val, y_val)
        trial.report(score, step)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return score
```

</div>

<div>

<div class="text-sm mb-3">

```python
study = optuna.create_study(
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(),
)
study.optimize(objective, n_trials=100)
```

</div>

<div class="p-3 rounded border border-blue-500/30 bg-blue-500/5 text-sm">
  <div class="font-semibold text-blue-400 mb-1">How MedianPruner works</div>
  <div class="text-xs opacity-70">At each step, compare this trial's intermediate value to the median of completed trials at the same step. If worse, prune it.</div>
</div>

<div class="mt-3 p-3 rounded border border-green-500/30 bg-green-500/5 text-sm">
  <div class="font-semibold text-green-400 mb-1">Key API</div>
  <div class="text-xs opacity-70 space-y-1">
    <div><code>trial.report(value, step)</code> -- report intermediate score</div>
    <div><code>trial.should_prune()</code> -- check if trial should stop</div>
    <div><code>raise optuna.TrialPruned()</code> -- signal pruning</div>
  </div>
</div>

<div class="mt-3 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
Pruning can save significant computation by stopping poor trials early -- only finishing the most promising ones.
</div>

</div>

</div>

---
layout: default
---

# Conditional Search Spaces

<div class="text-sm opacity-70 mb-3">
The define-by-run API makes conditional hyperparameter spaces trivial -- just use Python if/else.
</div>

```python
def objective(trial):
    classifier = trial.suggest_categorical("classifier", ["rf", "svm", "knn"])
    if classifier == "rf":
        n_estimators = trial.suggest_int("rf_n_estimators", 50, 500)
        max_depth = trial.suggest_int("rf_max_depth", 2, 30)
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
    elif classifier == "svm":
        C = trial.suggest_float("svm_C", 0.01, 100, log=True)
        kernel = trial.suggest_categorical("svm_kernel", ["linear", "rbf"])
        model = SVC(C=C, kernel=kernel)
    else:
        n_neighbors = trial.suggest_int("knn_n", 3, 50)
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
    return cross_val_score(model, X, y, cv=5, scoring="accuracy").mean()
```

<div class="mt-3 p-3 border-l-4 border-green-500 bg-green-500/10 text-sm">
<strong>Define-by-run advantage:</strong> Each branch only suggests parameters relevant to that classifier. Unlike GridSearchCV, Optuna searches all model types and their hyperparameters in a single run.
</div>

---
layout: default
---

# Multi-Objective Optimization

<div class="text-xs opacity-70 mb-1">
Sometimes you want to optimize conflicting objectives simultaneously -- for example, accuracy AND inference speed.
</div>

<div class="grid grid-cols-2 gap-4">

<div>

```python
import time

def objective(trial):
    n_est = trial.suggest_int("n_estimators", 10, 500)
    model = RandomForestClassifier(
        n_estimators=n_est, random_state=42)

    accuracy = cross_val_score(
        model, X, y, cv=3).mean()

    # Measure prediction time
    model.fit(X_train, y_train)
    start = time.perf_counter()
    model.predict(X_test)
    pred_time = time.perf_counter() - start
    return accuracy, pred_time

study = optuna.create_study(
    directions=["maximize", "minimize"])
study.optimize(objective, n_trials=50)
```

</div>

<div>

<div class="p-2 rounded border border-blue-500/30 bg-blue-500/5 text-sm">
  <div class="font-semibold text-blue-400 mb-1">directions (plural)</div>
  <div class="text-xs opacity-70">Pass a list of directions -- one per objective. Here we maximize accuracy and minimize prediction time.</div>
</div>

<div class="mt-2 p-2 rounded border border-purple-500/30 bg-purple-500/5 text-sm">
  <div class="font-semibold text-purple-400 mb-1">Pareto Front</div>
  <div class="text-xs opacity-70">Non-dominated solutions where no other is better in all objectives. E.g., a 500-tree model may be 0.5% more accurate but 10x slower -- the Pareto front shows these trade-offs so you can pick the best balance. Access via <code>study.best_trials</code>.</div>
</div>

<div class="mt-2 p-2 rounded border border-green-500/30 bg-green-500/5 text-sm">
  <div class="font-semibold text-green-400 mb-1">Visualize with:</div>

```python
from optuna.visualization import (
    plot_pareto_front,
)
plot_pareto_front(
    study,
    target_names=["accuracy", "time"],
)
```

</div>

</div>

</div>

---
layout: default
---

# Optuna vs. scikit-learn HPO

<div class="mt-4">

<table class="w-full text-sm border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-2 px-3 border-r border-gray-600">Feature</th>
<th class="text-left py-2 px-3 border-r border-gray-600">GridSearchCV</th>
<th class="text-left py-2 px-3 border-r border-gray-600">RandomizedSearchCV</th>
<th class="text-left py-2 px-3">Optuna</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium">Search Strategy</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Exhaustive</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Random sampling</td>
<td class="py-2 px-3 text-green-400">Bayesian (TPE)</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium">Search Space</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Fixed grid</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Distributions</td>
<td class="py-2 px-3 text-green-400">Define-by-run</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium">Pruning</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">No</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">No</td>
<td class="py-2 px-3 text-green-400">Yes</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium">Conditional Params</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">No</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">No</td>
<td class="py-2 px-3 text-green-400">Yes</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium">Multi-objective</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">No</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">No</td>
<td class="py-2 px-3 text-green-400">Yes</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium">Visualization</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Manual</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Manual</td>
<td class="py-2 px-3 text-green-400">Built-in (plotly)</td>
</tr>
<tr>
<td class="py-2 px-3 border-r border-gray-600 font-medium">Best For</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Small, known spaces</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Initial exploration</td>
<td class="py-2 px-3 text-green-400">Production tuning</td>
</tr>
</tbody>
</table>

</div>

<div class="mt-4 p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
<strong>Recommendation:</strong> Start with RandomizedSearchCV for a quick baseline, then switch to Optuna when you need smarter search, pruning, or conditional parameter spaces.
</div>
