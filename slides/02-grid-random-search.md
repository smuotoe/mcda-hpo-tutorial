---
layout: image-right
image: /images/02-grid-random-search.jpg
backgroundSize: cover
backgroundPosition: center
class: flex flex-col justify-center
---

# Grid Search & Random Search

Systematic strategies with scikit-learn.

<div class="mt-6 text-sm opacity-70">
Exhaustive and sampling-based approaches to exploring hyperparameter spaces.
</div>

---
layout: default
---

# Grid Search: The Idea

<div class="text-sm opacity-70 mb-4">
Evaluate every combination of hyperparameter values in a predefined grid.
</div>

<div class="mt-2">

<table class="w-full text-sm border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-2 px-3 border-r border-gray-600 bg-gray-800/50"></th>
<th class="text-center py-2 px-3 border-r border-gray-600 font-mono">depth=3</th>
<th class="text-center py-2 px-3 border-r border-gray-600 font-mono">depth=5</th>
<th class="text-center py-2 px-3 font-mono">depth=10</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold text-blue-400">n_est=50</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-xs opacity-70">trial 1</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-xs opacity-70">trial 2</td>
<td class="text-center py-2 px-3 text-xs opacity-70">trial 3</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold text-blue-400">n_est=100</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-xs opacity-70">trial 4</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-green-400 font-semibold">best</td>
<td class="text-center py-2 px-3 text-xs opacity-70">trial 6</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold text-blue-400">n_est=200</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-xs opacity-70">trial 7</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-xs opacity-70">trial 8</td>
<td class="text-center py-2 px-3 text-xs opacity-70">trial 9</td>
</tr>
<tr>
<td class="py-2 px-3 border-r border-gray-600 font-semibold text-blue-400">n_est=500</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-xs opacity-70">trial 10</td>
<td class="text-center py-2 px-3 border-r border-gray-600 text-xs opacity-70">trial 11</td>
<td class="text-center py-2 px-3 text-xs opacity-70">trial 12</td>
</tr>
</tbody>
</table>

</div>

<div class="mt-4 text-xs opacity-60 text-center">
Each cell = one hyperparameter configuration evaluated with cross-validation.
</div>

<div class="mt-4 p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
Simple but thorough -- guarantees you evaluate every point in the grid.
</div>

---
layout: default
---

# GridSearchCV in Practice

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)
```

<div class="mt-3 p-3 border-l-4 border-purple-500 bg-purple-500/10 text-sm">
3 x 4 x 3 = <span class="font-bold text-purple-400">36 combinations</span> x 5 folds = <span class="font-bold text-purple-400">180 total fits</span>
</div>

<div class="mt-2 text-sm opacity-70">
Each parameter in <code>param_grid</code> is a list of values to try. GridSearchCV evaluates every possible combination using cross-validation, then selects the configuration with the highest score. The <code>n_jobs=-1</code> flag uses all CPU cores to run folds in parallel.
</div>

---
layout: default
---

# Reading the Results

```python
print(grid_search.best_params_)
# {'max_depth': 10, 'min_samples_split': 2, 'n_estimators': 200}

print(f"Best CV Score: {grid_search.best_score_:.4f}")
# Best CV Score: 0.9234
```

<div class="mt-4">

```python
# Full results as a DataFrame
import polars as pl

results = pl.DataFrame(grid_search.cv_results_)
results.select(
    "param_max_depth",
    "param_n_estimators",
    "mean_test_score",
    "rank_test_score",
)
```

</div>

<div class="mt-3 text-sm opacity-70">
After fitting, GridSearchCV stores the best configuration in <code>best_params_</code> and its cross-validated score in <code>best_score_</code>. The full <code>cv_results_</code> dictionary contains the score for every combination tested -- useful for understanding how sensitive performance is to each hyperparameter.
</div>

<div class="mt-2 p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
<code>cv_results_</code> is a dictionary with arrays for every metric, parameter, and fold.
Convert it to a Polars DataFrame for easy inspection and sorting.
</div>

---
layout: default
---

# Grid Search Limitations

<div class="grid grid-cols-2 gap-6 mt-4">

<div>

<div class="text-sm font-semibold text-blue-400 mb-3">Optimum falls between grid points</div>

<div class="border border-gray-600 rounded p-4 bg-gray-800/30">

<div class="grid grid-cols-4 gap-3">
<div v-for="i in 16" class="w-4 h-4 rounded-full bg-blue-500/40 mx-auto"></div>
</div>

<div class="mt-3 text-center">
<span class="text-xs text-orange-400 font-semibold">True optimum sits between points</span>
</div>

<div class="mt-2 text-xs opacity-60 text-center">
Evenly spaced grid with 4 x 4 = 16 evaluations,<br/>
but the best region is never sampled.
</div>

</div>

</div>

<div>

<div class="text-sm font-semibold text-red-400 mb-3">Key limitations</div>

<div class="space-y-2 text-sm">
<div class="flex items-start gap-2">
  <span class="text-red-400 font-bold shrink-0">--</span>
  <span>Exponential scaling with number of parameters</span>
</div>
<div class="flex items-start gap-2">
  <span class="text-red-400 font-bold shrink-0">--</span>
  <span>Wastes budget evaluating unimportant dimensions</span>
</div>
<div class="flex items-start gap-2">
  <span class="text-red-400 font-bold shrink-0">--</span>
  <span>Misses optima that fall between grid points</span>
</div>
<div class="flex items-start gap-2">
  <span class="text-red-400 font-bold shrink-0">--</span>
  <span>Cannot handle continuous distributions natively</span>
</div>
</div>

<div class="mt-3 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
Grid search scales poorly: adding one more hyperparameter multiplies the total work by the number of values for that parameter. With 5 hyperparameters and 10 values each, you would need 100,000 evaluations -- and most of that compute is wasted on unimportant parameter combinations.
</div>

</div>

</div>

---
layout: default
---

# Random Search: The Idea

<div class="text-sm opacity-70 mb-4">
Sample parameter combinations randomly from specified distributions, rather than enumerating a fixed grid.
</div>

<div class="grid grid-cols-2 gap-6 mt-2">

<div>

<div class="text-sm font-semibold text-blue-400 mb-3">Grid Search (structured)</div>
<div class="border border-gray-600 rounded p-4 bg-gray-800/30 h-40 relative">
<div class="grid grid-cols-4 gap-y-4 gap-x-6 pt-2">
<div v-for="i in 16" class="w-3 h-3 rounded-full bg-blue-500/60 mx-auto"></div>
</div>
<div class="absolute bottom-2 left-0 right-0 text-center text-xs opacity-50">uniform grid, 16 points</div>
</div>

</div>

<div>

<div class="text-sm font-semibold text-green-400 mb-3">Random Search (sampled)</div>
<div class="border border-gray-600 rounded p-4 bg-gray-800/30 h-40 relative">
<div class="absolute" style="top:15%;left:20%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:72%;left:45%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:30%;left:70%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:85%;left:15%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:50%;left:55%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:10%;left:85%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:60%;left:30%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:40%;left:10%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute" style="top:20%;left:50%"><div class="w-3 h-3 rounded-full bg-green-500/70"></div></div>
<div class="absolute bottom-2 left-0 right-0 text-center text-xs opacity-50">scattered samples, 9 points</div>
</div>

</div>

</div>

<div class="mt-4 p-3 border-l-4 border-green-500 bg-green-500/10 text-sm">
Bergstra & Bengio (2012) showed that random search can find good hyperparameters
faster than grid search, especially when only a few parameters truly matter.
</div>

<div class="mt-2 text-xs opacity-70">
Source: <a href="https://jmlr.org/papers/v13/bergstra12a.html">Bergstra & Bengio, JMLR 13, 2012</a>
</div>

---
layout: default
---

# Why Random Beats Grid

<div class="text-sm opacity-70 mb-3">
When some hyperparameters matter more than others (which is almost always the case),
random search explores the important dimensions more effectively.
</div>

<div class="grid grid-cols-2 gap-6 mt-2">

<div>

<div class="text-sm font-semibold text-blue-400 mb-2">Grid: 9 points, 3x3</div>
<div class="border border-gray-600 rounded p-3 bg-gray-800/30">

<div class="text-xs opacity-50 mb-2 text-center">Only 3 unique values per dimension</div>

<div class="flex justify-center gap-1 mb-2">
<div class="flex flex-col items-center gap-1">
<div class="flex gap-1"><div class="w-4 h-4 rounded-full bg-blue-500/50"></div><div class="w-4 h-4 rounded-full bg-blue-500/50"></div><div class="w-4 h-4 rounded-full bg-blue-500/50"></div></div>
<div class="flex gap-1"><div class="w-4 h-4 rounded-full bg-blue-500/50"></div><div class="w-4 h-4 rounded-full bg-blue-500/50"></div><div class="w-4 h-4 rounded-full bg-blue-500/50"></div></div>
<div class="flex gap-1"><div class="w-4 h-4 rounded-full bg-blue-500/50"></div><div class="w-4 h-4 rounded-full bg-blue-500/50"></div><div class="w-4 h-4 rounded-full bg-blue-500/50"></div></div>
</div>
</div>

<div class="text-xs opacity-60 text-center mt-1">
Projected onto either axis: only 3 distinct values tested.
</div>

</div>

</div>

<div>

<div class="text-sm font-semibold text-green-400 mb-2">Random: 9 points, scattered</div>
<div class="border border-gray-600 rounded p-3 bg-gray-800/30">

<div class="text-xs opacity-50 mb-2 text-center">Up to 9 unique values per dimension</div>

<div class="relative h-20">
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:5%;left:12%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:60%;left:30%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:25%;left:55%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:80%;left:72%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:15%;left:88%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:45%;left:45%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:70%;left:8%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:35%;left:75%"></div>
<div class="absolute w-4 h-4 rounded-full bg-green-500/50" style="top:90%;left:50%"></div>
</div>

<div class="text-xs opacity-60 text-center mt-1">
Projected onto either axis: up to 9 distinct values tested.
</div>

</div>

</div>

</div>

<div class="mt-4 p-3 border-l-4 border-green-500 bg-green-500/10 text-sm">
With the same budget (9 evaluations), random search covers 3x more unique values
along any single dimension. This matters because most search spaces have
low effective dimensionality -- only a few parameters drive performance.
</div>

<div class="mt-2 text-xs opacity-70">
Source: <a href="https://jmlr.org/papers/v13/bergstra12a.html">Bergstra & Bengio, "Random Search for Hyper-Parameter Optimization," JMLR 13, pp. 281-305, 2012</a>
</div>

---
layout: default
---

# RandomizedSearchCV in Practice

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_distributions = {
    "n_estimators": randint(50, 500),
    "max_depth": randint(2, 30),
    "min_samples_split": randint(2, 20),
    "max_features": uniform(0.1, 0.9),
}

random_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions,
    n_iter=50,
    cv=5,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1,
)
random_search.fit(X_train, y_train)
```

<div class="mt-2 p-2 border-l-4 border-purple-500 bg-purple-500/10 text-sm">
<code>n_iter=50</code> means 50 random combinations sampled -- compared to the 36 exhaustive
combinations in our grid search example, but drawn from a <span class="text-purple-400 font-semibold">continuous space</span>.
</div>

<div class="mt-1 text-xs opacity-70">
Unlike grid search, the parameter values come from continuous distributions (like <code>randint</code> and <code>uniform</code>) rather than fixed lists. Each of the 50 iterations samples a random combination from these distributions, so every trial explores a unique point in the space rather than being constrained to a predefined grid.
</div>

---
layout: default
---

# Distributions for Random Search

<div class="text-sm opacity-70 mb-3">
Use scipy.stats distributions to define continuous or discrete search ranges.
</div>

<table class="w-full text-sm border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-2 px-3 border-r border-gray-600">Parameter Type</th>
<th class="text-left py-2 px-3 border-r border-gray-600">Distribution</th>
<th class="text-left py-2 px-3">Example</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600">Integer range</td>
<td class="py-2 px-3 border-r border-gray-600 font-mono text-blue-400">randint(low, high)</td>
<td class="py-2 px-3 font-mono text-xs">n_estimators in [50, 500)</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600">Continuous uniform</td>
<td class="py-2 px-3 border-r border-gray-600 font-mono text-blue-400">uniform(loc, scale)</td>
<td class="py-2 px-3 font-mono text-xs">max_features in [0.1, 1.0)</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600">Log-uniform</td>
<td class="py-2 px-3 border-r border-gray-600 font-mono text-blue-400">loguniform(low, high)</td>
<td class="py-2 px-3 font-mono text-xs">learning_rate in [1e-4, 1e-1)</td>
</tr>
<tr>
<td class="py-2 px-3 border-r border-gray-600">Categorical</td>
<td class="py-2 px-3 border-r border-gray-600 font-mono text-blue-400">list</td>
<td class="py-2 px-3 font-mono text-xs">kernel in ["linear", "rbf"]</td>
</tr>
</tbody>
</table>

<div class="mt-4">

```python
from scipy.stats import randint, uniform, loguniform
```

</div>

<div class="mt-3 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
Use <code>loguniform</code> for parameters that span orders of magnitude (e.g., learning rate from 0.0001 to 0.1). Sampling uniformly over such ranges would concentrate 99% of samples between 0.01 and 0.1, missing the smaller values entirely. Log-uniform sampling gives equal probability to each order of magnitude.
</div>

<div class="mt-2 text-xs opacity-70">
Source: <a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.loguniform.html">scipy.stats.loguniform documentation</a>
</div>

---
layout: default
---

# Grid vs Random: Side by Side

<div class="mt-4">

<table class="w-full text-sm border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-2 px-3 border-r border-gray-600">Aspect</th>
<th class="text-left py-2 px-3 border-r border-gray-600">Grid Search</th>
<th class="text-left py-2 px-3">Random Search</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Coverage</td>
<td class="py-2 px-3 border-r border-gray-600">Every grid point</td>
<td class="py-2 px-3">Random samples from distributions</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Scalability</td>
<td class="py-2 px-3 border-r border-gray-600 text-red-400">Poor (exponential in #params)</td>
<td class="py-2 px-3 text-green-400">Good (linear in n_iter)</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Continuous params</td>
<td class="py-2 px-3 border-r border-gray-600">Must discretize first</td>
<td class="py-2 px-3">Native support via distributions</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Reproducibility</td>
<td class="py-2 px-3 border-r border-gray-600">Deterministic</td>
<td class="py-2 px-3">Set random_state for reproducibility</td>
</tr>
<tr>
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Best for</td>
<td class="py-2 px-3 border-r border-gray-600">Small spaces (2-3 params)</td>
<td class="py-2 px-3">Large spaces, initial exploration</td>
</tr>
</tbody>
</table>

</div>

<div class="mt-6 p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
In practice, start with random search for broad exploration, then optionally
refine with grid search on a narrowed region around the best values found.
</div>

---
layout: default
---

# Practical Workflow

<div class="text-sm opacity-70 mb-2">
Combine random and grid search for an efficient two-stage strategy.
</div>

```mermaid {scale: 0.8}
flowchart LR
    A["1. Random Search\n(broad exploration)"] --> B["2. Identify\npromising region"]
    B --> C["3. Grid Search\n(narrow refinement)"]
    C --> D["4. Evaluate on\nheld-out test set"]

    style A fill:#3b82f6,stroke:#1d4ed8,color:#fff
    style B fill:#8b5cf6,stroke:#6d28d9,color:#fff
    style C fill:#22c55e,stroke:#16a34a,color:#fff
    style D fill:#f97316,stroke:#ea580c,color:#fff
```

<div class="mt-1">

```python
# Step 1: Broad random search
random_search.fit(X_train, y_train)
best = random_search.best_params_

# Step 2: Narrow grid around best values
n = best["n_estimators"]
d = best["max_depth"]
refined_grid = {
    "n_estimators": [n - 50, n, n + 50],
    "max_depth": [d - 2, d, d + 2],
}

# Step 3: Refined grid search
grid_search = GridSearchCV(RandomForestClassifier(random_state=42),
    refined_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid_search.fit(X_train, y_train)
```

</div>

<div class="mt-1 text-xs opacity-70">
Random search quickly identifies a promising neighborhood, then grid search exhaustively evaluates a small region around those values to fine-tune.
</div>
