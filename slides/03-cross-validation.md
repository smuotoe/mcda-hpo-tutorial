---
layout: image-right
image: /images/03-cross-validation.jpg
backgroundSize: cover
backgroundPosition: center
class: flex flex-col justify-center
---

# Cross-Validation

Reliable evaluation during hyperparameter search.

<div class="mt-6 text-sm opacity-70">
Averaging across multiple data splits produces stable,
trustworthy performance estimates -- the foundation of
any serious HPO workflow.
</div>

---
layout: default
---

# Why Cross-Validation Matters for HPO

<div class="grid grid-cols-2 gap-6 mt-6">

<div>

### The Problem

A single train/validation split is **noisy**. The measured score depends on which
specific samples land in the validation set.

- Run the same model twice with different random splits and the score can shift by several percentage points
- A model might appear best simply because it got a "lucky" split
- Small datasets amplify this variance further

</div>

<div>

### The Solution

**K-Fold Cross-Validation** averages performance across K different splits, producing
a more stable and reliable estimate.

- Every sample serves as validation exactly once
- The mean score has lower variance than any single split
- Standard deviation across folds quantifies uncertainty

</div>

</div>

<div class="mt-4 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
Without proper CV, you might select hyperparameters that just got lucky on one particular split.
</div>

---
layout: default
---

# K-Fold Cross-Validation

<div class="grid grid-cols-2 gap-6 mt-4">

<div>

<div class="text-sm mb-3">
Each row is one fold iteration. The highlighted block is the validation set; the rest is training.
</div>

<div class="space-y-1 text-xs font-mono">
  <div class="flex gap-1">
    <div class="px-2 py-1 bg-blue-500 text-white rounded">Val</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="pl-2 py-1 opacity-70">Fold 1</div>
  </div>
  <div class="flex gap-1">
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-blue-500 text-white rounded">Val</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="pl-2 py-1 opacity-70">Fold 2</div>
  </div>
  <div class="flex gap-1">
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-blue-500 text-white rounded">Val</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="pl-2 py-1 opacity-70">Fold 3</div>
  </div>
  <div class="flex gap-1">
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-blue-500 text-white rounded">Val</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="pl-2 py-1 opacity-70">Fold 4</div>
  </div>
  <div class="flex gap-1">
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-gray-600 rounded">Train</div>
    <div class="px-2 py-1 bg-blue-500 text-white rounded">Val</div>
    <div class="pl-2 py-1 opacity-70">Fold 5</div>
  </div>
</div>

<div class="mt-3 text-sm font-semibold text-blue-400">
Final Score = mean of all 5 fold scores
</div>

</div>

<div>

```python
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)

scores = cross_val_score(
    model, X, y, cv=5, scoring="accuracy"
)

print(f"Mean: {scores.mean():.4f} "
      f"(+/- {scores.std():.4f})")
```

<div class="mt-4 text-sm opacity-70">
<b>How it works:</b> Each fold iteration holds out a different
20% of the data as validation (blue) and trains on the remaining
80% (gray). The final score is the mean across all 5 folds,
giving a more robust performance estimate than any single split.
</div>

</div>

</div>

<div class="mt-3 text-xs opacity-70">
Source: <a href="https://scikit-learn.org/stable/modules/cross_validation.html" class="text-blue-400">scikit-learn Cross-Validation User Guide</a>
</div>

---
layout: default
---

# Stratified K-Fold

<div class="grid grid-cols-2 gap-6 mt-4">

<div>

### The Problem

Regular K-Fold can create folds with **uneven class distributions**.
If class A makes up 30% of the data, some folds might have 10% while
others have 50%.

### The Solution

**StratifiedKFold** preserves the original class ratio in every fold.

<div class="mt-3 space-y-1 text-xs font-mono">
  <div class="flex items-center gap-2">
    <span class="opacity-70 w-16">Original</span>
    <div class="flex-1 bg-gray-600 rounded h-5 relative overflow-hidden">
      <div class="bg-green-500 h-full" style="width: 30%"></div>
    </div>
    <span class="opacity-70">30% pos</span>
  </div>
  <div class="flex items-center gap-2">
    <span class="opacity-70 w-16">Fold 1</span>
    <div class="flex-1 bg-gray-600 rounded h-5 relative overflow-hidden">
      <div class="bg-green-500 h-full" style="width: 30%"></div>
    </div>
    <span class="opacity-70">~30%</span>
  </div>
  <div class="flex items-center gap-2">
    <span class="opacity-70 w-16">Fold 2</span>
    <div class="flex-1 bg-gray-600 rounded h-5 relative overflow-hidden">
      <div class="bg-green-500 h-full" style="width: 30%"></div>
    </div>
    <span class="opacity-70">~30%</span>
  </div>
  <div class="flex items-center gap-2">
    <span class="opacity-70 w-16">Fold 3</span>
    <div class="flex-1 bg-gray-600 rounded h-5 relative overflow-hidden">
      <div class="bg-green-500 h-full" style="width: 30%"></div>
    </div>
    <span class="opacity-70">~30%</span>
  </div>
</div>

</div>

<div>

```python
from sklearn.model_selection import (
    StratifiedKFold, GridSearchCV
)

skf = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

# Pass directly to GridSearchCV / RandomizedSearchCV
grid_search = GridSearchCV(
    model, param_grid, cv=skf
)
```

<div class="mt-4 p-3 border-l-4 border-green-500 bg-green-500/10 text-sm">
Always use StratifiedKFold for classification tasks, especially with imbalanced classes.
</div>

<div class="mt-3 text-sm opacity-70">
<b>Note:</b> When you pass <code>cv=5</code> (an integer) to
GridSearchCV with a classifier, scikit-learn automatically uses
StratifiedKFold under the hood. For regression tasks, it uses
regular KFold instead.
</div>

</div>

</div>

---
layout: default
---

# The Proper Evaluation Workflow

<div class="mt-4">

```mermaid
flowchart LR
    A["Full Dataset"] --> B["Train+Val Set\n80%"]
    A --> C["Test Set\n20%"]
    B --> D["K-Fold CV\nduring HPO"]
    D --> E["Best\nHyperparameters"]
    E --> F["Final Evaluation\non Test Set"]
    C --> F
```

</div>

<div class="grid grid-cols-3 gap-4 mt-4 text-sm">

<div class="p-3 border rounded border-blue-500/30 bg-blue-500/5">
  <div class="font-semibold text-blue-400 mb-1">Step 1: Split</div>
  Hold out 20% as a test set before doing anything else. This data is locked away.
</div>

<div class="p-3 border rounded border-green-500/30 bg-green-500/5">
  <div class="font-semibold text-green-400 mb-1">Step 2: Tune</div>
  Run HPO with K-Fold CV on the remaining 80%. CV scores guide the search.
</div>

<div class="p-3 border rounded border-purple-500/30 bg-purple-500/5">
  <div class="font-semibold text-purple-400 mb-1">Step 3: Evaluate</div>
  Train the best model on the full 80% and evaluate once on the held-out test set.
</div>

</div>

<div class="mt-4 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
The test set must NEVER be used during hyperparameter tuning. It is only for final evaluation.
</div>

---
layout: default
---

# Scoring Metrics

<div class="mt-1">

<table class="w-full text-xs border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-1 px-2 border-r border-gray-600">Metric</th>
<th class="text-left py-1 px-2 border-r border-gray-600">Task</th>
<th class="text-left py-1 px-2">When to Use</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-1 px-2 border-r border-gray-600 font-mono text-blue-400">accuracy</td>
<td class="py-1 px-2 border-r border-gray-600">Classification</td>
<td class="py-1 px-2 opacity-70">Balanced classes</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-1 px-2 border-r border-gray-600 font-mono text-blue-400">f1</td>
<td class="py-1 px-2 border-r border-gray-600">Classification</td>
<td class="py-1 px-2 opacity-70">Imbalanced classes</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-1 px-2 border-r border-gray-600 font-mono text-blue-400">roc_auc</td>
<td class="py-1 px-2 border-r border-gray-600">Classification</td>
<td class="py-1 px-2 opacity-70">Ranking / threshold tuning</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-1 px-2 border-r border-gray-600 font-mono text-blue-400">precision / recall</td>
<td class="py-1 px-2 border-r border-gray-600">Classification</td>
<td class="py-1 px-2 opacity-70">Cost-sensitive (FP vs FN trade-off)</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-1 px-2 border-r border-gray-600 font-mono text-blue-400">neg_mean_squared_error</td>
<td class="py-1 px-2 border-r border-gray-600">Regression</td>
<td class="py-1 px-2 opacity-70">General regression</td>
</tr>
<tr>
<td class="py-1 px-2 border-r border-gray-600 font-mono text-blue-400">r2</td>
<td class="py-1 px-2 border-r border-gray-600">Regression</td>
<td class="py-1 px-2 opacity-70">Explained variance</td>
</tr>
</tbody>
</table>

</div>

<div class="mt-1">

```python
# Evaluate multiple metrics at once
grid_search = GridSearchCV(
    model, param_grid, cv=5,
    scoring=["accuracy", "f1", "roc_auc"],
    refit="f1",  # metric used to select best_estimator_
)
```

</div>

<div class="mt-1 text-xs opacity-70">
The <code>refit</code> parameter tells GridSearchCV which metric to use when selecting the best model. Even though all three metrics are computed, only <code>refit</code> determines <code>best_params_</code>. This matters when metrics disagree on which configuration is best.
| <a href="https://scikit-learn.org/stable/modules/model_evaluation.html#scoring-parameter" class="text-blue-400">scikit-learn Scoring Docs</a>
</div>

---
layout: default
---

# Common Pitfalls

<div class="grid grid-cols-3 gap-3 mt-6">

<div class="p-3 border-l-4 border-red-500 bg-red-500/5 text-sm">
  <div class="font-semibold text-red-400 mb-2">Data Leakage</div>
  <p class="opacity-80 mb-2">Preprocessing <b>before</b> splitting means validation data influences training. Always put preprocessing inside the CV loop.</p>

```python
# WRONG -- leaks!
scaler.fit_transform(X)

# RIGHT
pipe = Pipeline([
  ("scaler", StandardScaler()),
  ("clf", model),
])
cross_val_score(pipe, X, y)
```

</div>

<div class="p-3 border-l-4 border-orange-500 bg-orange-500/5 text-sm">
  <div class="font-semibold text-orange-400 mb-2">Overfitting to CV</div>
  <p class="opacity-80 mb-2">Running thousands of HPO iterations can overfit to the validation folds themselves.</p>
  <p class="opacity-80 mb-2">The CV score starts reflecting the search process rather than true generalization.</p>
  <p class="opacity-80"><b>Fix:</b> Always keep a held-out test set for final, unbiased evaluation.</p>
</div>

<div class="p-3 border-l-4 border-yellow-500 bg-yellow-500/5 text-sm">
  <div class="font-semibold text-yellow-400 mb-2">Wrong Metric</div>
  <p class="opacity-80 mb-2">Using accuracy on imbalanced data is misleading. A dataset with 95% majority class yields 95% accuracy by always predicting the majority.</p>
  <p class="opacity-80"><b>Fix:</b> Use F1, ROC-AUC, or precision/recall for imbalanced classification.</p>
</div>

</div>

---
layout: default
---

# Nested Cross-Validation

<div class="grid grid-cols-2 gap-4 mt-2">

<div>

<div class="text-sm opacity-70 mb-2">
<b>Nested CV:</b> An outer CV loop estimates generalization performance while an inner CV loop tunes hyperparameters. This gives an unbiased estimate of the tuned model's true performance.
</div>

<div class="mt-2 space-y-2 text-sm">

<div class="p-2 border rounded border-blue-500/30 bg-blue-500/5">
  <span class="font-semibold text-blue-400">Outer loop (5 folds):</span>
  Splits data into train/test for performance estimation
</div>

<div class="p-2 border rounded border-green-500/30 bg-green-500/5 ml-4">
  <span class="font-semibold text-green-400">Inner loop (5 folds):</span>
  Runs HPO (GridSearchCV) on the outer training set
</div>

</div>

<div class="mt-2 text-xs opacity-70">
Total model fits: 5 outer x 5 inner x N parameter combos.
This is expensive but produces the most honest estimate of
how well the full HPO pipeline generalizes.
</div>

</div>

<div>

```python
from sklearn.model_selection import (
    cross_val_score, GridSearchCV)
from sklearn.ensemble import (
    RandomForestClassifier)

model = RandomForestClassifier(random_state=42)
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
}

# Inner CV handles hyperparameter tuning
grid_search = GridSearchCV(
    model, param_grid, cv=5)

# Outer CV estimates true performance
outer_scores = cross_val_score(
    grid_search, X, y, cv=5)

print(f"Nested CV: {outer_scores.mean():.4f}")
```

</div>

</div>

<div class="mt-1 p-1 border-l-4 border-purple-500 bg-purple-500/10 text-xs">
Nested CV is expensive but gives the most honest performance estimate. Use it when you need to report unbiased results in a paper or when comparing HPO strategies against each other. For day-to-day model development, regular CV with a held-out test set is usually sufficient.
</div>
