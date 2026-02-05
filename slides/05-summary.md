---
layout: image-right
image: /images/05-summary.jpg
backgroundSize: cover
backgroundPosition: center
class: flex flex-col justify-center
---

# Summary & Best Practices

Putting it all together.

<div class="mt-6 text-sm opacity-70">
A guide to choosing the right HPO strategy, avoiding common pitfalls, and building reliable ML pipelines.
</div>

---
layout: default
---

# Strategy Comparison

<div class="mt-4">
<table class="w-full text-sm border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-2 px-3 border-r border-gray-600">Aspect</th>
<th class="text-left py-2 px-3 border-r border-gray-600">Grid Search</th>
<th class="text-left py-2 px-3 border-r border-gray-600">Random Search</th>
<th class="text-left py-2 px-3">Bayesian (Optuna)</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Approach</td>
<td class="py-2 px-3 border-r border-gray-600">Exhaustive</td>
<td class="py-2 px-3 border-r border-gray-600">Random sampling</td>
<td class="py-2 px-3">Model-guided</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Scalability</td>
<td class="py-2 px-3 border-r border-gray-600 text-red-400">Poor (exponential)</td>
<td class="py-2 px-3 border-r border-gray-600 text-green-400">Good (linear)</td>
<td class="py-2 px-3 text-green-400">Good (linear)</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Sample Efficiency</td>
<td class="py-2 px-3 border-r border-gray-600 text-red-400">Low</td>
<td class="py-2 px-3 border-r border-gray-600 text-yellow-400">Medium</td>
<td class="py-2 px-3 text-green-400">High</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Parallelizable</td>
<td class="py-2 px-3 border-r border-gray-600">Yes</td>
<td class="py-2 px-3 border-r border-gray-600">Yes</td>
<td class="py-2 px-3">Partially<sup>*</sup></td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Continuous Params</td>
<td class="py-2 px-3 border-r border-gray-600 text-red-400">Must discretize</td>
<td class="py-2 px-3 border-r border-gray-600 text-green-400">Native</td>
<td class="py-2 px-3 text-green-400">Native</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Conditional Params</td>
<td class="py-2 px-3 border-r border-gray-600 text-red-400">No</td>
<td class="py-2 px-3 border-r border-gray-600 text-red-400">No</td>
<td class="py-2 px-3 text-green-400">Yes</td>
</tr>
<tr>
<td class="py-2 px-3 border-r border-gray-600 font-semibold">Best For</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Small, known spaces</td>
<td class="py-2 px-3 border-r border-gray-600 opacity-70">Initial exploration</td>
<td class="py-2 px-3 opacity-70">Production tuning</td>
</tr>
</tbody>
</table>
</div>

<div class="mt-2 text-xs opacity-50">
<sup>*</sup>Optuna supports parallel trials, but each parallel trial is chosen without knowing the results of still-running ones, reducing the sample efficiency advantage.
</div>

<div class="mt-1 text-xs opacity-70">
Sources: <a href="https://jmlr.org/papers/v13/bergstra12a.html">Bergstra & Bengio (2012)</a> | <a href="https://arxiv.org/abs/1907.10902">Akiba et al. (2019)</a>
</div>

---
layout: default
---

# Decision Flowchart

<div class="text-sm opacity-70 mb-3">
Use this flowchart to select the right HPO strategy for your problem.
</div>

<div class="mt-2 flex justify-center">

```mermaid {scale: 0.95}
flowchart TD
    A["How many hyperparameters?"] --> B["1-2 with known ranges"]
    A --> C["3+ or unknown ranges"]
    B --> D["Grid Search"]
    C --> E["Computational budget?"]
    E --> F["Limited: under 50 trials"]
    E --> G["Moderate: 50-200 trials"]
    E --> H["Large: 200+ trials"]
    F --> I["Random Search"]
    G --> J["Optuna"]
    H --> K["Optuna with Pruning"]

    style D fill:#3b82f6,stroke:#2563eb,color:#fff
    style I fill:#22c55e,stroke:#16a34a,color:#fff
    style J fill:#a855f7,stroke:#9333ea,color:#fff
    style K fill:#a855f7,stroke:#9333ea,color:#fff
```

</div>

---
layout: default
---

# Best Practices Checklist

<div class="grid grid-cols-2 gap-2 mt-2">

<div class="px-3 py-2 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
<p class="font-semibold text-blue-400">1. Always hold out a test set</p>
<p class="opacity-70 mt-1">Never use the test set during HPO. Split data into train+val and test before anything else.</p>
</div>

<div class="px-3 py-2 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
<p class="font-semibold text-blue-400">2. Use stratified CV for classification</p>
<p class="opacity-70 mt-1">StratifiedKFold preserves class distribution. Critical for imbalanced datasets.</p>
</div>

<div class="px-3 py-2 border-l-4 border-green-500 bg-green-500/10 text-sm">
<p class="font-semibold text-green-400">3. Start broad, then narrow</p>
<p class="opacity-70 mt-1">Begin with Random Search to identify promising regions, then refine with Bayesian optimization.</p>
</div>

<div class="px-3 py-2 border-l-4 border-green-500 bg-green-500/10 text-sm">
<p class="font-semibold text-green-400">4. Use log-uniform for scale parameters</p>
<p class="opacity-70 mt-1">Learning rates and regularization strengths span orders of magnitude. Use <code>log=True</code>.</p>
</div>

<div class="px-3 py-2 border-l-4 border-purple-500 bg-purple-500/10 text-sm">
<p class="font-semibold text-purple-400">5. Set a computational budget</p>
<p class="opacity-70 mt-1">Decide <code>n_trials</code> / <code>n_iter</code> upfront. Diminishing returns typically appear after ~100 trials.</p>
</div>

<div class="px-3 py-2 border-l-4 border-purple-500 bg-purple-500/10 text-sm">
<p class="font-semibold text-purple-400">6. Track and compare experiments</p>
<p class="opacity-70 mt-1">Save results across runs. Optuna's <code>study.trials_dataframe()</code> makes comparison easy.</p>
</div>

</div>

---
layout: default
---

# Common Mistakes to Avoid

<div class="grid grid-cols-3 gap-4 mt-6">

<div class="p-4 border-l-4 border-red-500 bg-red-500/10">
<p class="font-bold text-red-400 text-base">Data Leakage</p>
<div class="mt-3 text-sm opacity-80">
Fitting preprocessors on the full dataset before cross-validation leaks information from validation folds into training.
</div>
<div class="mt-3 p-2 bg-green-500/10 border border-green-500/30 rounded text-xs">
<span class="font-semibold text-green-400">Fix:</span> Always use <code>sklearn.pipeline.Pipeline</code> to ensure preprocessing happens inside each CV fold.
</div>
</div>

<div class="p-4 border-l-4 border-red-500 bg-red-500/10">
<p class="font-bold text-red-400 text-base">Optimizing the Wrong Metric</p>
<div class="mt-3 text-sm opacity-80">
Using accuracy on imbalanced data gives misleading results. A model predicting only the majority class scores high.
</div>
<div class="mt-3 p-2 bg-green-500/10 border border-green-500/30 rounded text-xs">
<span class="font-semibold text-green-400">Fix:</span> Match the metric to your objective (F1, AUC-ROC, balanced accuracy).
</div>
</div>

<div class="p-4 border-l-4 border-red-500 bg-red-500/10">
<p class="font-bold text-red-400 text-base">Overfitting to Validation</p>
<div class="mt-3 text-sm opacity-80">
Running too many HPO trials can overfit to the CV folds. The selected configuration may not generalize.
</div>
<div class="mt-3 p-2 bg-green-500/10 border border-green-500/30 rounded text-xs">
<span class="font-semibold text-green-400">Fix:</span> Use nested cross-validation for unbiased performance estimates.
</div>
</div>

</div>

---
layout: default
---

# Quick Reference: Code Templates

<div class="grid grid-cols-2 gap-4 mt-4">

<div>
<p class="font-semibold text-blue-400 mb-2 text-sm">Grid / Random Search (scikit-learn)</p>

```python
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
)
from scipy.stats import randint, loguniform

# Grid Search
gs = GridSearchCV(model, param_grid, cv=5)
gs.fit(X_train, y_train)

# Random Search
rs = RandomizedSearchCV(
    model, param_dist, n_iter=100, cv=5
)
rs.fit(X_train, y_train)
```

</div>

<div>
<p class="font-semibold text-purple-400 mb-2 text-sm">Bayesian Optimization (Optuna)</p>

```python
import optuna

def objective(trial):
    lr = trial.suggest_float(
        "lr", 1e-4, 1e-1, log=True
    )
    depth = trial.suggest_int(
        "max_depth", 2, 20
    )
    # ... build model, train, evaluate
    return cross_val_score(...).mean()

study = optuna.create_study(
    direction="maximize"
)
study.optimize(objective, n_trials=100)
```

</div>

</div>

<div class="mt-3 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
<span class="font-semibold text-orange-400">Tip:</span> Both approaches use cross-validation internally. Always set a random seed (<code>random_state</code>) for reproducibility.
</div>

---
layout: default
---

# Resources

<div class="grid grid-cols-2 gap-3 mt-4">

<div class="p-3 border border-blue-500/30 bg-blue-500/5 rounded">
<p class="font-semibold text-sm text-blue-400">1. scikit-learn: Tuning Hyperparameters</p>
<p class="text-xs opacity-70 mt-1">Official guide covering GridSearchCV, RandomizedSearchCV, and successive halving.</p>
<a href="https://scikit-learn.org/stable/modules/grid_search.html" class="text-xs text-blue-400 mt-1 inline-block">scikit-learn.org/stable/modules/grid_search.html</a>
</div>

<div class="p-3 border border-purple-500/30 bg-purple-500/5 rounded">
<p class="font-semibold text-sm text-purple-400">2. Optuna Documentation</p>
<p class="text-xs opacity-70 mt-1">Define-by-run API reference, tutorials, and visualization tools.</p>
<a href="https://optuna.readthedocs.io/" class="text-xs text-purple-400 mt-1 inline-block">optuna.readthedocs.io</a>
</div>

<div class="p-3 border border-green-500/30 bg-green-500/5 rounded">
<p class="font-semibold text-sm text-green-400">3. Bergstra & Bengio (2012)</p>
<p class="text-xs opacity-70 mt-1">"Random Search for Hyper-Parameter Optimization." JMLR, 13(10):281-305.</p>
<a href="https://jmlr.org/papers/v13/bergstra12a.html" class="text-xs text-green-400 mt-1 inline-block">jmlr.org/papers/v13/bergstra12a.html</a>
</div>

<div class="p-3 border border-orange-500/30 bg-orange-500/5 rounded">
<p class="font-semibold text-sm text-orange-400">4. Akiba et al. (2019)</p>
<p class="text-xs opacity-70 mt-1">"Optuna: A Next-generation Hyperparameter Optimization Framework." KDD 2019.</p>
<a href="https://arxiv.org/abs/1907.10902" class="text-xs text-orange-400 mt-1 inline-block">arxiv.org/abs/1907.10902</a>
</div>

</div>

---
layout: default
---

# Exercises Preview

<div class="text-sm opacity-70 mb-2">
Practice what you have learned with these hands-on exercises using real-world datasets. Clone <a href="https://github.com/smuotoe/mcda-hpo-tutorial" class="text-blue-400">smuotoe/mcda-hpo-tutorial</a> and open <code>exercises/hpo-exercises.ipynb</code> to get started.
</div>

<div class="grid grid-cols-2 gap-2 mt-1">

<div class="px-3 py-2 border border-blue-500/30 bg-blue-500/5 rounded">
<p class="font-bold text-blue-400">Part 1: Grid & Random Search</p>
<p class="text-sm opacity-70 mt-2">Apply GridSearchCV and RandomizedSearchCV to the Telco Customer Churn dataset. Compare the number of fits, wall-clock time, and best scores.</p>
<div class="mt-3 text-xs opacity-50">Dataset: <a href="https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv" class="text-blue-400">Telco Customer Churn</a></div>
</div>

<div class="px-3 py-2 border border-green-500/30 bg-green-500/5 rounded">
<p class="font-bold text-green-400">Part 2: Cross-Validation Strategies</p>
<p class="text-sm opacity-70 mt-2">Experiment with different CV strategies (KFold, StratifiedKFold, RepeatedStratifiedKFold) and scoring metrics on the same data.</p>
<div class="mt-3 text-xs opacity-50">Focus: Scoring metrics & fold strategies</div>
</div>

<div class="px-3 py-2 border border-purple-500/30 bg-purple-500/5 rounded">
<p class="font-bold text-purple-400">Part 3: Bayesian Optimization with Optuna</p>
<p class="text-sm opacity-70 mt-2">Use Optuna to tune a gradient boosting model on the California Housing dataset. Visualize optimization history and parameter importance.</p>
<div class="mt-3 text-xs opacity-50">Dataset: <a href="https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset" class="text-purple-400">California Housing</a></div>
</div>

<div class="px-3 py-2 border border-orange-500/30 bg-orange-500/5 rounded">
<p class="font-bold text-orange-400">Part 4: Strategy Comparison</p>
<p class="text-sm opacity-70 mt-2">Run all three HPO strategies on the same problem with an equal trial budget. Compare convergence speed, final performance, and variance.</p>
<div class="mt-3 text-xs opacity-50">Goal: Head-to-head comparison</div>
</div>

</div>
