---
layout: image-right
image: /images/01-introduction.jpg
backgroundSize: cover
backgroundPosition: center
class: flex flex-col justify-center
---

# Why Tune Hyperparameters?

The difference between a good model and a great one.

---
layout: default
---

# The Same Model, Different Results

<div class="grid grid-cols-2 gap-6 mt-6">

<div class="p-5 border-2 border-red-500/50 bg-red-500/10 rounded-lg">
  <div class="text-lg font-bold text-red-400 mb-3">Default Configuration</div>
  <div class="text-sm opacity-70 space-y-1">

```python
RandomForestClassifier()
# n_estimators=100 (default)
# max_depth=None (default)
# min_samples_split=2 (default)
```

  </div>
  <div class="mt-4 text-center">
    <div class="text-4xl font-bold text-red-400">72%</div>
    <div class="text-sm opacity-70 mt-1">Accuracy</div>
  </div>
</div>

<div class="p-5 border-2 border-green-500/50 bg-green-500/10 rounded-lg">
  <div class="text-lg font-bold text-green-400 mb-3">Tuned Configuration</div>
  <div class="text-sm opacity-70 space-y-1">

```python
RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
)
```

  </div>
  <div class="mt-4 text-center">
    <div class="text-4xl font-bold text-green-400">94%</div>
    <div class="text-sm opacity-70 mt-1">Accuracy</div>
  </div>
</div>

</div>

<div class="mt-4 p-3 border-l-4 border-blue-500 bg-blue-500/10 text-sm">
  Same algorithm, same data -- only the hyperparameters changed.
</div>

<div class="mt-3 text-sm opacity-70">
Default hyperparameters are general-purpose starting points, not optimized for any specific dataset. The structure, noise level, and feature relationships in your data determine which configuration works best. Finding that configuration is the goal of hyperparameter optimization.
</div>

---
layout: default
---

# Parameters vs Hyperparameters

<div class="grid grid-cols-2 gap-6 mt-6">

<div class="p-4 border border-blue-500/30 bg-blue-500/5 rounded-lg">
  <div class="text-xl font-bold text-blue-400 mb-4">Parameters</div>
  <div class="text-sm opacity-70 mb-3">Learned during training. Values are determined by the algorithm itself.</div>

  <div class="space-y-2 text-sm">
    <div class="p-2 bg-blue-500/10 rounded">Weights in neural networks</div>
    <div class="p-2 bg-blue-500/10 rounded">Coefficients in linear regression</div>
    <div class="p-2 bg-blue-500/10 rounded">Split points in decision trees</div>
  </div>
</div>

<div class="p-4 border border-purple-500/30 bg-purple-500/5 rounded-lg">
  <div class="text-xl font-bold text-purple-400 mb-4">Hyperparameters</div>
  <div class="text-sm opacity-70 mb-3">Set before training. Chosen by the practitioner.</div>

  <div class="space-y-2 text-sm">
    <div class="p-2 bg-purple-500/10 rounded">Learning rate</div>
    <div class="p-2 bg-purple-500/10 rounded">Tree depth, number of estimators</div>
    <div class="p-2 bg-purple-500/10 rounded">Regularization strength</div>
  </div>
</div>

</div>

<div class="mt-4 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
  Parameters are found by the model during training (you do not choose them). Hyperparameters are configuration choices you make before training begins -- and they directly affect how well the model learns those parameters.
</div>

---
layout: default
---

# Common Hyperparameters

<div class="mt-4">
<table class="w-full text-sm border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-2 px-3 border-r border-gray-600">Model</th>
<th class="text-left py-2 px-3">Key Hyperparameters</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium text-blue-400">Gradient Boosting <span class="font-normal text-xs opacity-70">(XGBoost, LightGBM)</span></td>
<td class="py-2 px-3"><code>n_estimators</code>, <code>learning_rate</code>, <code>max_depth</code>, <code>subsample</code></td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium text-blue-400">Random Forest</td>
<td class="py-2 px-3"><code>n_estimators</code>, <code>max_depth</code>, <code>min_samples_split</code>, <code>max_features</code></td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium text-blue-400">Neural Networks</td>
<td class="py-2 px-3"><code>hidden_layer_sizes</code>, <code>learning_rate</code>, <code>batch_size</code>, <code>dropout</code></td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 font-medium text-blue-400">Transformers</td>
<td class="py-2 px-3"><code>num_heads</code>, <code>num_layers</code>, <code>d_model</code>, <code>learning_rate</code></td>
</tr>
<tr>
<td class="py-2 px-3 border-r border-gray-600 font-medium text-blue-400">UMAP</td>
<td class="py-2 px-3"><code>n_neighbors</code>, <code>min_dist</code>, <code>n_components</code>, <code>metric</code></td>
</tr>
</tbody>
</table>
</div>

<div class="mt-3 text-sm opacity-70">
Most hyperparameters control model complexity (how flexible the model is). Higher complexity risks overfitting to training data; lower complexity risks underfitting. HPO finds the right balance for your specific dataset.
</div>

<div class="mt-2 text-xs opacity-70">
Sources: <a href="https://xgboost.readthedocs.io/en/stable/parameter.html">XGBoost</a>,
<a href="https://lightgbm.readthedocs.io/en/stable/Parameters.html">LightGBM</a>,
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html">RandomForestClassifier</a>,
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html">MLPClassifier</a>,
<a href="https://huggingface.co/docs/transformers">HF Transformers</a>,
<a href="https://umap-learn.readthedocs.io/en/latest/parameters.html">UMAP</a>
</div>

---
layout: default
---

# The HPO Problem

<div class="text-sm opacity-70 mb-4">
Hyperparameter optimization can be formalized as a search problem with three components.
</div>

<div class="space-y-4 mt-2">

<div class="p-4 border-l-4 border-blue-500 bg-blue-500/10 rounded-r-lg">
  <div class="flex items-center gap-2">
    <span class="text-lg font-bold text-blue-400">1.</span>
    <span class="text-lg font-semibold text-blue-400">Search Space</span>
  </div>
  <div class="text-sm opacity-70 mt-1 ml-7">The range of values each hyperparameter can take. Defines what combinations are possible.</div>
</div>

<div class="p-4 border-l-4 border-green-500 bg-green-500/10 rounded-r-lg">
  <div class="flex items-center gap-2">
    <span class="text-lg font-bold text-green-400">2.</span>
    <span class="text-lg font-semibold text-green-400">Objective Function</span>
  </div>
  <div class="text-sm opacity-70 mt-1 ml-7">The metric to optimize: accuracy, RMSE, F1, AUC, etc. Evaluates how good a configuration is.</div>
</div>

<div class="p-4 border-l-4 border-purple-500 bg-purple-500/10 rounded-r-lg">
  <div class="flex items-center gap-2">
    <span class="text-lg font-bold text-purple-400">3.</span>
    <span class="text-lg font-semibold text-purple-400">Search Strategy</span>
  </div>
  <div class="text-sm opacity-70 mt-1 ml-7">How to explore the space efficiently: grid, random, Bayesian, or other methods.</div>
</div>

</div>

<div class="mt-4 p-3 bg-gray-800/50 rounded text-center font-mono text-sm">
  <span class="opacity-70">Goal:</span>
  <span class="text-blue-400 ml-2">theta* = argmin<sub>theta</sub> L( M(theta), D<sub>val</sub> )</span>
</div>

<div class="mt-2 text-sm opacity-70">
In plain terms: find the hyperparameter values (theta) that produce the lowest error (L) when the model (M) is evaluated on validation data (D<sub>val</sub>).
</div>

---
layout: default
---

# Types of Search Spaces

<div class="grid grid-cols-3 gap-4 mt-6">

<div class="p-4 border border-blue-500/30 bg-blue-500/5 rounded-lg text-center">
  <div class="text-lg font-bold text-blue-400 mb-2">Categorical</div>
  <div class="text-sm opacity-70 mb-3">Finite set of choices</div>
  <div class="p-2 bg-blue-500/10 rounded font-mono text-xs">
    boosting_type in {gbdt, dart}
  </div>
</div>

<div class="p-4 border border-green-500/30 bg-green-500/5 rounded-lg text-center">
  <div class="text-lg font-bold text-green-400 mb-2">Integer</div>
  <div class="text-sm opacity-70 mb-3">Whole numbers in a range</div>
  <div class="p-2 bg-green-500/10 rounded font-mono text-xs">
    num_leaves in [20, 300]
  </div>
</div>

<div class="p-4 border border-purple-500/30 bg-purple-500/5 rounded-lg text-center">
  <div class="text-lg font-bold text-purple-400 mb-2">Continuous</div>
  <div class="text-sm opacity-70 mb-3">Real numbers, often log-scale</div>
  <div class="p-2 bg-purple-500/10 rounded font-mono text-xs">
    learning_rate in [0.001, 1.0]
  </div>
</div>

</div>

<div class="mt-6">

```python
# LightGBM parameter grid example
param_grid = {
    "boosting_type": ["gbdt", "dart"],   # categorical
    "num_leaves": [31, 63, 127],         # integer
    "learning_rate": [0.01, 0.1, 0.3],   # continuous
}
```

</div>

<div class="mt-3 text-sm opacity-70">
The type of search space determines which HPO strategies you can use. Grid search requires discrete values for all parameters, while random search and Bayesian optimization can sample from continuous distributions natively.
</div>

<div class="mt-2 text-xs opacity-70">
Source: <a href="https://lightgbm.readthedocs.io/en/stable/Parameters.html">LightGBM Parameters documentation</a>
</div>

---
layout: default
---

# Why Not Just Try Everything?

<div class="text-sm opacity-70 mb-4">
The number of combinations grows exponentially with the number of hyperparameters.
</div>

<div class="mt-2">
<table class="w-full text-sm border border-gray-600">
<thead>
<tr class="border-b-2 border-blue-500 bg-blue-500/20">
<th class="text-left py-2 px-3 border-r border-gray-600">Hyperparams</th>
<th class="text-left py-2 px-3 border-r border-gray-600">Values Each</th>
<th class="text-left py-2 px-3 border-r border-gray-600">Combinations</th>
<th class="text-left py-2 px-3">Time (30s each)</th>
</tr>
</thead>
<tbody>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 text-center">2</td>
<td class="py-2 px-3 border-r border-gray-600 text-center">10</td>
<td class="py-2 px-3 border-r border-gray-600 text-center font-mono">100</td>
<td class="py-2 px-3 text-center text-green-400">50 min</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 text-center">3</td>
<td class="py-2 px-3 border-r border-gray-600 text-center">10</td>
<td class="py-2 px-3 border-r border-gray-600 text-center font-mono">1,000</td>
<td class="py-2 px-3 text-center text-yellow-400">8.3 hrs</td>
</tr>
<tr class="border-b border-gray-600">
<td class="py-2 px-3 border-r border-gray-600 text-center">4</td>
<td class="py-2 px-3 border-r border-gray-600 text-center">10</td>
<td class="py-2 px-3 border-r border-gray-600 text-center font-mono">10,000</td>
<td class="py-2 px-3 text-center text-orange-400">3.5 days</td>
</tr>
<tr>
<td class="py-2 px-3 border-r border-gray-600 text-center">5</td>
<td class="py-2 px-3 border-r border-gray-600 text-center">10</td>
<td class="py-2 px-3 border-r border-gray-600 text-center font-mono">100,000</td>
<td class="py-2 px-3 text-center text-red-400 font-bold">34.7 days</td>
</tr>
</tbody>
</table>
</div>

<div class="mt-2 text-xs opacity-70 text-center">
  Formula: combinations = values<sup>hyperparams</sup> &nbsp; | &nbsp; time = combinations x 30 seconds
</div>

<div class="mt-3 p-3 border-l-4 border-orange-500 bg-orange-500/10 text-sm">
  We need smarter strategies than brute force. The rest of this tutorial covers three progressively more intelligent approaches: grid search, random search, and Bayesian optimization.
</div>

---
layout: default
---

# HPO Strategy Overview

<div class="mt-3">
  <!-- Axis labels -->
  <div class="flex justify-between text-xs opacity-50 mb-1 px-1">
    <span>Simple / Manual</span>
    <span>Sophisticated / Automated</span>
  </div>
  <!-- Gradient bar -->
  <div class="relative h-2 rounded-full" style="background: linear-gradient(to right, #64748b 0%, #3b82f6 30%, #3b82f6 60%, #22c55e 100%);">
  </div>
  <!-- Strategy markers -->
  <div class="relative flex justify-between mt-0">
    <div class="flex flex-col items-center" style="width: 25%;">
      <div class="w-3 h-3 rounded-full bg-gray-400 border-2 border-gray-300 -mt-2.5 z-10"></div>
      <div class="text-xs font-bold text-gray-400 mt-1">Manual</div>
    </div>
    <div class="flex flex-col items-center" style="width: 25%;">
      <div class="w-3 h-3 rounded-full bg-blue-500 border-2 border-blue-300 -mt-2.5 z-10"></div>
      <div class="text-xs font-bold text-blue-400 mt-1">Grid Search</div>
    </div>
    <div class="flex flex-col items-center" style="width: 25%;">
      <div class="w-3 h-3 rounded-full bg-blue-500 border-2 border-blue-300 -mt-2.5 z-10"></div>
      <div class="text-xs font-bold text-blue-400 mt-1">Random Search</div>
    </div>
    <div class="flex flex-col items-center" style="width: 25%;">
      <div class="w-3 h-3 rounded-full bg-green-500 border-2 border-green-300 -mt-2.5 z-10"></div>
      <div class="text-xs font-bold text-green-400 mt-1">Bayesian Opt.</div>
    </div>
  </div>
  <!-- Tradeoff annotations -->
  <div class="flex justify-between text-xs mt-1 px-1">
    <span class="text-gray-400/60">More control, less efficient</span>
    <span class="text-green-400/60">Less control, more efficient</span>
  </div>
</div>

<div class="grid grid-cols-4 gap-3 mt-6">

<div class="p-3 border border-gray-500/30 bg-gray-500/5 rounded text-center">
  <div class="text-sm font-bold text-gray-400 mb-2">Manual Tuning</div>
  <div class="text-xs opacity-70">Trial and error based on experience. No guarantees.</div>
</div>

<div class="p-3 border border-blue-500/30 bg-blue-500/5 rounded text-center">
  <div class="text-sm font-bold text-blue-400 mb-2">Grid Search</div>
  <div class="text-xs opacity-70">Tests every combination in a predefined grid. Thorough but slow.</div>
</div>

<div class="p-3 border border-blue-500/30 bg-blue-500/5 rounded text-center">
  <div class="text-sm font-bold text-blue-400 mb-2">Random Search</div>
  <div class="text-xs opacity-70">Samples randomly from the space. More efficient for large spaces.</div>
</div>

<div class="p-3 border border-green-500/30 bg-green-500/5 rounded text-center">
  <div class="text-sm font-bold text-green-400 mb-2">Bayesian Opt.</div>
  <div class="text-xs opacity-70">Builds a model of the objective. Learns from past trials.</div>
</div>

</div>

<div class="mt-3 text-sm opacity-70">
These strategies represent increasing sophistication. Manual tuning relies on intuition alone. Grid and random search are systematic but treat each trial independently. Bayesian optimization uses a model to learn from past trials and focus on promising regions.
</div>

<div class="mt-2 text-xs opacity-70">
Sources: <a href="https://www.jmlr.org/papers/volume13/bergstra12a/bergstra12a.pdf">Bergstra & Bengio, 2012 (JMLR)</a>,
<a href="https://scikit-learn.org/stable/modules/grid_search.html">scikit-learn: Tuning hyper-parameters</a>
</div>

---
layout: default
---

# What We Will Cover

<div class="space-y-5 mt-8">

<div class="flex items-start gap-4">
  <div class="text-2xl font-bold text-blue-400 shrink-0 w-8 text-right">1.</div>
  <div>
    <div class="text-lg font-semibold text-blue-400">Grid Search and Random Search</div>
    <div class="text-sm opacity-70 mt-1">scikit-learn's built-in tools for systematic and sampling-based hyperparameter exploration.</div>
  </div>
</div>

<div class="flex items-start gap-4">
  <div class="text-2xl font-bold text-green-400 shrink-0 w-8 text-right">2.</div>
  <div>
    <div class="text-lg font-semibold text-green-400">Cross-Validation</div>
    <div class="text-sm opacity-70 mt-1">Reliable model evaluation during HPO using K-Fold and stratified splits.</div>
  </div>
</div>

<div class="flex items-start gap-4">
  <div class="text-2xl font-bold text-orange-400 shrink-0 w-8 text-right">3.</div>
  <div>
    <div class="text-lg font-semibold text-orange-400">Bayesian Optimization</div>
    <div class="text-sm opacity-70 mt-1">Intelligent, model-guided search with Optuna that learns from past evaluations.</div>
  </div>
</div>

<div class="flex items-start gap-4">
  <div class="text-2xl font-bold text-purple-400 shrink-0 w-8 text-right">4.</div>
  <div>
    <div class="text-lg font-semibold text-purple-400">Comparison and Best Practices</div>
    <div class="text-sm opacity-70 mt-1">When to use which strategy, and practical guidelines for real projects.</div>
  </div>
</div>

</div>
