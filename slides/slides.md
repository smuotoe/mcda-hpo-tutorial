---
theme: default
title: "Hyperparameter Optimization"
info: |
  ## MCDA 5511: Hyperparameter Optimization
  scikit-learn & Optuna
author: Somto Muotoe
keywords: python,hyperparameter-optimization,scikit-learn,optuna,machine-learning
drawings:
  persist: false
transition: slide-left
mdc: true
layout: cover
background: /images/00-title.jpg
class: text-center
---

<style scoped>
h1 {
  text-shadow: 2px 2px 8px rgba(0, 0, 0, 0.8), 0 0 20px rgba(0, 0, 0, 0.6);
}
@media print {
  h1 {
    text-shadow: 2px 2px 6px rgba(0, 0, 0, 0.9) !important;
  }
}
</style>

<div class="absolute inset-0 bg-black/60"></div>

<div class="relative z-10">

<div class="text-xs uppercase tracking-[0.3em] opacity-70 mb-4">MCDA 5511 TUTORIAL</div>

<h1 class="!text-5xl font-bold tracking-tight !leading-tight text-white">Hyperparameter Optimization</h1>

<p class="text-xl opacity-90 mt-4 text-white">scikit-learn & Optuna</p>

<div class="mt-10 space-y-2">
  <div class="text-lg font-medium text-white">Somto Muotoe</div>
  <div class="text-base opacity-80 text-white">February 2026</div>
</div>

</div>

---
layout: default
---

# What You Will Learn

<div class="grid grid-cols-3 gap-8 mt-10">

<div class="text-center p-6 border rounded border-blue-500/30 bg-blue-500/5">
  <div class="text-3xl font-bold text-blue-400 mb-3">G / R</div>
  <h3 class="text-lg font-semibold text-blue-400">Grid & Random Search</h3>
  <p class="text-sm opacity-70 mt-2">Exhaustive and sampling-based strategies with scikit-learn</p>
</div>

<div class="text-center p-6 border rounded border-green-500/30 bg-green-500/5">
  <div class="text-3xl font-bold text-green-400 mb-3">K-Fold</div>
  <h3 class="text-lg font-semibold text-green-400">Cross-Validation</h3>
  <p class="text-sm opacity-70 mt-2">Reliable evaluation with K-Fold and stratified splits</p>
</div>

<div class="text-center p-6 border rounded border-orange-500/30 bg-orange-500/5">
  <div class="text-3xl font-bold text-orange-400 mb-3">Bayes</div>
  <h3 class="text-lg font-semibold text-orange-400">Bayesian Optimization</h3>
  <p class="text-sm opacity-70 mt-2">Intelligent, model-guided search with Optuna</p>
</div>

</div>

<div class="mt-10 text-center text-sm opacity-70">
By the end, you will know how to systematically find optimal hyperparameters for any model.
</div>

---
src: ./01-introduction.md
---

---
src: ./02-grid-random-search.md
---

---
src: ./03-cross-validation.md
---

---
src: ./04-bayesian-optimization.md
---

---
src: ./05-summary.md
---

---
layout: image-right
image: /images/06-closing.jpg
backgroundSize: cover
class: flex flex-col justify-center
---

# What We Covered

<div class="space-y-4 mt-6">

<div class="flex items-start gap-3">
  <span class="text-blue-400 font-bold text-lg shrink-0">1.</span>
  <div>
    <span class="font-semibold text-blue-400">Grid & Random Search</span>
    <span class="text-sm opacity-70"> -- systematic and sampling-based exploration of hyperparameter spaces</span>
  </div>
</div>

<div class="flex items-start gap-3">
  <span class="text-green-400 font-bold text-lg shrink-0">2.</span>
  <div>
    <span class="font-semibold text-green-400">Cross-Validation</span>
    <span class="text-sm opacity-70"> -- robust evaluation to avoid overfitting to a single train/test split</span>
  </div>
</div>

<div class="flex items-start gap-3">
  <span class="text-orange-400 font-bold text-lg shrink-0">3.</span>
  <div>
    <span class="font-semibold text-orange-400">Bayesian Optimization</span>
    <span class="text-sm opacity-70"> -- intelligent, model-guided search that learns from previous trials</span>
  </div>
</div>

</div>

<div class="mt-8 p-3 border rounded border-yellow-500/30 bg-yellow-500/5">
  <p class="text-sm font-medium">Before class: Try the exercises in the notebook.</p>
</div>

<div class="mt-6 text-xs opacity-50">
somto.muotoe@smu.ca
</div>
