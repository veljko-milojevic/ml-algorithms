# ML-Projects

A collection of machine-learning coursework projects, each implementing core algorithms from scratch or with scikit-learn and analyzing performance on a small dataset.

## Subprojects

### linear-regression
- **Dataset:** 5-feature regression (`data.csv`).
- **Approach:** Ridge regression with degree-2 polynomial feature expansion; alpha selected via cross-validation.
- **Result:** RMSE ≈ 60.18 on the held-out test set.

### decision-tree-ensemble
- **Dataset:** binary classification (`data_1.csv`, `data_2.csv`).
- **Approach:** correlation-based feature selection + wrapper search; Decision Tree with depth analysis; Random Forest and Gradient Boosting ensembles.
- **Result:** Random Forest and Gradient Boosting both ≈ 80.4% test accuracy.

### gaussian-linear-generative
- **Dataset:** 3-class classification (`multiclass_data.csv`).
- **Approach:** multinomial logistic regression trained with stochastic gradient descent vs. Gaussian Discriminant Analysis (generative).
- **Result:** comparison of discriminative vs. generative behavior on the same data; GDA improves test accuracy on this dataset.

### support-vector-machine
- **Dataset:** 2D binary classification (`svmData.csv`).
- **Approach:** primal and dual SVM formulations; RBF kernel; hyperparameter sweep over C and σ.
- **Result:** primal ≈ 86.2%, dual with RBF ≈ 93.1% test accuracy.

### reinforcement-learning
- **Environment:** custom 5×5 grid world with stochastic transitions and terminal states.
- **Approach:** tabular Q-learning vs. REINFORCE (policy gradient).
- **Result:** Q-learning converges to the optimal policy quickly; REINFORCE is slower but viable; high γ (0.999) yields safer policies.

## How to run

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

Open the notebook inside any subfolder and run cells top to bottom.

## Requirements

See [requirements.txt](requirements.txt).

## License

[MIT](LICENSE)
