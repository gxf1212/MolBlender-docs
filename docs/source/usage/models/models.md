# Available Models

MolBlender provides 26 active machine learning models spanning traditional ML to deep learning, automatically matched to your data modality.

## Model Categories

Models are organized by type, performance characteristics, and computational requirements:

| **Category** | **Models** | **Training Speed** | **When to Use** |
|-------------|-----------|-------------------|----------------|
| **Linear** (4) | Ridge, Logistic, LinearSVR, Bayesian | ⚡️ Fastest | Baseline, interpretability, large datasets |

```{note} Lasso and ElasticNet are currently disabled due to poor performance on small datasets (<500 samples). They may be re-enabled for larger datasets in future versions.
```
| **Tree** (3) | RandomForest, ExtraTrees, DecisionTree | ⚡️⚡️ Fast | Good accuracy-speed balance, feature importance |
| **Boosting** (4) | GradientBoosting, XGBoost, LightGBM, AdaBoost | ⚡️⚡️ Fast | Highest accuracy on tabular data |
| **Kernel** (2) | SVM_RBF, KNN | ⚡️⚡️⚡️ Medium | Non-linear patterns, small-medium datasets |
| **Neural** (1) | MLP | ⚡️⚡️⚡️ Medium | Complex non-linear relationships |
| **Deep Learning** (9) | Transformer, CNN, VAE variants | ⚡️⚡️⚡️⚡️ Slow | Raw strings, images, matrices; large datasets |
| **Ensemble** (3) | Bagging, Voting, Stacking | ⚡️⚡️⚡️ Medium | Maximum performance, combining predictions |

## Model-Modality Compatibility Matrix

Different data modalities require specific model types:

| **Data Modality** | **Compatible Models** | **Example Representations** |
|------------------|----------------------|----------------------------|
| **VECTOR** | All traditional ML + VAE | `morgan_fp`, `rdkit_descriptors`, `chemberta_embeddings`, `unimol_cls` |
| **STRING** | Transformers only | `canonical_smiles`, `selfies`, `inchikey` |
| **MATRIX** | CNN + flattened→ML backup | `adjacency_matrix`, `coulomb_matrix` |
| **IMAGE** | CNN + flattened→ML backup | `2d_image`, `3d_conformer_image` |

```{admonition} Automatic Compatibility Checking
:class: tip
MolBlender automatically prevents invalid combinations (e.g., Ridge regression + raw SMILES strings). You don't need to manually check compatibility.
```

## Complete Model Catalog

### Tabular foundation models

`tabpfn`, `tabicl`, `tabfm`, and `tabdpt` are optional downstream estimators
for regression and classification on fixed-width numeric representations.
Request one in an explicit vector `Combination` or use the `tabular_foundation`
model corpus. Each fit creates a fresh context from the current training fold.
These estimators keep pretrained weights frozen. HPO can select inference
settings on validation data without fine-tuning the network.

Install the corresponding extra in the screening environment, for example
`pip install "molblender[tabicl]"`. TabFM requires Python 3.11 or later.
The other three extras require Python 3.10 or later. For GPU runs, use a Torch
build that supports the selected GPU and pass its device to `ResourceConfig`.

The defaults are TabPFN 3.5-Fast, TabICL v2, TabFM 1.1.0 weights, and TabDPT 1.3.
Override TabPFN with `estimator_params={"tabpfn": {"model_version": "v2"}}`
or use `"v3.5"` for the standard variant. MolBlender looks up the pinned revision
in the Hugging Face Hub cache (`HF_HUB_CACHE` if set, otherwise `$HF_HOME/hub`)
and verifies the file's SHA-256. No `checkpoint` path is needed for cached models.

Set `MOLBLENDER_ALLOW_MODEL_DOWNLOAD=1` before running to fetch missing files
from the official Hub repositories for TabICL, TabFM, TabDPT and TabPFN v2.
This does not override `HF_HUB_OFFLINE=1`. TabPFN 3.5 and 3.5-Fast remain
cache-only: obtain their weights through [Prior Labs' official access flow](https://huggingface.co/Prior-Labs/tabpfn_3_5)
and make the pinned snapshot available in the Hub cache. For weights stored
elsewhere, `checkpoint` remains an optional local override; for TabFM, point
it to the task directory containing `config.json` and `model.safetensors`.

The TabFM adapter uses up to 500 features and accepts up to 10 classes. TabDPT
uses its checkpoint's feature limit. On wider inputs, specify
`feature_reduction="pca"` in that model's estimator parameters to fit PCA on the
training fold. Result metadata records checkpoint identity, context size, input
width, PCA width where used, device, and timing for the final holdout model.

| Setting | Models | When to tune |
|---|---|---|
| `n_estimators` | All four | Start here. Coarse, fine and ultrafine grids use 1/2/4, 1/2/4/8 and 1/2/4/8/16 members, respectively. Equal member counts do not imply equal wall time across models. |
| `model_version` | TabPFN | Compare available verified checkpoints at a fixed ensemble size; this changes weights rather than inference budget. |
| `context_size` | TabDPT | Compare a smaller retrieval context with the full training context (`None`). Numeric values must fit in every training fold used for selection. |
| `pca_components` | TabFM, TabDPT | Opt in with `feature_reduction="pca"`. PCA is fitted only on the training fold. The requested width must fit the checkpoint, input width and training row count. With no explicit width, existing behavior is unchanged. |
| `norm_methods` | TabFM, TabICL | Compare the upstream default ensemble of normalizations with only `"none"` or `"power"`; keep member count fixed to isolate this choice. |

Members can use different input transformations with the same frozen weights.
For example, TabFM regression averages predictions across members that can
differ in feature permutation and normalization. Fix the seed and checkpoint
when comparing member counts. Treat device, batch size, CPU threads and
TabICL's KV cache as resource settings rather than accuracy-search axes.
The bounded grids do not change the adapter's untuned defaults. Include your
actual baseline member count explicitly if it lies outside the budget grid.

### Linear Models (4 active models + 2 disabled)

Fast, interpretable models with L1/L2 regularization. Best for baseline performance and large datasets.

**Ridge Regression**
- **Use:** L2 regularization, correlated features
- **Parameters:** `alpha=[0.01, 0.1, 1.0, 10.0, 100.0]`
- **Tasks:** Regression
- **Scaling:** Required
- **Time:** <1 second per fold

**Lasso Regression** ⚠️ *Disabled by default*
- **Status:** Currently disabled due to poor performance on small datasets (Pearson R = 0.00)
- **Use:** L1 regularization, feature selection
- **When to Re-enable:** Large datasets (>1000 samples) where feature selection is beneficial
- **Parameters:** `alpha=[0.01, 0.1, 1.0, 10.0]`
- **Tasks:** Regression
- **Scaling:** Required
- **Time:** <1 second per fold

**ElasticNet** ⚠️ *Disabled by default*
- **Status:** Currently disabled due to poor performance on small datasets (Pearson R ≈ 0.00)
- **Use:** Combined L1+L2, balanced feature selection
- **When to Re-enable:** Large datasets (>1000 samples) where elastic net regularization is beneficial
- **Parameters:** `alpha=[0.01, 0.1, 1.0]`, `l1_ratio=[0.1, 0.5, 0.9]`
- **Tasks:** Regression
- **Scaling:** Required
- **Time:** <1 second per fold

**Logistic Regression**
- **Use:** Binary/multiclass classification baseline
- **Parameters:** `C=[0.01, 0.1, 1.0, 10.0]`, `penalty=['l1', 'l2']`
- **Tasks:** Classification
- **Scaling:** Required
- **Time:** <2 seconds per fold

**LinearSVR**
- **Use:** Support vector regression, linear kernel
- **Parameters:** `C=[0.1, 1.0, 10.0]`, `epsilon=[0.01, 0.1, 1.0]`
- **Tasks:** Regression
- **Scaling:** Required
- **Time:** 2-5 seconds per fold

**Bayesian Ridge**
- **Use:** Probabilistic predictions with uncertainty
- **Parameters:** `alpha_1=[1e-6, 1e-5]`, `alpha_2=[1e-6, 1e-5]`
- **Tasks:** Regression
- **Scaling:** Required
- **Time:** <2 seconds per fold

### Tree-Based Models (3 models)

Excellent accuracy-speed balance with built-in feature importance. No scaling required.

**Random Forest** ⭐ *Recommended*
- **Use:** General-purpose, robust to outliers
- **Parameters:** `n_estimators=[50, 100, 200]`, `max_depth=[5, 10, None]`, `min_samples_split=[2, 5]`
- **Grid combinations:** 18 variants
- **Tasks:** Regression, Classification
- **Scaling:** Not required
- **Feature importance:** Yes
- **Time:** 5-15 seconds per fold
- **Memory:** 50-200 MB

**Extra Trees**
- **Use:** Faster than RF, good for large datasets
- **Parameters:** `n_estimators=[50, 100, 200]`, `max_depth=[5, 10, None]`
- **Tasks:** Regression, Classification
- **Scaling:** Not required
- **Time:** 3-10 seconds per fold

**Decision Tree**
- **Use:** Maximum interpretability, visualization
- **Parameters:** `max_depth=[3, 5, 10, 20]`, `min_samples_split=[2, 5, 10]`
- **Tasks:** Regression, Classification
- **Scaling:** Not required
- **Time:** <2 seconds per fold

### Boosting Models (4 models)

Highest accuracy on structured data. Sequential ensemble methods.

**XGBoost** ⭐ *Recommended*
- **Use:** Best overall performance on tabular data
- **Parameters:** `n_estimators=[100, 200]`, `learning_rate=[0.01, 0.1]`, `max_depth=[3, 6]`, `subsample=[0.8, 1.0]`
- **Grid combinations:** 16 variants
- **Tasks:** Regression, Classification
- **Scaling:** Not required
- **Feature importance:** Yes
- **Time:** 10-30 seconds per fold
- **Memory:** 100-400 MB

**LightGBM**
- **Use:** Fast gradient boosting, large datasets
- **Parameters:** `n_estimators=[100, 200]`, `learning_rate=[0.01, 0.1]`, `num_leaves=[31, 63]`
- **Tasks:** Regression, Classification
- **Scaling:** Not required
- **Time:** 5-20 seconds per fold

**Gradient Boosting**
- **Use:** sklearn implementation, stable
- **Parameters:** `n_estimators=[100, 200]`, `learning_rate=[0.01, 0.1]`, `max_depth=[3, 5]`
- **Tasks:** Regression, Classification
- **Scaling:** Not required
- **Time:** 15-45 seconds per fold

**AdaBoost**
- **Use:** Boosting weak learners
- **Parameters:** `n_estimators=[50, 100, 200]`, `learning_rate=[0.1, 0.5, 1.0]`
- **Tasks:** Regression, Classification
- **Scaling:** Not required
- **Time:** 10-30 seconds per fold

### Kernel Methods (2 models)

Non-linear pattern recognition with kernel tricks.

**SVM (RBF Kernel)**
- **Use:** Non-linear relationships, medium datasets
- **Parameters:** `C=[0.1, 1.0, 10.0]`, `gamma=['scale', 'auto', 0.001, 0.01]`
- **Grid combinations:** 12 variants
- **Tasks:** Regression, Classification
- **Scaling:** Required
- **Time:** 30-120 seconds per fold
- **Memory:** Scales with dataset size (O(n²))

**K-Nearest Neighbors (KNN)**
- **Use:** Instance-based learning, simple baseline
- **Parameters:** `n_neighbors=[3, 5, 7, 10]`, `weights=['uniform', 'distance']`, `p=[1, 2]`
- **Tasks:** Regression, Classification
- **Scaling:** Required
- **Time:** Fast training, slow prediction
- **Memory:** Stores entire dataset

### Neural Networks (1 model)

Multi-layer perceptron for complex non-linear patterns.

**MLP (Multi-Layer Perceptron)**
- **Use:** Complex non-linear relationships on vectors
- **Parameters:** `hidden_layer_sizes=[(100,), (100, 50), (200,)]`, `learning_rate_init=[0.001, 0.01]`, `alpha=[0.0001, 0.001]`
- **Grid combinations:** 18 variants
- **Tasks:** Regression, Classification
- **Scaling:** Required
- **Time:** 60-180 seconds per fold
- **Memory:** 200-500 MB

### Deep Learning Models (9 models)

Advanced neural architectures for raw strings, images, and matrices.

**CUDA fallback policy**
- If a CUDA error occurs during training, MolBlender falls back to CPU only when effective CPU cores ≥ 32.
- If fewer cores are available, the error is raised (no silent fallback).

**Transformer (Small)**
- **Use:** Raw SMILES/SELFIES strings, pre-training
- **Parameters:** `max_length=[256, 512]`, `learning_rate=[1e-4, 5e-5]`, `num_layers=[4, 6]`
- **Input:** STRING modality only
- **Tasks:** Regression, Classification
- **Time:** 10-30 minutes per fold
- **Memory:** 2-4 GB
- **GPU:** Highly recommended

**Transformer (Medium)**
- **Use:** Larger model capacity for complex patterns
- **Parameters:** `max_length=[512, 1024]`, `learning_rate=[1e-4, 5e-5]`, `num_layers=[8, 12]`
- **Input:** STRING modality only
- **Time:** 20-60 minutes per fold
- **Memory:** 4-8 GB
- **GPU:** Required

**Matrix CNN** ⭐ *For adjacency/Coulomb matrices*
- **Use:** 2D molecular matrices (adjacency, Coulomb)
- **Parameters:** `learning_rate=[0.001, 0.01]`, `dropout=[0.2, 0.3, 0.5]`, `filters=[32, 64]`
- **Input:** MATRIX modality only
- **Tasks:** Regression, Classification
- **Time:** 5-15 minutes per fold
- **Memory:** 1-3 GB
- **GPU:** Recommended

**Matrix CNN (Small)**
- **Use:** Faster CNN for matrices, fewer parameters
- **Parameters:** `learning_rate=[0.001, 0.01]`, `dropout=[0.2, 0.5]`
- **Input:** MATRIX modality only
- **Time:** 3-10 minutes per fold

**Image CNN** ⭐ *For 2D/3D molecular images*
- **Use:** Molecular structure images
- **Parameters:** `learning_rate=[0.001, 0.01]`, `dropout=[0.2, 0.3, 0.5]`
- **Input:** IMAGE modality only
- **Tasks:** Regression, Classification
- **Time:** 5-15 minutes per fold
- **Memory:** 1-3 GB
- **GPU:** Recommended

**Image CNN (Small)**
- **Use:** Faster CNN for images
- **Parameters:** `learning_rate=[0.001, 0.01]`
- **Input:** IMAGE modality only
- **Time:** 3-10 minutes per fold

**VAE (Variational Autoencoder)** - 3 variants
- **Use:** Deep learning backup for fingerprints, unsupervised feature learning
- **Variants:**
  - `vae_latent_64`: 64-dim latent space
  - `vae_latent_128`: 128-dim latent space (default)
  - `vae_latent_256`: 256-dim latent space
- **Input:** VECTOR modality (fingerprints, descriptors)
- **Parameters:** `learning_rate=[0.001, 0.01]`, `beta=[0.5, 1.0]` (KL divergence weight)
- **Tasks:** Regression (via latent space)
- **Time:** 10-20 minutes per fold
- **Memory:** 500 MB - 2 GB
- **GPU:** Optional but faster

### Ensemble Methods (3 models)

Combine multiple models for improved performance.

**Bagging**
- **Use:** Reduce variance by bootstrap aggregation
- **Parameters:** `n_estimators=[10, 50, 100]`, `max_samples=[0.5, 1.0]`
- **Tasks:** Regression, Classification
- **Time:** Depends on base estimator

**Voting Regressor/Classifier**
- **Use:** Average predictions from multiple models
- **Parameters:** Custom base estimators, `weights`
- **Tasks:** Regression, Classification
- **Time:** Sum of all base estimators

**Stacking**
- **Use:** Meta-learning over base models
- **Parameters:** Base estimators, `final_estimator`
- **Tasks:** Regression, Classification
- **Time:** Sum of base + meta-estimator training

## Resource Requirements

### LIGHT Tasks (Parallel Combination Execution)

Models execute in parallel across different representation combinations:

**Models:** Ridge, RandomForest, XGBoost, LightGBM, SVM, KNN, Logistic, LinearSVR, Bayesian Ridge

**Resource Profile:**
- CPU: Uses all available cores (16 cores = 16 parallel combinations)
- Memory: 50-400 MB per combination
- Time: 1-60 seconds per combination
- GPU: Not used

**Example:** With 16 cores and 20 fingerprint+ML combinations, all 16 cores process different combinations simultaneously.

### HEAVY Tasks (Sequential + Internal Parallelism)

Models execute sequentially with internal multi-core/GPU parallelism:

**Models:** Transformer, Matrix CNN, Image CNN, MLP, VAE

**Resource Profile:**
- CPU: Fewer parallel jobs (16 cores = 2-4 jobs × 4-8 cores each)
- Memory: 1-8 GB per model
- Time: 3-60 minutes per model
- GPU: 4-12 GB VRAM (highly recommended)

**Example:** With 1 GPU, transformers run sequentially, each using the full GPU.

## Model Selection Guide

### By Use Case

**Quick Exploration (<5 minutes)**
- RandomForest, XGBoost, Ridge

**Production Deployment**
- XGBoost, LightGBM, RandomForest (fast prediction)

**Maximum Accuracy (unlimited time)**
- XGBoost, Transformer, Ensemble methods

**Interpretability Priority**
- Ridge, Bayesian Ridge, DecisionTree, RandomForest (feature importance)

**Limited Memory (<2GB)**
- Ridge, DecisionTree, Bayesian Ridge

**Large Datasets (>100K molecules)**
- LightGBM, ExtraTrees, SGDRegressor

**Raw SMILES Strings**
- Transformer (only option for STRING modality)

### By Data Type

**Fingerprints (VECTOR):** XGBoost > RandomForest > Ridge
**Descriptors (VECTOR):** XGBoost > Ridge > Bayesian Ridge
**Pre-computed Embeddings (VECTOR):** RandomForest > XGBoost > SVM
**Raw SMILES (STRING):** Transformer Small/Medium
**Adjacency Matrices (MATRIX):** Matrix CNN > Flattened + XGBoost
**Molecular Images (IMAGE):** Image CNN > Flattened + RandomForest

## Parameter Grid Philosophy

All models include scientifically-informed parameter grids:

- **Coarse grids** with 2-5 values per parameter
- **Logarithmic scales** for alpha, C, learning_rate
- **Linear scales** for tree depth, n_estimators
- **Total combinations** typically 5-20 per model

```python
# Example: XGBoost parameter grid
{
    'n_estimators': [100, 200],          # 2 values
    'learning_rate': [0.01, 0.1],        # 2 values
    'max_depth': [3, 6],                 # 2 values
    'subsample': [0.8, 1.0]              # 2 values
}
# Total: 2×2×2×2 = 16 combinations tested via cross-validation
```

## Next Steps

- **Run screening**: {doc}`screening` - Use these models with `universal_screen()`
- **View results**: {doc}`results` - Access model performance and predictions
- **Dashboard**: {doc}`../dashboard/index` - Compare model performance interactively
