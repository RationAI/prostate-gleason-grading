# Prostate Gleason Grading

A machine learning framework for automated prostate cancer detection and Gleason grading on Whole Slide Images (WSIs). This repository implements both tile-level supervised learning and slide-level weakly supervised Multiple Instance Learning (MIL) pipelines using foundation model embeddings (such as Virchow2).

## 🚀 Key Features

* **Foundation Model Embeddings:** Extracts and processes dense tile-level representations using **Virchow2**.
* **Multiple Instance Learning (MIL) & Tile-Level Modeling:**
  * **ABMIL** (Attention-Based Multiple Instance Learning)
  * **ACMIL** (Attention-Challenging Multiple Instance Learning)
  * **Tile-Level Classification** with configurable optimizers (`AdamW`, `L-BFGS`) and custom slide-level aggregators (e.g., max pooling, top-$k$ pooling, pattern sum, tumor-weighted pattern sum).
* **Comprehensive Preprocessing Pipeline:** End-to-end utilities for dataset preparation, Gleason pattern mask extraction, quality control filtering, embedding computation, and stratified dataset splitting.
* **Interpretability & Visualization:** Built-in callbacks to generate spatial probability heatmaps, attention maps, classification masks, and detailed prediction tables.
* **Modular Configuration & Tracking:** Powered by **Hydra** for composable experiment configurations and **MLflow** for experiment tracking.

---

## 📁 Repository Structure

```text
prostate-gleason-grading/
├── configs/                  # Hydra configuration files
│   ├── callbacks/            # Aggregators, heatmaps, checkpointing, and prediction tables
│   ├── data/                 # Dataset definitions (e.g., MMCI, Radboud)
│   ├── datamodule/           # PyTorch Lightning DataModules, samplers, and label mappings
│   ├── experiment/           # Pre-configured training, and evaluation runs
│   ├── hydra/                # Hydra runtime and logging settings
│   ├── logger/               # MLflow logger configuration
│   ├── model/                # Model architectures (ABMIL, ACMIL, tile classifiers)
│   └── preprocessing/        # Configs for individual preprocessing steps
├── ml/                       # Core machine learning source code
│   ├── aggregators/          # Slide-level binary and Gleason score aggregators
│   ├── callbacks/            # Custom PyTorch Lightning callbacks (heatmaps, tables)
│   ├── datamodule/           # Bag and sample datasets, stratified samplers
│   ├── modeling/             # PyTorch Lightning modules, attention layers, decode heads
│   └── __main__.py           # Main entry point for training and evaluation
├── preprocessing/            # Standalone scripts for WSI tiling, mask & embedding prep
├── pyproject.toml            # Project metadata and dependencies
└── uv.lock                   # Locked dependency versions for reproducible environments
```

---

## 🛠️ Installation

This project uses [`uv`](https://github.com/astral-sh/uv) for fast and reproducible Python dependency management.

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd prostate-gleason-grading
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```
   *(Alternatively, activate your virtual environment and install via `pip install -e .`)*

---

## ⚙️ Usage

All pipelines are managed via **Hydra**, allowing you to run pre-defined experiments or override specific parameters directly from the command line.

### 1. Data Preprocessing
Run preprocessing scripts to prepare datasets, extract Gleason pattern annotations, compute Virchow2 embeddings, and split data:

```bash
uv run python -m preprocessing.prepare_dataset
uv run python -m preprocessing.compute_embeddings
uv run python -m preprocessing.split_dataset
```
*(Refer to `configs/preprocessing/` and `configs/experiment/preprocessing/` for specific pipeline parameters.)*

### 2. Model Training & Evaluation
Use the `ml` module to launch training or evaluation experiments defined under `configs/experiment/training_and_evaluation/`:

```bash
# Train a model using the default configuration
uv run python -m ml

# Run a specific experiment (e.g., Virchow2 training)
uv run python -m ml experiment=training_and_evaluation/virchow2/train

# Evaluate an ABMIL or ACMIL model
uv run python -m ml experiment=training_and_evaluation/virchow2/abmil_evaluation
uv run python -m ml experiment=training_and_evaluation/virchow2/acmil_evaluation
```

### 3. Generating Heatmaps & Aggregations
Run evaluation pipelines configured with heatmap and aggregation callbacks to produce WSI-level predictions and visual overlays:

```bash
# Generate spatial attention and probability heatmaps
uv run python -m ml experiment=training_and_evaluation/virchow2/heatmaps

# Run slide-level Gleason aggregation
uv run python -m ml experiment=training_and_evaluation/virchow2/radboud_gleason_aggregation
```

---

## 🧪 Code Quality & Linting

This repository enforces code formatting, linting, and static type checking via **Ruff** and **Mypy** (configured in `.ruff.toml`, `.mypy.ini`, and `.github/workflows/python-lint.yml`):

```bash
# Run linter and formatter checks
uv run ruff check .

# Run static type checking
uv run mypy .
```

---

## 📄 License

This project is licensed under the terms specified in the [LICENSE](LICENSE) file.