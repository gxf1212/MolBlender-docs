# Command Line Interface (CLI)

MolBlender provides a powerful command-line interface for common operations like launching dashboards, managing screening results, and merging databases.

## Installation

Make sure MolBlender is installed in your environment:

```bash
cd /path/to/MolBlender
pip install -e .
```

## Available Commands

### 1. `molblender view` - Launch Interactive Dashboard

Start a web-based dashboard to explore screening results.

```bash
# Basic usage
molblender view /path/to/screening_results

# Custom port
molblender view ./screening_output --port 8503
```

**Features**:
- Interactive charts for performance analysis
- Model ranking and comparison
- Hyperparameter visualization
- Download results as CSV

---

### 2. `molblender merge_session` - Merge Database Sessions

Merge multiple sessions **within a single database file** into one unified result.

```bash
# Analyze database
molblender merge_session ./screening_results.db

# Merge sessions in-place
molblender merge_session ./screening_results.db --in-place

# Export merged results to JSON
molblender merge_session ./screening_results.db --output merged.json

# Export to new database
molblender merge_session ./screening_results.db --output screening_merged.db
```

**Options**:
- `--in-place`: Merge sessions directly in the original database
- `--output, -o`: Output file path (.json, .db, .sqlite, .sqlite3)
- `--remove-duplicates`: Remove duplicates by model + representation + params (default: True)
- `--keep-duplicates`: Keep all records including duplicates

**When to use**:
- Clean up duplicate entries from multiple runs
- Consolidate results from different sessions in the same database file
- Prepare database for dashboard analysis

---

### 3. `molblender merge_databases` - Merge Multiple Database Files ⭐ NEW

Build a single aggregate screening session from compatible databases. Each input session must be a verified screening session with matching dataset, target column, task, metric, and data, cohort, and split fingerprints. The merger checks those fields before reading result and HPO trial records, using the same read-only SQLite snapshot for both steps.

```bash
# Merge two databases
molblender merge_databases \
    screening_results_old.db \
    screening_results_new.db \
    --output screening_merged.db

# Merge multiple databases
molblender merge_databases \
    db_vector.db \
    db_string.db \
    db_matrix.db \
    db_image.db \
    --output screening_complete.db
```

**Options**:
- `--output, -o`: Output database file path (required)
- `--keep-duplicates`: Skip the optional best-score deduplication pass. Database-level result identities still enforce uniqueness.
- `--keep-invalid`: Keep entries with NaN/invalid scores (default: remove them)
- `--preserve-sessions`: Copy each session and its records into the output database. This mode retains all rows, including failed results and trials, and accepts standalone `hpo_only` sessions.

**Features**:
- **Automatic Deduplication**: Removes duplicates by `model_name + representation_name + params` (preserves HPO variants)
- **Best Score Retention**: When duplicates exist, keeps the result with best score
- **Invalid Data Filtering**: Removes entries with NaN/invalid scores automatically
- **Source Provenance**: Records the source databases and sessions in the new aggregate session. Copied HPO trial records carry their original database, session, and trial number.

#### Merge with session preservation

```bash
molblender merge_databases --preserve-sessions screening.db hpo.db -o experiments.db
```

The default mode builds one aggregate and requires compatible screening sessions. With `--preserve-sessions`, the output retains session kinds, the original splits, predictions, trials, and Stage 1 result links. Different metrics or datasets can coexist because each session remains distinct. The mode works with supported MolBlender database layouts, including older inputs missing optional columns.

The `merge_origins` table maps output IDs to their original database and IDs. Colliding session and search IDs are reassigned as needed, and internal links are updated. Explicit references to the original source database retain their recorded values. The merge reads from SQLite snapshots and publishes the output after integrity and foreign-key checks.

**When to use**:
- **Merge interrupted + resumed screenings**: Combine results from a failed run and a resumed run
- **Consolidate compatible modality-specific screenings**: Aggregate results evaluated on the same cohort and split
- **Clean up test runs**: Remove duplicates from multiple test screenings
- **Prepare for dashboard**: Create one clean database for visualization

**Example Workflow**:
```bash
# Scenario: You ran screening 3 times with different settings
# Run 1: Only fingerprints (interrupted at 50%)
# Run 2: Only fingerprints (completed)
# Run 3: All modalities (completed)

# Merge all three databases
molblender merge_databases \
    run1_screening_partial.db \
    run2_fingerprints_complete.db \
    run3_all_modalities.db \
    --output final_merged.db

# Now view merged results
molblender view ./final_merged.db
```

---

### 4. `molblender calculate_metrics` - Pre-Calculate Metrics ⭐ NEW

Pre-calculate missing regression metrics (pearson_r, rmse, mae, etc.) from predictions in database.

```bash
# Calculate metrics for database
molblender calculate_metrics ./screening_results.db

# Custom batch size
molblender calculate_metrics ./screening_results.db --batch-size 500
```

**Options**:
- `--batch-size`: Number of rows to update per transaction (default: 1000)

**Features**:
- **Performance Optimization**: Pre-calculates metrics to speed up Dashboard loading
- **Automatic Detection**: Only processes rows with missing metrics
- **Batch Processing**: Efficiently updates database in configurable batches
- **Format Support**: Handles both dict and array prediction formats
- **Progress Tracking**: Displays progress bar during calculation

**When to use**:
- **Before Dashboard Launch**: Run on large databases (>100K results) to improve loading speed
- **After HPO Completion**: Calculate metrics for all hyperparameter optimization results
- **Database Migration**: Update old databases to include all_metrics field

**Example**:
```bash
# Scenario: HPO completed with 200K results
# Dashboard is slow because metrics calculated on-demand

# Pre-calculate all metrics (takes 2-5 minutes)
molblender calculate_metrics screening_hpo_results.db

# Now dashboard loads instantly
molblender view ./screening_hpo_results.db
```

---

### 5. `molblender info` - Show Package Information

Display version and installation information.

```bash
molblender info
```

### 6. Pretrained Model Assets

`model-doctor` reports runtime requirements and which snapshot files are present. Use `model-fetch` to download a supported model's pinned assets into `HF_HUB_CACHE` or, by default, `$HF_HOME/hub`.

```bash
molblender model-doctor
MOLBLENDER_ALLOW_MODEL_DOWNLOAD=1 molblender model-fetch molencoder-mean
```

For assets with a pinned SHA-256, `model-fetch` checks the cached file, downloads a replacement if the checksum differs, and verifies the result. Use `--force` to refresh the selected snapshot.

### 7. Prepare Numeric Vectors Across Python Environments

Use a trusted local JSON plan. Each candidate runs in a separate interpreter.
Paths are relative to the plan file and support exported environment variables.
`cache_dir` is for representation artifacts, not model weights. Workers inherit
`TORCH_HOME`, `HF_HOME` and `HF_HUB_CACHE` (default: `$HF_HOME/hub`).

```json
{
  "csv": "molecules.csv",
  "input_column": "smiles",
  "id_column": "compound",
  "cache_dir": "native_cache",
  "profiles": {
    "gpu": {"python": "$ENCODER_PYTHON", "device": "cuda:0", "timeout_s": 3600}
  },
  "candidates": [
    {"name": "morgan_fp_r2_2048"},
    {"name": "molencoder-mean", "profile": "gpu", "kwargs": {"batch_size": 8}}
  ]
}
```

```bash
molblender model-doctor --plan vectors.json --smoke
molblender prepare-vectors --plan vectors.json
```

The doctor checks backend imports, declared assets and device availability.
`--smoke` bypasses vector caches for the first and longest input. STR-Bamba
checks the entire cohort for unsupported tokens before inference. Preparation
uses the exact dataset and producer parameters to resume completed candidates.
Each command reports one JSON object per candidate and exits nonzero if any
candidate fails. Successful artifacts remain available for separate evaluation.
Profiles can add a list of `pythonpath` directories and worker-only
`runtime_paths` for `TRITON_LIBCUDA_PATH` and `TRITON_CACHE_DIR`.

```python
from molblender.data.vector_plan import run_vector_plan

for result in run_vector_plan("vectors.json"):
    if result["ok"]:
        dataset.load_precomputed_representation(
            result["name"], result["artifact"], expected_params=result["params"]
        )
    else:
        print(result)
```

---

## Common Workflows

### Workflow 1: Resume Interrupted Screening

```bash
# First run (interrupted)
python run_screening.py --disable-gpu
# → Creates screening_results.db with 500 results

# Resume and merge
python run_screening.py --disable-gpu --skip-existing
# → Creates screening_results_new.db with 800 results (500 old + 300 new)

# Merge databases
molblender merge_databases \
    screening_results.db \
    screening_results_new.db \
    --output screening_final.db

# View final results
molblender view ./screening_final.db
```

### Workflow 2: Combine Multi-Modality Screenings

```bash
# Run each modality separately
python screen_vector.py --output db_vector.db
python screen_string.py --output db_string.db
python screen_matrix.py --output db_matrix.db
python screen_image.py --output db_image.db

# Merge all databases
molblender merge_databases \
    db_vector.db \
    db_string.db \
    db_matrix.db \
    db_image.db \
    --output db_complete.db

# Analyze complete results
molblender view ./db_complete.db
```

### Workflow 3: Clean Duplicate Entries

```bash
# Check database before cleaning
molblender merge_session ./screening_results.db

# Clean duplicates in-place
molblender merge_session ./screening_results.db --in-place

# Or export cleaned version
molblender merge_session ./screening_results.db \
    --output screening_cleaned.db
```

---

## Troubleshooting

### Error: "Database file not found"
```bash
# Check if database exists
ls -lh screening_results.db

# Use correct path
molblender merge_databases screening_results.db --output merged.db
```

### Error: "No results found"
```bash
# Verify database has results
sqlite3 screening_results.db "SELECT COUNT(*) FROM model_results;"

# If empty, screening may have failed - check logs
tail -100 screening.log
```

### Error: "Table screening_sessions already exists"
```bash
# Delete old merged database and retry
rm screening_merged.db
molblender merge_databases db1.db db2.db --output screening_merged.db
```

---

## Best Practices

1. **Backup Before Merging**: Always backup original databases before merge operations
   ```bash
   cp screening_results.db screening_results_backup.db
   ```

2. **Verify Merged Results**: Check the merged database before using it
   ```bash
   molblender merge_session screening_merged.db
   ```

3. **Keep Good Records**: Maintain clear naming conventions for databases
   - `screening_results_YYYYMMDD.db`: Date-stamped results
   - `screening_VECTOR.db`, `screening_STRING.db`: Modality-specific
   - `screening_partial.db`, `screening_complete.db`: Status indicators

4. **Use `--skip-existing` for Resumes**: When re-running screening, use `--skip-existing` to avoid recomputing
   ```bash
   python run_screening.py --skip-existing
   ```

5. **Monitor Database Size**: Large databases (>500MB) may slow down merge operations
   ```bash
   # Check database size
   ls -lh screening_results.db
   ```

---

## See Also

- [Dashboard Documentation](../dashboard/index) - Visualize merged results
- [Model Screening Guide](../models/index) - Learn about screening workflows
- [Data Handling Guide](../data/index) - Dataset preparation tips
