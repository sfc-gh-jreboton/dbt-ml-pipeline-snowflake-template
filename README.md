# ML Classification Pipeline (dbt on Snowflake)

End-to-end ML pipeline for predictive classification using dbt as the orchestration layer, Snowflake Dynamic Tables for real-time featurization, and GPU ML Jobs for model training.

## Architecture

```
Source Tables (streaming or batch)
    |
    |-- <SENSOR_TABLE>              (raw measurements/readings)
    +-- <LABEL_TABLE>               (ground truth classifications)
            |
            v
+--- Dynamic Table -----------------------------------------------+
|  <AGGREGATED_FEATURES_TABLE> (1-min lag)                        |
|  Windowed aggregations: avg, max, stddev, trend                 |
+-----------------------------------------------------------------+
            |
            v
+--- dbt Pipeline (3 independent sub-DAGs) -----------------------+
|                                                                  |
|  tag:features       tag:training         tag:inference           |
|  +------------+     +---------------+    +---------------+       |
|  |stg_labels  |     |train_model    |    |predictions    |       |
|  |stg_measures|     |(ML Job ->     |    |(incremental)  |       |
|  |training_   |     | GPU pool)     |    |MODEL()!       |       |
|  |features    |     |               |    |PREDICT        |       |
|  +------------+     +---------------+    +---------------+       |
|                           |                                      |
|                           v                                      |
|                    Model Registry                                |
|                    (<YOUR_MODEL_NAME>)                            |
+------------------------------------------------------------------+
```

## Prerequisites

- Snowflake account with privileges to create databases, schemas, warehouses, compute pools
- `snow` CLI installed (v3.15+)
- Source tables populated with measurement and label data
- Docker (only if using streaming ingestion)

## Quick Start

### 1. Run infrastructure setup

```sql
-- Execute in Snowsight or via snow CLI:
snow sql -c <connection> -f setup.sql
```

This creates: database, schemas, warehouse, Dynamic Table, GPU compute pool, ML Job stage, PyPI access integration, training stored procedure, and scheduled tasks.

### 2. Upload GPU training script to stage

```bash
snow stage copy scripts/train_xgboost_gpu.py \
  @<YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_ML_STAGE>/ \
  -c <connection> --overwrite
```

### 3. Deploy the dbt project

```bash
snow dbt deploy <YOUR_DBT_PROJECT_NAME> \
  --source . \
  --database <YOUR_DATABASE> \
  --schema <YOUR_SCHEMA> \
  -c <connection>
```

### 4. Run features (builds training data)

```bash
snow dbt execute -c <connection> \
  --database <YOUR_DATABASE> --schema <YOUR_SCHEMA> \
  <YOUR_DBT_PROJECT_NAME> run --select "tag:features"
```

### 5. Train initial model

Option A - CPU (warehouse, ~2.5 min):
```sql
CALL <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_TRAINING_PROCEDURE>();
```

Option B - GPU (compute pool, fire-and-forget):
```bash
python scripts/submit_gpu_job.py
```

### 6. Run inference

```bash
snow dbt execute -c <connection> \
  --database <YOUR_DATABASE> --schema <YOUR_SCHEMA> \
  <YOUR_DBT_PROJECT_NAME> run --select "tag:inference"
```

## Sub-DAGs

The pipeline is split into three independent sub-DAGs that can run together or separately:

| Sub-DAG | Tag | Models | Schedule | Purpose |
|---------|-----|--------|----------|---------|
| Features | `tag:features` | stg_labels, stg_measurements, training_features | Hourly | Refresh feature matrix |
| Training | `tag:training` | train_model | Weekly | Submit XGBoost GPU training job |
| Inference | `tag:inference` | predictions | Every 5 min | Score new data incrementally |

Run all at once:
```bash
snow dbt execute ... <YOUR_DBT_PROJECT_NAME> build
```

## Project Structure

```
.
|-- dbt_project.yml              # Project config, vars, materializations
|-- profiles.yml                 # Snowflake connection settings
|-- setup.sql                    # Infrastructure DDL (run first)
|-- models/
|   |-- sources.yml              # Source table definitions
|   |-- schema.yml               # Model docs + tests
|   |-- staging/
|   |   |-- stg_labels.sql           # Filtered labels (view)
|   |   +-- stg_measurements.sql     # Raw readings pass-through (view)
|   |-- training/
|   |   |-- training_features.sql    # Feature engineering (table)
|   |   +-- train_model.py           # XGBoost training (Python model)
|   +-- inference/
|       +-- predictions.sql          # Incremental scoring (incremental)
|-- tests/
|   +-- eval_threshold_gate.sql  # Quality gate
+-- scripts/
    |-- train_xgboost_gpu.py     # XGBoost GPU script (runs on compute pool)
    +-- submit_gpu_job.py        # Local client-side job submitter
```

## Key Concepts

### Incremental Inference
The `predictions` model only scores rows newer than its last run. Each execution processes only new entities rather than re-scoring the full dataset.

### Fire-and-Forget Training
The `train_model` Python model trains XGBoost and registers to the Model Registry if the quality threshold is met. For GPU training, use `submit_gpu_job.py` which submits to a GPU compute pool and returns immediately.

### Model Registry as Contract
The `predictions` model calls `MODEL(<YOUR_MODEL_NAME>)!PREDICT()` which always resolves to the registered default version. Training publishes new versions independently - no coupling between training and inference execution.

## Configuration

### Variables (override at runtime)

| Variable | Default | Purpose |
|----------|---------|---------|
| `training_cutoff` | `2026-07-20` | Only use labels before this date for training |
| `eval_threshold` | `0.50` | Minimum F1 score to pass quality gate |

Override via CLI:
```bash
snow dbt execute ... run --vars '{"training_cutoff": "2026-08-01"}'
```

Override via SQL:
```sql
EXECUTE DBT PROJECT <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_DBT_PROJECT_NAME>
  ARGS = 'run --vars ''{"training_cutoff": "2026-08-01"}''';
```

## Monitoring

Check training model status:
```sql
SELECT * FROM <YOUR_DATABASE>.<YOUR_SCHEMA>.TRAIN_MODEL;
```

Check Dynamic Table health:
```sql
SHOW DYNAMIC TABLES IN SCHEMA <YOUR_DATABASE>.<YOUR_SCHEMA>;
```

Check prediction distribution:
```sql
SELECT PREDICTED_LABEL, COUNT(*), ROUND(AVG(PREDICT_PROBA_POSITIVE), 3)
FROM <YOUR_DATABASE>.<YOUR_SCHEMA>.PREDICTIONS
GROUP BY PREDICTED_LABEL;
```

## Placeholder Reference

When adapting this template, replace these placeholders throughout all files:

| Placeholder | Description | Example |
|-------------|-------------|---------|
| `<YOUR_DATABASE>` | Target Snowflake database | `MANUFACTURING_ML` |
| `<YOUR_SCHEMA>` | Target schema | `QUALITY_PIPELINE` |
| `<YOUR_WAREHOUSE>` | Warehouse for execution | `ML_WH` |
| `<YOUR_ROLE>` | Role with required privileges | `ML_ENGINEER` |
| `<your_dbt_project_name>` | dbt project identifier | `quality_classifier` |
| `<your_source_name>` | dbt source logical name | `factory_data` |
| `<YOUR_MODEL_NAME>` | Model Registry model name | `QUALITY_MODEL` |
| `<YOUR_GPU_COMPUTE_POOL>` | GPU pool for training | `GPU_TRAINING_POOL` |
| `<YOUR_ML_STAGE>` | Stage for training scripts | `ML_SCRIPTS_STAGE` |
| `<YOUR_EAI_NAME>` | External Access Integration | `PYPI_ACCESS` |
| `<YOUR_TRAINING_PROCEDURE>` | Stored proc for CPU training | `TRAIN_MODEL_CPU` |
| `<your_snow_cli_connection>` | snow CLI connection name | `my_sf_connection` |
| `<LABEL_TABLE>` | Table with ground truth labels | `TEST_RESULTS` |
| `<SENSOR_TABLE>` | Table with raw measurements | `SENSOR_READINGS` |
| `<AGGREGATED_FEATURES_TABLE>` | Dynamic Table with features | `REALTIME_FEATURES` |
| `<ENTITY_ID_COLUMN>` | Unique ID column for items | `SERIAL_NUMBER` |
| `<LABEL_TIMESTAMP_COLUMN>` | When the label was recorded | `TEST_DATE` |
| `<LABEL_COLUMN>` | Classification target column | `RESULT` |
| `<READING_TIMESTAMP_COLUMN>` | When measurement was taken | `MEASURED_AT` |
| `<CATEGORY_COLUMN>` | Categorical grouping field | `PRODUCT_LINE` |
| `<NUMERIC_FEATURE_1>` | Primary numeric measurement | `VIBRATION_HZ` |
| `<NUMERIC_FEATURE_2>` | Secondary numeric measurement | `TEMPERATURE_C` |
| `<NUMERIC_FEATURE_3>` | Tertiary numeric measurement | `PRESSURE_KPA` |
| `<POSITIVE_LABEL>` | Value representing positive class | `FAIL` |
