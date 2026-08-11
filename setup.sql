-- =============================================================================
-- ML Pipeline - Infrastructure Setup
-- =============================================================================
-- Run this script before deploying the dbt project.
-- Prerequisites: Role with CREATE privileges, data already loaded in source tables.
-- =============================================================================

USE ROLE <YOUR_ROLE>;  -- e.g. ACCOUNTADMIN or a custom role with required privileges

-- =============================================================================
-- 1. Database, Schema, Warehouse
-- =============================================================================

CREATE DATABASE IF NOT EXISTS <YOUR_DATABASE>;             -- database for the ML pipeline
CREATE SCHEMA IF NOT EXISTS <YOUR_DATABASE>.<YOUR_SCHEMA>; -- schema for models and source tables

CREATE WAREHOUSE IF NOT EXISTS <YOUR_WAREHOUSE>
    WAREHOUSE_SIZE = 'XSMALL'
    AUTO_SUSPEND = 60
    AUTO_RESUME = TRUE;

-- =============================================================================
-- 2. Source Tables (must be populated with your data)
-- =============================================================================
-- Replace column names and types with your actual source schema.

CREATE TABLE IF NOT EXISTS <YOUR_DATABASE>.<YOUR_SCHEMA>.<LABEL_TABLE> (
    <ENTITY_ID_COLUMN> VARCHAR(16),          -- unique identifier for each item/unit
    <LABEL_TIMESTAMP_COLUMN> TIMESTAMP_NTZ,  -- when the label/test was recorded
    <LABEL_COLUMN> VARCHAR(3)                -- ground truth classification (e.g. OK/NOK, PASS/FAIL)
);

CREATE TABLE IF NOT EXISTS <YOUR_DATABASE>.<YOUR_SCHEMA>.<SENSOR_TABLE> (
    <ENTITY_ID_COLUMN> VARCHAR(16),          -- FK to label table
    <READING_TIMESTAMP_COLUMN> TIMESTAMP_NTZ,-- when the measurement was taken
    <CATEGORY_COLUMN> VARCHAR(4),            -- categorical grouping (e.g. product model, line ID)
    <NUMERIC_FEATURE_1> NUMBER(6,3),         -- primary numeric measurement
    <NUMERIC_FEATURE_2> NUMBER(7,3),         -- secondary numeric measurement
    <NUMERIC_FEATURE_3> NUMBER(5,3)          -- tertiary numeric measurement (add more as needed)
);

-- =============================================================================
-- 3. Dynamic Table: Real-Time Feature Aggregation (1-min lag)
-- =============================================================================
-- Aggregates raw sensor readings into statistical features per entity.
-- Adjust the GROUP BY, aggregation columns, and TARGET_LAG to your use case.

CREATE OR REPLACE DYNAMIC TABLE <YOUR_DATABASE>.<YOUR_SCHEMA>.<AGGREGATED_FEATURES_TABLE>
    TARGET_LAG = '1 minute'
    REFRESH_MODE = AUTO
    INITIALIZE = ON_CREATE
    WAREHOUSE = <YOUR_WAREHOUSE>
AS
SELECT 
    <ENTITY_ID_COLUMN>,
    <CATEGORY_COLUMN>,
    MIN(<READING_TIMESTAMP_COLUMN>) AS WINDOW_START,
    MAX(<READING_TIMESTAMP_COLUMN>) AS WINDOW_END,
    COUNT(*) AS READING_COUNT,
    ROUND(AVG(<NUMERIC_FEATURE_1>), 3) AS AVG_FEATURE_1,
    ROUND(MAX(<NUMERIC_FEATURE_1>), 3) AS MAX_FEATURE_1,
    ROUND(STDDEV(<NUMERIC_FEATURE_1>), 3) AS STDDEV_FEATURE_1,
    ROUND(AVG(<NUMERIC_FEATURE_2>), 3) AS AVG_FEATURE_2,
    ROUND(MAX(<NUMERIC_FEATURE_2>), 3) AS MAX_FEATURE_2,
    ROUND(STDDEV(<NUMERIC_FEATURE_2>), 3) AS STDDEV_FEATURE_2,
    ROUND(AVG(<NUMERIC_FEATURE_3>), 3) AS AVG_FEATURE_3,
    ROUND(MAX(<NUMERIC_FEATURE_3>), 3) AS MAX_FEATURE_3,
    ROUND(STDDEV(<NUMERIC_FEATURE_3>), 3) AS STDDEV_FEATURE_3,
    -- Optional: trend/slope features over time
    ROUND(REGR_SLOPE(<NUMERIC_FEATURE_1>, DATEDIFF('second', '2026-01-01', <READING_TIMESTAMP_COLUMN>)), 6) AS FEATURE_1_TREND,
    ROUND(REGR_SLOPE(<NUMERIC_FEATURE_2>, DATEDIFF('second', '2026-01-01', <READING_TIMESTAMP_COLUMN>)), 6) AS FEATURE_2_TREND
FROM <YOUR_DATABASE>.<YOUR_SCHEMA>.<SENSOR_TABLE>
GROUP BY <ENTITY_ID_COLUMN>, <CATEGORY_COLUMN>;

-- =============================================================================
-- 4. GPU Compute Pool (for ML Job training)
-- =============================================================================

CREATE COMPUTE POOL IF NOT EXISTS <YOUR_GPU_COMPUTE_POOL>
    MIN_NODES = 1
    MAX_NODES = 1
    INSTANCE_FAMILY = GPU_NV_S
    AUTO_SUSPEND_SECS = 600
    AUTO_RESUME = TRUE;

-- =============================================================================
-- 5. ML Job Stage (holds training scripts)
-- =============================================================================

CREATE STAGE IF NOT EXISTS <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_ML_STAGE>;

-- Upload the training script after creating the stage:
-- PUT file://scripts/train_xgboost_gpu.py @<YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_ML_STAGE>/ AUTO_COMPRESS=FALSE OVERWRITE=TRUE;

-- =============================================================================
-- 6. PyPI External Access Integration (for pip installs in ML Jobs)
-- =============================================================================

CREATE OR REPLACE NETWORK RULE <YOUR_DATABASE>.<YOUR_SCHEMA>.PYPI_EGRESS
    MODE = EGRESS
    TYPE = HOST_PORT
    VALUE_LIST = ('pypi.org:443', 'files.pythonhosted.org:443');

CREATE OR REPLACE EXTERNAL ACCESS INTEGRATION <YOUR_EAI_NAME>
    ALLOWED_NETWORK_RULES = (<YOUR_DATABASE>.<YOUR_SCHEMA>.PYPI_EGRESS)
    ENABLED = TRUE;

-- =============================================================================
-- 7. Initial Model Training (creates model in Model Registry)
-- =============================================================================
-- The predictions model calls MODEL(<YOUR_MODEL_NAME>)!PREDICT(), so a model
-- must be registered before inference can run.
--
-- Option A: Use the stored procedure (CPU, warehouse-based):

CREATE OR REPLACE PROCEDURE <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_TRAINING_PROCEDURE>()
    RETURNS VARCHAR
    LANGUAGE PYTHON
    RUNTIME_VERSION = '3.11'
    PACKAGES = ('snowflake-snowpark-python', 'snowflake-ml-python>=1.6.2', 'scikit-learn')
    HANDLER = 'main'
    EXECUTE AS CALLER
AS
$$
def main(session):
    from snowflake.ml.registry import Registry
    from snowflake.ml.modeling.ensemble import RandomForestClassifier
    from snowflake.ml.modeling.preprocessing import OrdinalEncoder
    from snowflake.ml.modeling.pipeline import Pipeline
    from snowflake.ml.modeling.metrics import accuracy_score, f1_score
    from snowflake.ml.model import task as ml_task
    from snowflake.ml.model.volatility import Volatility
    from snowflake.snowpark import functions as F
    from datetime import datetime

    # -- Replace with your training features table reference --
    train_df = session.table("<YOUR_DATABASE>.<YOUR_SCHEMA>.TRAINING_FEATURES")

    # -- Replace with your actual feature and label column names --
    FEATURE_COLS = [
        "<CATEGORY_COLUMN>",
        "AVG_FEATURE_1", "MAX_FEATURE_1", "STDDEV_FEATURE_1",
        "AVG_FEATURE_2", "MAX_FEATURE_2", "STDDEV_FEATURE_2",
        "AVG_FEATURE_3", "MAX_FEATURE_3", "STDDEV_FEATURE_3",
        "READING_COUNT",
    ]
    LABEL_COL = "<LABEL_COLUMN>"  # the classification target

    train_set, test_set = train_df.random_split([0.8, 0.2], seed=42)

    model = Pipeline(steps=[
        ("encoder", OrdinalEncoder(
            input_cols=["<CATEGORY_COLUMN>"],
            output_cols=["<CATEGORY_COLUMN>_ENC"]
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42,
            input_cols=["<CATEGORY_COLUMN>_ENC",
                        "AVG_FEATURE_1", "MAX_FEATURE_1", "STDDEV_FEATURE_1",
                        "AVG_FEATURE_2", "MAX_FEATURE_2", "STDDEV_FEATURE_2",
                        "AVG_FEATURE_3", "MAX_FEATURE_3", "STDDEV_FEATURE_3",
                        "READING_COUNT"],
            label_cols=[LABEL_COL],
            output_cols=["PREDICTED_LABEL"],
        )),
    ])
    model.fit(train_set)

    predictions = model.predict(test_set)
    accuracy = accuracy_score(df=predictions, y_true_col_names=[LABEL_COL], y_pred_col_names=["PREDICTED_LABEL"])
    f1 = f1_score(df=predictions, y_true_col_names=[LABEL_COL], y_pred_col_names=["PREDICTED_LABEL"], pos_label="NOK")

    reg = Registry(session=session, database_name="<YOUR_DATABASE>", schema_name="<YOUR_SCHEMA>")
    version_tag = "V" + datetime.now().strftime("%Y%m%d_%H%M")

    reg.log_model(
        model, model_name="<YOUR_MODEL_NAME>", version_name=version_tag,
        conda_dependencies=["scikit-learn"],
        comment=f"RF classifier {version_tag} | Acc: {accuracy:.3f} | F1: {f1:.3f}",
        metrics={"accuracy": round(accuracy, 4), "f1_score": round(f1, 4)},
        sample_input_data=train_set.select(FEATURE_COLS),
        task=ml_task.Task.TABULAR_BINARY_CLASSIFICATION,
        target_platforms=["WAREHOUSE"],
        options={"volatility": Volatility.IMMUTABLE},
    )

    return f"Model registered: <YOUR_MODEL_NAME> {version_tag} | Accuracy: {accuracy:.4f} | F1: {f1:.4f}"
$$;

-- Run initial training (requires TRAINING_FEATURES table to exist first):
-- 1. Deploy and run the dbt features sub-DAG first:
--    snow dbt execute ... run --select tag:features
-- 2. Then train:
--    CALL <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_TRAINING_PROCEDURE>();

-- Option B: Submit GPU training (after uploading script to stage):
-- snow dbt execute ... run --select submit_gpu_training

-- =============================================================================
-- 8. Scheduled Tasks (optional - create after full pipeline is validated)
-- =============================================================================

CREATE OR REPLACE TASK <YOUR_DATABASE>.<YOUR_SCHEMA>.DBT_FEATURES_HOURLY
    WAREHOUSE = <YOUR_WAREHOUSE>
    SCHEDULE = 'USING CRON 0 * * * * UTC'
    COMMENT = 'Hourly feature refresh'
AS
EXECUTE DBT PROJECT <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_DBT_PROJECT_NAME>
    ARGS = 'run --select tag:features';

CREATE OR REPLACE TASK <YOUR_DATABASE>.<YOUR_SCHEMA>.DBT_TRAINING_WEEKLY
    WAREHOUSE = <YOUR_WAREHOUSE>
    SCHEDULE = 'USING CRON 0 3 * * 0 America/Chicago'
    COMMENT = 'Weekly model retrain'
AS
EXECUTE DBT PROJECT <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_DBT_PROJECT_NAME>
    ARGS = 'run --select tag:training';

CREATE OR REPLACE TASK <YOUR_DATABASE>.<YOUR_SCHEMA>.DBT_INFERENCE_5MIN
    WAREHOUSE = <YOUR_WAREHOUSE>
    SCHEDULE = '5 MINUTE'
    COMMENT = 'Incremental inference scoring'
AS
EXECUTE DBT PROJECT <YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_DBT_PROJECT_NAME>
    ARGS = 'run --select tag:inference';

-- Resume tasks when ready:
-- ALTER TASK <YOUR_DATABASE>.<YOUR_SCHEMA>.DBT_FEATURES_HOURLY RESUME;
-- ALTER TASK <YOUR_DATABASE>.<YOUR_SCHEMA>.DBT_TRAINING_WEEKLY RESUME;
-- ALTER TASK <YOUR_DATABASE>.<YOUR_SCHEMA>.DBT_INFERENCE_5MIN RESUME;
