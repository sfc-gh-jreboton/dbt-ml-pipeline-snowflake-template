import json
import os
from snowflake.snowpark import Session
from snowflake.ml.modeling.distributors.xgboost import XGBEstimator, XGBScalingConfig
from snowflake.ml.data.data_connector import DataConnector
from snowflake.ml.registry import Registry
import pandas as pd
import datetime

session = Session.builder.getOrCreate()

# -- Replace with your Snowflake object names --
DATABASE = "<YOUR_DATABASE>"
SCHEMA = "<YOUR_SCHEMA>"
TRAINING_TABLE = f"{DATABASE}.{SCHEMA}.TRAINING_FEATURES"  # table with pre-computed features

# -- Replace with your actual feature column names --
INPUT_COLS = [
    "AVG_FEATURE_1", "MAX_FEATURE_1", "STDDEV_FEATURE_1",
    "AVG_FEATURE_2", "MAX_FEATURE_2", "STDDEV_FEATURE_2",
    "AVG_FEATURE_3", "MAX_FEATURE_3", "STDDEV_FEATURE_3",
    "FEATURE_1_TREND", "FEATURE_2_TREND",
    "READING_COUNT",
]
LABEL_COL = "<LABEL_COLUMN>"                # classification target column
POSITIVE_CLASS = "<POSITIVE_LABEL>"         # e.g. "NOK", "FAIL"
MODEL_NAME = "<YOUR_MODEL_NAME>"            # name in Model Registry

print("=" * 60)
print("XGBoost Distributed GPU Training (ML Job)")
print(f"Database: {DATABASE}.{SCHEMA}")
print("=" * 60)

raw_df = session.table(TRAINING_TABLE).select(INPUT_COLS + [LABEL_COL])
total = raw_df.count()
pos_count = raw_df.filter(raw_df[LABEL_COL] == POSITIVE_CLASS).count()
neg_count = total - pos_count
scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
print(f"\nData: {total:,} rows | Negative={neg_count:,} | Positive={pos_count:,}")
print(f"scale_pos_weight: {scale_pos_weight:.2f}")

df = raw_df.with_column(LABEL_COL, (raw_df[LABEL_COL] == POSITIVE_CLASS).cast("int"))

train_df = df.sample(frac=0.8)
eval_df = df.subtract(train_df)
print(f"Train: {train_df.count():,} | Eval: {eval_df.count():,}")

train_connector = DataConnector.from_dataframe(train_df)
eval_connector = DataConnector.from_dataframe(eval_df)

params = {
    "objective": "binary:logistic",
    "eval_metric": ["auc", "logloss"],
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "scale_pos_weight": scale_pos_weight,
    "tree_method": "hist",
    "device": "cuda",
    "num_boost_round": 500,
    "early_stopping_rounds": 25,
}

print(f"\nTraining XGBoost with distributed GPU...")
print(f"  Params: max_depth={params['max_depth']}, lr={params['learning_rate']}, rounds={params['num_boost_round']}")

estimator = XGBEstimator(
    params=params,
    scaling_config=XGBScalingConfig(
        num_workers=-1,
        use_gpu=True,
    ),
)

booster = estimator.fit(
    dataset=train_connector,
    input_cols=INPUT_COLS,
    label_col=LABEL_COL,
    eval_set=eval_connector,
    verbose_eval=50,
)

eval_results = estimator.get_eval_results()
eval_auc = float(eval_results.get("eval", {}).get("auc", [0])[-1])
eval_logloss = float(eval_results.get("eval", {}).get("logloss", [0])[-1])
train_auc = float(eval_results.get("train", {}).get("auc", [0])[-1])

print(f"\n{'─' * 40}")
print(f"Training Results:")
print(f"  Train AUC:     {train_auc:.4f}")
print(f"  Eval AUC:      {eval_auc:.4f}")
print(f"  Eval LogLoss:  {eval_logloss:.4f}")

importance = booster.get_score(importance_type="gain")
sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
print(f"\nFeature Importance (gain):")
for feat, score in sorted_importance:
    print(f"  {feat:15s}: {score:.2f}")

output_dir = os.environ.get("MLRS_STAGE_RESULT_PATH", "/tmp")
model_path = os.path.join(output_dir, "xgb_model.ubj")
booster.save_model(model_path)
print(f"\nModel saved: {model_path}")

AUC_THRESHOLD = 0.80
if eval_auc >= AUC_THRESHOLD:
    print(f"\nQuality gate PASSED (AUC {eval_auc:.4f} >= {AUC_THRESHOLD})")
    print(f"Registering model to {DATABASE}.{SCHEMA}...")

    reg = Registry(session=session, database_name=DATABASE, schema_name=SCHEMA)
    sample_input = pd.DataFrame({col: [0.0] for col in INPUT_COLS})
    version_name = f"GPU_V_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    mv = reg.log_model(
        model=booster,
        model_name=MODEL_NAME,
        version_name=version_name,
        metrics={"eval_auc": eval_auc, "eval_logloss": eval_logloss, "train_auc": train_auc},
        sample_input_data=sample_input,
        comment=f"XGBoost GPU ML Job. AUC={eval_auc:.4f}",
    )
    print(f"  Registered: {MODEL_NAME}/{version_name}")
else:
    print(f"\nQuality gate FAILED (AUC {eval_auc:.4f} < {AUC_THRESHOLD})")
    print("Model NOT registered.")

metrics = {
    "eval_auc": eval_auc,
    "eval_logloss": eval_logloss,
    "train_auc": train_auc,
    "scale_pos_weight": scale_pos_weight,
    "n_train": int(train_df.count()),
    "n_eval": int(eval_df.count()),
    "top_features": sorted_importance,
    "passed_gate": eval_auc >= AUC_THRESHOLD,
}

metrics_path = os.path.join(output_dir, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

__return__ = json.dumps(metrics)
print(f"\n{'=' * 60}")
print("ML Job complete.")
