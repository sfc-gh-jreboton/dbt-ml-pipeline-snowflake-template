from datetime import datetime


def model(dbt, session):
    """
    Train XGBoost classifier on warehouse using raw xgboost (no Snowflake ML wrappers).
    Pulls data to pandas, trains in-process, registers to Model Registry.
    """
    dbt.config(
        materialized="table",
        packages=["snowflake-ml-python>=1.6.2", "xgboost", "scikit-learn"],
        tags=["training"],
    )

    from snowflake.ml.registry import Registry
    from xgboost import XGBClassifier
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.pipeline import Pipeline as SkPipeline
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    import numpy as np
    import pandas as pd

    # -- Replace with your actual feature column names --
    FEATURE_COLS = [
        "<CATEGORY_COLUMN>",          # categorical grouping field
        "AVG_FEATURE_1", "MAX_FEATURE_1", "STDDEV_FEATURE_1",
        "AVG_FEATURE_2", "MAX_FEATURE_2", "STDDEV_FEATURE_2",
        "AVG_FEATURE_3", "MAX_FEATURE_3", "STDDEV_FEATURE_3",
        "READING_COUNT",
    ]
    LABEL_COL = "<LABEL_COLUMN>"      # the classification target column
    POSITIVE_CLASS = "<POSITIVE_LABEL>"  # the label value representing the "positive" class (e.g. "NOK", "FAIL")
    F1_THRESHOLD = 0.50

    # Pull training data to pandas
    train_df = dbt.ref("training_features")
    pdf = train_df.select(FEATURE_COLS + [LABEL_COL]).to_pandas()

    X = pdf[FEATURE_COLS].copy()
    y = (pdf[LABEL_COL] == POSITIVE_CLASS).astype(int)

    # Train/test split
    np.random.seed(42)
    idx = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    X_train, X_test = X.iloc[idx[:split]], X.iloc[idx[split:]]
    y_train, y_test = y.iloc[idx[:split]], y.iloc[idx[split:]]

    # Handle class imbalance
    pos = y_train.sum()
    neg = len(y_train) - pos
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    # Build sklearn pipeline (OrdinalEncoder for categorical col + XGBClassifier)
    pipeline = SkPipeline([
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            scale_pos_weight=scale_pos_weight,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )),
    ])
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    accuracy = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, pos_label=1))
    auc = float(roc_auc_score(y_test, y_proba))

    version_tag = "V" + datetime.now().strftime("%Y%m%d_%H%M")
    passed = bool(f1 >= F1_THRESHOLD)
    status = "REGISTERED" if passed else "BELOW_THRESHOLD"

    if passed:
        reg = Registry(session=session, database_name="<YOUR_DATABASE>", schema_name="<YOUR_SCHEMA>")
        sample_input = X_train.head(10)

        reg.log_model(
            pipeline,
            model_name="<YOUR_MODEL_NAME>",   # name in the Model Registry
            version_name=version_tag,
            conda_dependencies=["scikit-learn", "xgboost"],
            comment=f"XGBoost sklearn pipeline {version_tag} | AUC: {auc:.3f} | F1: {f1:.3f}",
            metrics={"accuracy": accuracy, "f1_score": f1, "auc": auc},
            sample_input_data=sample_input,
        )

    result = session.create_dataframe(
        [[version_tag, accuracy, f1, auc, passed, F1_THRESHOLD,
          len(X_train), len(X_test), status]],
        schema=["MODEL_VERSION", "ACCURACY", "F1_NOK", "AUC",
                "PASSED_THRESHOLD", "THRESHOLD_USED",
                "TRAINING_ROWS", "TEST_ROWS", "STATUS"],
    )

    return result
