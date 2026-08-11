{{
    config(
        materialized='incremental',
        unique_key=['<ENTITY_ID_COLUMN>']
    )
}}

SELECT
    f.<ENTITY_ID_COLUMN>,
    f.<CATEGORY_COLUMN>,
    f.WINDOW_START,
    f.WINDOW_END,
    f.READING_COUNT,
    f.AVG_FEATURE_1,
    f.MAX_FEATURE_1,
    f.STDDEV_FEATURE_1,
    f.AVG_FEATURE_2,
    f.MAX_FEATURE_2,
    f.STDDEV_FEATURE_2,
    f.AVG_FEATURE_3,
    f.MAX_FEATURE_3,
    f.STDDEV_FEATURE_3,
    f.FEATURE_1_TREND,
    f.FEATURE_2_TREND,
    -- Call the registered model for prediction
    MODEL(<YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_MODEL_NAME>)!PREDICT(
        f.<CATEGORY_COLUMN>,
        f.AVG_FEATURE_1, f.MAX_FEATURE_1, f.STDDEV_FEATURE_1,
        f.AVG_FEATURE_2, f.MAX_FEATURE_2, f.STDDEV_FEATURE_2,
        f.AVG_FEATURE_3, f.MAX_FEATURE_3, f.STDDEV_FEATURE_3,
        f.READING_COUNT
    ):"PREDICTED_LABEL"::VARCHAR AS PREDICTED_LABEL,
    -- Call the registered model for probability score
    MODEL(<YOUR_DATABASE>.<YOUR_SCHEMA>.<YOUR_MODEL_NAME>)!PREDICT_PROBA(
        f.<CATEGORY_COLUMN>,
        f.AVG_FEATURE_1, f.MAX_FEATURE_1, f.STDDEV_FEATURE_1,
        f.AVG_FEATURE_2, f.MAX_FEATURE_2, f.STDDEV_FEATURE_2,
        f.AVG_FEATURE_3, f.MAX_FEATURE_3, f.STDDEV_FEATURE_3,
        f.READING_COUNT
    ):"PREDICT_PROBA_POSITIVE"::FLOAT AS PREDICT_PROBA_POSITIVE,
    CURRENT_TIMESTAMP() AS SCORED_AT
FROM {{ source('<your_source_name>', '<AGGREGATED_FEATURES_TABLE>') }} f

{% if is_incremental() %}
WHERE f.WINDOW_END > (SELECT MAX(WINDOW_END) FROM {{ this }})
{% endif %}
