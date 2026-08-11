{{
    config(
        materialized='table',
        tags=['features']
    )
}}

SELECT
    labels.<ENTITY_ID_COLUMN>,
    labels.<LABEL_TIMESTAMP_COLUMN>,
    labels.<LABEL_COLUMN>,
    readings.<CATEGORY_COLUMN>,
    COUNT(readings.<READING_TIMESTAMP_COLUMN>) AS READING_COUNT,
    ROUND(AVG(readings.<NUMERIC_FEATURE_1>), 3) AS AVG_FEATURE_1,
    ROUND(MAX(readings.<NUMERIC_FEATURE_1>), 3) AS MAX_FEATURE_1,
    ROUND(STDDEV(readings.<NUMERIC_FEATURE_1>), 3) AS STDDEV_FEATURE_1,
    ROUND(AVG(readings.<NUMERIC_FEATURE_2>), 3) AS AVG_FEATURE_2,
    ROUND(MAX(readings.<NUMERIC_FEATURE_2>), 3) AS MAX_FEATURE_2,
    ROUND(STDDEV(readings.<NUMERIC_FEATURE_2>), 3) AS STDDEV_FEATURE_2,
    ROUND(AVG(readings.<NUMERIC_FEATURE_3>), 3) AS AVG_FEATURE_3,
    ROUND(MAX(readings.<NUMERIC_FEATURE_3>), 3) AS MAX_FEATURE_3,
    ROUND(STDDEV(readings.<NUMERIC_FEATURE_3>), 3) AS STDDEV_FEATURE_3,
    -- Optional: trend/slope features
    ROUND(REGR_SLOPE(readings.<NUMERIC_FEATURE_1>, DATEDIFF('second', labels.<LABEL_TIMESTAMP_COLUMN>, readings.<READING_TIMESTAMP_COLUMN>)), 6) AS FEATURE_1_TREND,
    ROUND(REGR_SLOPE(readings.<NUMERIC_FEATURE_2>, DATEDIFF('second', labels.<LABEL_TIMESTAMP_COLUMN>, readings.<READING_TIMESTAMP_COLUMN>)), 6) AS FEATURE_2_TREND
FROM {{ ref('stg_labels') }} labels
JOIN {{ ref('stg_measurements') }} readings
    ON labels.<ENTITY_ID_COLUMN> = readings.<ENTITY_ID_COLUMN>
GROUP BY
    labels.<ENTITY_ID_COLUMN>,
    labels.<LABEL_TIMESTAMP_COLUMN>,
    labels.<LABEL_COLUMN>,
    readings.<CATEGORY_COLUMN>
