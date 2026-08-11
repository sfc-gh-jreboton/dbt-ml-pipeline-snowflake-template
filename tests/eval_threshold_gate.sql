-- Quality gate: fails if the model did NOT pass the evaluation threshold.
-- When this test returns rows, dbt marks the run as failed.

SELECT
    MODEL_VERSION,
    EVAL_AUC,
    THRESHOLD_USED,
    STATUS
FROM {{ ref('train_model') }}
WHERE PASSED_THRESHOLD = FALSE
