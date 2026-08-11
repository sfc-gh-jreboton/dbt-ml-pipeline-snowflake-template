SELECT
    <ENTITY_ID_COLUMN>,
    <LABEL_TIMESTAMP_COLUMN>,
    <LABEL_COLUMN>
FROM {{ source('<your_source_name>', '<LABEL_TABLE>') }}
WHERE <LABEL_TIMESTAMP_COLUMN> <= '{{ var("training_cutoff") }}'
