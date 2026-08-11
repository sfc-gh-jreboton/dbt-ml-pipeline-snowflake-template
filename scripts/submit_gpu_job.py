"""
GPU Training Submission Script (run from local machine or CI/CD).

This submits XGBoost GPU training to Snowflake ML Jobs.
The ML Jobs API requires a client-side context (local filesystem) 
and cannot run inside Snowflake's execution context (SPs/dbt models).

Usage:
    python scripts/submit_gpu_job.py

Prerequisites:
    - snow CLI connection configured
    - GPU compute pool exists
    - External Access Integration for PyPI exists
    - train_xgboost_gpu.py uploaded to your ML stage
"""
import os
import sys

from snowflake.snowpark import Session
from snowflake.ml.jobs import submit_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_SCRIPT = os.path.join(SCRIPT_DIR, "train_xgboost_gpu.py")

# -- Replace with your Snowflake object names --
DATABASE = "<YOUR_DATABASE>"
SCHEMA = "<YOUR_SCHEMA>"
COMPUTE_POOL = "<YOUR_GPU_COMPUTE_POOL>"
STAGE_NAME = f"@{DATABASE}.{SCHEMA}.<YOUR_ML_STAGE>"
EAI_NAME = "<YOUR_EAI_NAME>"               # External Access Integration for pip

session = Session.builder.configs({
    "connection_name": "<your_snow_cli_connection>"  # name from ~/.snowflake/connections.toml
}).getOrCreate()
session.use_database(DATABASE)
session.use_schema(SCHEMA)

print("=" * 60)
print("Submitting XGBoost GPU Training as ML Job")
print("=" * 60)
print(f"  Script:        {TRAINING_SCRIPT}")
print(f"  Compute Pool:  {COMPUTE_POOL}")
print(f"  Stage:         {STAGE_NAME}")
print(f"  Database:      {DATABASE}.{SCHEMA}")
print()

job = submit_file(
    TRAINING_SCRIPT,
    COMPUTE_POOL,
    stage_name=STAGE_NAME,
    pip_requirements=["xgboost"],
    external_access_integrations=[EAI_NAME],
    session=session,
)

print(f"Job submitted!")
print(f"  Job ID: {job.id}")
print(f"  Status: {job.status}")
print()

if "--wait" in sys.argv:
    print("Waiting for job to complete...")
    print("(GPU pool startup + training may take several minutes)")
    print()
    job.wait()
    print(f"Final Status: {job.status}")
    if job.status == "DONE":
        print("--- Result ---")
        print(job.result())
    else:
        print("--- Logs ---")
        print(job.get_logs())
else:
    print("Job running asynchronously. Check status with:")
    print(f"  SELECT SYSTEM$GET_JOB_STATUS('{job.id}');")
    print()
    print("Or wait with: python scripts/submit_gpu_job.py --wait")
