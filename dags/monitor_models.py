"""Daily: join late labels, measure drift and delayed quality, propose a retrain.

It never promotes: a person runs `make retrain` and `make promote`. Each task runs in the ML
environment of the image, apart from Airflow's own packages.
"""

from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

MONITOR = "/opt/prizma/.venv/bin/python -m prizma_ml.monitor"

with DAG(
    dag_id="monitor_models",
    description="Delayed labels, drift, retrain proposal",
    schedule="0 3 * * *",
    start_date=datetime(2027, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2)},
    tags=["prizma"],
) as dag:
    labels = BashOperator(task_id="join_delayed_labels", bash_command=f"{MONITOR} labels")
    check = BashOperator(task_id="check_drift", bash_command=f"{MONITOR} check")
    propose = BashOperator(task_id="propose_retrain", bash_command=f"{MONITOR} propose")
    labels >> check >> propose
