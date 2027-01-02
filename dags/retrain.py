"""On demand (`make retrain MODEL=kt`): train and register the result as @challenger.

Going live stays a separate, explicit step: `make promote MODEL=kt`.
"""

from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

PYTHON = "/opt/prizma/.venv/bin/python"

with DAG(
    dag_id="retrain",
    description="Train one model and register it as @challenger",
    schedule=None,
    start_date=datetime(2027, 1, 1),
    catchup=False,
    max_active_runs=1,
    params={"model": Param("kt", enum=["dikw", "kt", "grade", "review"])},
    tags=["prizma"],
) as dag:
    # The model name comes from the enum above, never free text in a shell command.
    train = BashOperator(
        task_id="train",
        bash_command=(
            'if [ "$MODEL" = dikw ]; then set -- prizma_ml.train;'
            ' else set -- "prizma_ml.$MODEL" train; fi;'
            f' exec {PYTHON} -m "$@"'
        ),
        env={"MODEL": "{{ params.model }}"},
        append_env=True,
    )
    register = BashOperator(
        task_id="register_challenger",
        bash_command=f'{PYTHON} -m prizma_ml.registry register --model "$MODEL"',
        env={"MODEL": "{{ params.model }}"},
        append_env=True,
    )
    train >> register
