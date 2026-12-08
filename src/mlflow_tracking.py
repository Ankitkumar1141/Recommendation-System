import logging
from pathlib import Path
from time import sleep

import mlflow

logger = logging.getLogger("mlflow_tracking")


def configure_mlflow(experiment_name: str = "Recommendation-System"):
    """Configure MLflow to use the project's DagsHub repository with retry and local fallback."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    import dagshub
    from dagshub.common import config as dagshub_config

    dagshub_config.http_timeout = max(getattr(dagshub_config, "http_timeout", 30), 60)

    last_error = None
    for attempt in range(1, 4):
        try:
            dagshub.init(
                repo_owner="Ankitkumar1141",
                repo_name="Recommendation-System",
                mlflow=True,
            )
            mlflow.set_experiment(experiment_name)
            return
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                logger.warning(
                    "DagsHub initialization attempt %d/3 failed (%s); retrying...",
                    attempt,
                    exc,
                )
                sleep(2 * attempt)

    local_mlruns = Path(__file__).resolve().parents[1] / "mlruns"
    logger.warning(
        "DagsHub unreachable after 3 attempts (%s). Falling back to local MLflow at %s",
        last_error,
        local_mlruns,
    )
    mlflow.set_tracking_uri(local_mlruns.as_uri())
    mlflow.set_experiment(experiment_name)


def log_sparse_matrix_metrics(matrix, prefix: str = "matrix") -> None:
    """Log shape, nonzero count, density, and sparsity of a sparse matrix to MLflow."""
    rows, cols = matrix.shape
    total_cells = rows * cols
    nnz = int(matrix.nnz)
    density = float(nnz / total_cells) if total_cells > 0 else 0.0
    mlflow.log_metrics(
        {
            f"{prefix}_rows": int(rows),
            f"{prefix}_cols": int(cols),
            f"{prefix}_nnz": nnz,
            f"{prefix}_density": density,
            f"{prefix}_sparsity": 1.0 - density,
        }
    )
