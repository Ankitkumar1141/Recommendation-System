import logging
from pathlib import Path

import mlflow

logger = logging.getLogger("mlflow_tracking")


def configure_mlflow(experiment_name: str = "Recommendation-System"):
    """Store MLflow runs in the local repository."""
    database = Path(__file__).resolve().parents[1] / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{database.as_posix()}")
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
