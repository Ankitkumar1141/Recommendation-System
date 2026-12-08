import logging
from time import perf_counter

import mlflow
import pandas as pd
from data_cleaning import data_for_content_filtering
from content_based_filtering import transform_data, save_transformed_data

if __package__:
    from .mlflow_tracking import configure_mlflow, log_sparse_matrix_metrics
else:
    from mlflow_tracking import configure_mlflow, log_sparse_matrix_metrics

# path of filtered data
filtered_data_path = "data/collab_filtered_data.csv"

# save path
save_path = "data/transformed_hybrid_data.npz"
logger = logging.getLogger("transform_filtered_data")


def main(data_path, save_path):
    started = perf_counter()
    with mlflow.start_run(run_name="transform_filtered_data"):
        mlflow.set_tag("stage", "transform_filtered_data")
        mlflow.log_params(
            {
                "input_path": str(data_path),
                "output_path": str(save_path),
            }
        )

        logger.info("Loading the filtered music catalog from %s", data_path)
        filtered_data = pd.read_csv(data_path)
        logger.info("Loaded %s tracks and %s columns", f"{len(filtered_data):,}", filtered_data.shape[1])

        logger.info("Selecting columns for content-based filtering")
        filtered_data_cleaned = data_for_content_filtering(filtered_data)

        logger.info("Transforming the filtered catalog with the fitted feature transformer")
        transformed_data = transform_data(filtered_data_cleaned)

        tracks, features = transformed_data.shape
        logger.info("Saving the hybrid feature matrix (%s tracks x %s features) to %s", f"{tracks:,}", f"{features:,}", save_path)
        save_transformed_data(transformed_data, save_path)
        duration_seconds = perf_counter() - started
        mlflow.log_metrics(
            {
                "input_rows": len(filtered_data),
                "input_columns": filtered_data.shape[1],
                "feature_input_columns": filtered_data_cleaned.shape[1],
                "duration_seconds": round(duration_seconds, 4),
            }
        )
        log_sparse_matrix_metrics(transformed_data, prefix="hybrid_feature_matrix")
        logger.info("Hybrid feature generation completed in %.2f seconds", duration_seconds)
        print(f"Success! Saved hybrid features for {tracks:,} tracks to {save_path}.", flush=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    try:
        configure_mlflow("transform_filtered_data")
        main(filtered_data_path, save_path)
    except Exception:
        logger.exception("Hybrid feature generation failed")
        raise SystemExit(1) from None
