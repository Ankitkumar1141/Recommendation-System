import logging
from time import perf_counter

import mlflow
import pandas as pd

if __package__:
    from .mlflow_tracking import configure_mlflow
else:
    from mlflow_tracking import configure_mlflow


DATA_PATH = "data/Music Info.csv"
OUTPUT_PATH = "data/cleaned_data.csv"
logger = logging.getLogger("data_cleaning")

def clean_data(data):
    """
    Cleans the input DataFrame by performing the following operations:
    1. Removes duplicate rows based on the 'track_id' column.
    2. Drops the 'genre' and 'spotify_id' columns.
    3. Fills missing values in the 'tags' column with the string 'no_tags'.
    4. Converts the 'name', 'artist', and 'tags' columns to lowercase.

    Parameters:
    data (pd.DataFrame): The input DataFrame containing the data to be cleaned.

    Returns:
    pd.DataFrame: The cleaned DataFrame.
    """
    return (
        data
        .drop_duplicates(subset="track_id")
        .drop(columns=["genre","spotify_id"])
        .fillna({"tags":"no_tags"})
        .assign(
            name=lambda x: x["name"].str.lower(),
            artist=lambda x: x["artist"].str.lower(),
            tags=lambda x: x["tags"].str.lower()
        )
        .reset_index(drop=True)
    )
    
    
def data_for_content_filtering(data):
    """
    Cleans the input DataFrame by dropping specific columns.

    This function takes a DataFrame and removes the columns "track_id", "name",
    and "spotify_preview_url". It is intended to prepare the data for content based
    filtering by removing unnecessary features.

    Parameters:
    data (pandas.DataFrame): The input DataFrame containing songs information.

    Returns:
    pandas.DataFrame: A DataFrame with the specified columns removed.
    """
    return (
        data
        .drop(columns=["track_id","name","spotify_preview_url"])
    )
    
    
def main(data_path):
    """
    Main function to load, clean, and save data.
    Parameters:
    data_path (str): The file path to the raw data CSV file.
    Returns:
    None
    """
    started = perf_counter()
    with mlflow.start_run(run_name="data_cleaning"):
        mlflow.set_tag("stage", "data_cleaning")
        mlflow.log_params(
            {
                "input_path": str(data_path),
                "output_path": str(OUTPUT_PATH),
                "dropped_columns": "genre,spotify_id",
                "tags_fillna": "no_tags",
            }
        )

        logger.info("Loading music catalog from %s", data_path)
        data = pd.read_csv(data_path)

        logger.info("Loaded %s rows and %s columns", f"{len(data):,}", data.shape[1])
        missing_tags_before_fill = int(data["tags"].isna().sum())
        cleaned_data = clean_data(data)
        duplicates_removed = len(data) - len(cleaned_data)
        logger.info(
            "Cleaned %s rows and removed %s duplicate track IDs",
            f"{len(cleaned_data):,}",
            f"{duplicates_removed:,}",
        )

        logger.info("Writing cleaned catalog to %s", OUTPUT_PATH)
        cleaned_data.to_csv(OUTPUT_PATH, index=False)
        duration_seconds = perf_counter() - started
        mlflow.log_metrics(
            {
                "raw_rows": len(data),
                "raw_columns": data.shape[1],
                "missing_tags_before_fill": missing_tags_before_fill,
                "cleaned_rows": len(cleaned_data),
                "cleaned_columns": cleaned_data.shape[1],
                "duplicates_removed": duplicates_removed,
                "duration_seconds": round(duration_seconds, 4),
            }
        )
        logger.info("Data cleaning completed in %.2f seconds", duration_seconds)
        print(f"Success! Saved {len(cleaned_data):,} cleaned rows to {OUTPUT_PATH}.", flush=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    try:
        configure_mlflow("data_cleaning")
        main(DATA_PATH)
    except Exception:
        logger.exception("Data cleaning failed")
        raise SystemExit(1) from None
