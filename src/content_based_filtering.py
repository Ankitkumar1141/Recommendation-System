import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import joblib
import mlflow
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from category_encoders.count import CountEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.metrics.pairwise import cosine_similarity
from data_cleaning import data_for_content_filtering
from scipy.sparse import save_npz

if __package__:
    from .mlflow_tracking import configure_mlflow, log_sparse_matrix_metrics
else:
    from mlflow_tracking import configure_mlflow, log_sparse_matrix_metrics

# Cleaned Data Path
CLEANED_DATA_PATH = "data/cleaned_data.csv"
TRANSFORMER_PATH = Path(__file__).resolve().parents[1] / "models" / "transformer.joblib"
TRANSFORMED_DATA_PATH = "data/transformed_data.npz"
logger = logging.getLogger("content_based_filtering")

# cols to transform
frequency_enode_cols = ['year']
ohe_cols = ['artist',"time_signature","key"]
tfidf_col = 'tags'
standard_scale_cols = ["duration_ms","loudness","tempo"]
min_max_scale_cols = ["danceability","energy","speechiness","acousticness","instrumentalness","liveness","valence"]


def train_transformer(data):
    """
    Trains a ColumnTransformer on the provided data and saves the transformer to a file.
    The ColumnTransformer applies the following transformations:
    - Frequency Encoding using CountEncoder on specified columns.
    - One-Hot Encoding using OneHotEncoder on specified columns.
    - TF-IDF Vectorization using TfidfVectorizer on a specified column.
    - Standard Scaling using StandardScaler on specified columns.
    - Min-Max Scaling using MinMaxScaler on specified columns.
    Parameters:
    data (pd.DataFrame): The input data to be transformed.
    Returns:
    None
    Saves:
    models/transformer.joblib: The trained ColumnTransformer object.
    """
    # transformer 
    transformer = ColumnTransformer(transformers=[
        ("frequency_encode", CountEncoder(normalize=True,return_df=True), frequency_enode_cols),
        ("ohe", OneHotEncoder(handle_unknown="ignore"), ohe_cols),
        ("tfidf", TfidfVectorizer(max_features=85), tfidf_col),
        ("standard_scale", StandardScaler(), standard_scale_cols),
        ("min_max_scale", MinMaxScaler(), min_max_scale_cols)
    ],remainder='passthrough',n_jobs=-1,force_int_remainder_cols=False)

    logger.info("Fitting the feature transformer on %s tracks", f"{len(data):,}")
    transformer.fit(data)

    logger.info("Saving the fitted transformer to %s", TRANSFORMER_PATH)
    TRANSFORMER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(transformer, TRANSFORMER_PATH)
    

def transform_data(data):
    """
    Transforms the input data using a pre-trained transformer.
    Args:
        data (array-like): The data to be transformed.
    Returns:
        array-like: The transformed data.
    """
    logger.info("Loading the fitted transformer from %s", TRANSFORMER_PATH)
    transformer = joblib.load(TRANSFORMER_PATH)
    
    # transform the data
    transformed_data = transformer.transform(data)
    
    return transformed_data


def save_transformed_data(transformed_data,save_path):
    """
    Save the transformed data to a specified file path.

    Parameters:
    transformed_data (scipy.sparse.csr_matrix): The transformed data to be saved.
    save_path (str): The file path where the transformed data will be saved.

    Returns:
    None
    """
    # save the transformed data
    save_npz(save_path, transformed_data)


def calculate_similarity_scores(input_vector, data):
    """
    Calculate similarity scores between an input vector and a dataset using cosine similarity.
    Args:
        input_vector (array-like): The input vector for which similarity scores are to be calculated.
        data (array-like): The dataset against which the similarity scores are to be calculated.
    Returns:
        array-like: An array of similarity scores.
    """
    # calculate similarity scores
    similarity_scores = cosine_similarity(input_vector, data)
    
    return similarity_scores


def content_recommendation(song_name,artist_name,songs_data, transformed_data, k=10):
    """
    Recommends top k songs similar to the given song based on content-based filtering.

    Parameters:
    song_name (str): The name of the song to base the recommendations on.
    artist_name (str): The name of the artist of the song.
    songs_data (DataFrame): The DataFrame containing song information.
    transformed_data (ndarray): The transformed data matrix for similarity calculations.
    k (int, optional): The number of similar songs to recommend. Default is 10.

    Returns:
    DataFrame: A DataFrame containing the top k recommended songs with their names, artists, and Spotify preview URLs.
    """
    # convert song name to lowercase
    song_name = song_name.lower()
    # convert the artist name to lowercase
    artist_name = artist_name.lower()
    # filter out the song from data
    song_row = songs_data.loc[(songs_data["name"] == song_name) & (songs_data["artist"] == artist_name)]
    # get the index of song
    song_index = song_row.index[0]
    # generate the input vector
    input_vector = transformed_data[song_index].reshape(1,-1)
    # calculate similarity scores
    similarity_scores = calculate_similarity_scores(input_vector, transformed_data)
    # get the top k songs
    top_k_songs_indexes = np.argsort(similarity_scores.ravel())[-k-1:][::-1]
    # get the top k songs names
    top_k_songs_names = songs_data.iloc[top_k_songs_indexes]
    # print the top k songs
    top_k_list = top_k_songs_names[['name','artist','spotify_preview_url']].reset_index(drop=True)
    return top_k_list


def main(data_path):
    """Train the feature transformer and save the content-based feature matrix."""
    started = perf_counter()
    with mlflow.start_run(run_name="content_based_filtering"):
        mlflow.set_tag("stage", "content_based_filtering")
        mlflow.log_params(
            {
                "input_path": str(data_path),
                "transformer_path": str(TRANSFORMER_PATH),
                "transformed_data_path": str(TRANSFORMED_DATA_PATH),
                "frequency_encode_cols": ",".join(frequency_enode_cols),
                "ohe_cols": ",".join(ohe_cols),
                "tfidf_col": tfidf_col,
                "tfidf_max_features": 85,
                "standard_scale_cols": ",".join(standard_scale_cols),
                "min_max_scale_cols": ",".join(min_max_scale_cols),
            }
        )

        logger.info("Loading the cleaned music catalog from %s", data_path)
        data = pd.read_csv(data_path)
        logger.info("Loaded %s tracks and %s columns", f"{len(data):,}", data.shape[1])

        logger.info("Selecting columns for content-based filtering")
        data_content_filtering = data_for_content_filtering(data)
        train_transformer(data_content_filtering)

        logger.info("Transforming the music catalog")
        transformed_data = transform_data(data_content_filtering)
        tracks, features = transformed_data.shape
        logger.info(
            "Saving the feature matrix (%s tracks x %s features) to %s",
            f"{tracks:,}",
            f"{features:,}",
            TRANSFORMED_DATA_PATH,
        )
        save_transformed_data(transformed_data, TRANSFORMED_DATA_PATH)
        duration_seconds = perf_counter() - started
        mlflow.log_metrics(
            {
                "input_rows": len(data),
                "input_columns": data.shape[1],
                "feature_input_columns": data_content_filtering.shape[1],
                "duration_seconds": round(duration_seconds, 4),
            }
        )
        log_sparse_matrix_metrics(transformed_data, prefix="transformed_matrix")
        mlflow.log_artifact(str(TRANSFORMER_PATH), artifact_path="models")
        logger.info("Content-based feature generation completed in %.2f seconds", duration_seconds)
        print(
            f"Success! Generated features for {tracks:,} tracks and saved "
            f"{TRANSFORMER_PATH} and {TRANSFORMED_DATA_PATH}.",
            flush=True,
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    try:
        configure_mlflow("content_based_filtering")
        main(CLEANED_DATA_PATH)
    except Exception:
        logger.exception("Content-based feature generation failed")
        raise SystemExit(1) from None
