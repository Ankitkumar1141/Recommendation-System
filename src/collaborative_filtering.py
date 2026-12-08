import logging
from time import perf_counter

import pandas as pd
import dask.dataframe as dd
import mlflow
from scipy.sparse import csr_matrix, save_npz
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

if __package__:
    from .mlflow_tracking import configure_mlflow, log_sparse_matrix_metrics
else:
    from mlflow_tracking import configure_mlflow, log_sparse_matrix_metrics

# set paths
# output paths
track_ids_save_path = "data/track_ids.npy"
filtered_data_save_path = "data/collab_filtered_data.csv"
interaction_matrix_save_path = "data/interaction_matrix.npz"
# input paths
songs_data_path = "data/cleaned_data.csv"
user_listening_history_data_path = "data/User Listening History.csv"
logger = logging.getLogger("collaborative_filtering")


def filter_songs_data(songs_data: pd.DataFrame, track_ids: list, save_df_path: str) -> pd.DataFrame:
    """
    Filter the songs data for the given track ids
    """
    # filter data based on track_ids
    filtered_data = songs_data.loc[songs_data["track_id"].isin(track_ids)].copy()
    # sort the data by track id
    filtered_data.sort_values(by="track_id", inplace=True)
    # rest index
    filtered_data.reset_index(drop=True, inplace=True)
    logger.info("Saving %s matched tracks to %s", f"{len(filtered_data):,}", save_df_path)
    save_pandas_data_to_csv(filtered_data, save_df_path)
    
    return filtered_data


def save_pandas_data_to_csv(data: pd.DataFrame, file_path: str) -> None:
    """
    Save the data to a csv file
    """
    data.to_csv(file_path, index=False)
    
    
def save_sparse_matrix(matrix: csr_matrix, file_path: str) -> None:
    """
    Save the sparse matrix to a npz file
    """
    save_npz(file_path, matrix)


def create_interaction_matrix(history_data:dd.DataFrame, track_ids_save_path, save_matrix_path) -> csr_matrix:
    # make a copy of data
    df = history_data.copy()
    
    # convert the playcount column to float
    df['playcount'] = df['playcount'].astype(np.float64)
    
    logger.info("Assigning numeric indices to tracks and listeners")
    df = df.categorize(columns=['user_id', 'track_id'])
    
    # Convert user_id and track_id to numeric indices
    user_mapping = df['user_id'].cat.codes
    track_mapping = df['track_id'].cat.codes
    
    # get the list of track_ids
    track_ids = df['track_id'].cat.categories.values
    
    logger.info("Saving %s track IDs to %s", f"{len(track_ids):,}", track_ids_save_path)
    np.save(track_ids_save_path, track_ids, allow_pickle=True)
    
    # add the index columns to the dataframe
    df = df.assign(
        user_idx=user_mapping,
        track_idx=track_mapping
    )
    
    # create the interaction matrix
    interaction_matrix = df.groupby(['track_idx', 'user_idx'])['playcount'].sum().reset_index()
    
    logger.info("Aggregating play counts by track and listener")
    interaction_matrix = interaction_matrix.compute()
    
    # get the indices to form sparse matrix
    row_indices = interaction_matrix['track_idx']
    col_indices = interaction_matrix['user_idx']
    values = interaction_matrix['playcount']
    
    # get the shape of sparse matrix
    n_tracks = row_indices.nunique()
    n_users = col_indices.nunique()
    
    # create the sparse matrix
    interaction_matrix = csr_matrix((values, (row_indices, col_indices)), shape=(n_tracks, n_users))
    
    logger.info(
        "Saving the interaction matrix (%s tracks x %s listeners, %s nonzero entries) to %s",
        f"{n_tracks:,}",
        f"{n_users:,}",
        f"{interaction_matrix.nnz:,}",
        save_matrix_path,
    )
    save_sparse_matrix(interaction_matrix, save_matrix_path)
    return interaction_matrix
    
    
def collaborative_recommendation(song_name,artist_name,track_ids,songs_data,interaction_matrix,k=5):
    # lowercase the song name
    song_name = song_name.lower()
    
    # lowercase the artist name
    artist_name = artist_name.lower()
    
    # fetch the row from songs data
    song_row = songs_data.loc[(songs_data["name"] == song_name) & (songs_data["artist"] == artist_name)]
   
    # track_id of input song
    input_track_id = song_row['track_id'].values.item()
  
    # index value of track_id
    ind = np.where(track_ids == input_track_id)[0].item()
    
    # fetch the input vector
    input_array = interaction_matrix[ind]
    
    # get similarity scores
    similarity_scores = cosine_similarity(input_array, interaction_matrix)
    
    # index values of recommendations
    recommendation_indices = np.argsort(similarity_scores.ravel())[-k-1:][::-1]
    
    # get top k recommendations
    recommendation_track_ids = track_ids[recommendation_indices]
    
    # get top scores
    top_scores = np.sort(similarity_scores.ravel())[-k-1:][::-1]
    
    # get the songs from data and print
    scores_df = pd.DataFrame({"track_id":recommendation_track_ids.tolist(),
                            "score":top_scores})
    
    top_k_songs = (
                    songs_data
                    .loc[songs_data["track_id"].isin(recommendation_track_ids)]
                    .merge(scores_df,on="track_id")
                    .sort_values(by="score",ascending=False)
                    .drop(columns=["track_id","score"])
                    .reset_index(drop=True)
                    )
    
    return top_k_songs


def main():
    started = perf_counter()
    with mlflow.start_run(run_name="collaborative_filtering"):
        mlflow.set_tag("stage", "collaborative_filtering")
        mlflow.log_params(
            {
                "songs_data_path": songs_data_path,
                "user_listening_history_data_path": user_listening_history_data_path,
                "filtered_data_save_path": filtered_data_save_path,
                "track_ids_save_path": track_ids_save_path,
                "interaction_matrix_save_path": interaction_matrix_save_path,
            }
        )

        logger.info("Opening listening history from %s", user_listening_history_data_path)
        user_data = dd.read_csv(user_listening_history_data_path)
        
        logger.info("Finding unique track IDs in the listening history")
        unique_track_ids = user_data.loc[:,"track_id"].unique().compute()
        unique_track_ids = unique_track_ids.tolist()
        logger.info("Found %s unique track IDs", f"{len(unique_track_ids):,}")
        
        logger.info("Loading the cleaned music catalog from %s", songs_data_path)
        songs_data = pd.read_csv(songs_data_path)
        logger.info("Matching %s catalog tracks against the listening history", f"{len(songs_data):,}")
        filtered_data = filter_songs_data(songs_data, unique_track_ids, filtered_data_save_path)
        
        logger.info("Building the sparse interaction matrix")
        interaction_matrix = create_interaction_matrix(user_data, track_ids_save_path, interaction_matrix_save_path)
        duration_seconds = perf_counter() - started
        mlflow.log_metrics(
            {
                "unique_history_track_ids": len(unique_track_ids),
                "catalog_tracks": len(songs_data),
                "matched_tracks": len(filtered_data),
                "duration_seconds": round(duration_seconds, 4),
            }
        )
        log_sparse_matrix_metrics(interaction_matrix, prefix="interaction_matrix")
        logger.info("Collaborative filtering completed in %.2f seconds", duration_seconds)
        print(
            f"Success! Saved {filtered_data_save_path}, {track_ids_save_path}, "
            f"and {interaction_matrix_save_path}.",
            flush=True,
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    try:
        configure_mlflow("collaborative_filtering")
        main()
    except Exception:
        logger.exception("Collaborative filtering failed")
        raise SystemExit(1) from None
