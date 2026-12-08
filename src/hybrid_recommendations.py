import argparse
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import mlflow
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

if __package__:
    from .mlflow_tracking import configure_mlflow
else:
    from mlflow_tracking import configure_mlflow


logger = logging.getLogger("hybrid_recommendations")

class HybridRecommenderSystem:
    
    def __init__(self,  
                 number_of_recommendations: int, 
                 weight_content_based: float):
        
        self.number_of_recommendations = number_of_recommendations
        self.weight_content_based = weight_content_based
        self.weight_collaborative = 1 - weight_content_based
        
        
    def __calculate_content_based_similarities(self,song_name, artist_name, songs_data,transformed_matrix):
        # filter out the song from data
        song_row = songs_data.loc[(songs_data["name"] == song_name) & (songs_data["artist"] == artist_name)]
        # get the index of song
        song_index = song_row.index[0]
        # generate the input vector
        input_vector = transformed_matrix[song_index].reshape(1,-1)
        # calculate similarity scores
        content_similarity_scores = cosine_similarity(input_vector, transformed_matrix)
        return content_similarity_scores
        
    
    def __calculate_collaborative_filtering_similarities(self, song_name, artist_name, track_ids, songs_data, interaction_matrix):
        # fetch the row from songs data
        song_row = songs_data.loc[(songs_data["name"] == song_name) & (songs_data["artist"] == artist_name)]
        # track_id of input song
        input_track_id = song_row['track_id'].values.item()
        # index value of track_id
        ind = np.where(track_ids == input_track_id)[0].item()
        # fetch the input vector
        input_array = interaction_matrix[ind]
        # get similarity scores
        collaborative_similarity_scores = cosine_similarity(input_array, interaction_matrix)
        return collaborative_similarity_scores
    
    
    def __normalize_similarities(self, similarity_scores):
        minimum = np.min(similarity_scores)
        maximum = np.max(similarity_scores)
        normalized_scores = (similarity_scores - minimum) / (maximum - minimum)
        return normalized_scores
    
    
    def __weighted_combination(self, content_based_scores, collaborative_filtering_scores):
        weighted_scores = (self.weight_content_based * content_based_scores) + (self.weight_collaborative * collaborative_filtering_scores)
        return weighted_scores
    
    
    def give_recommendations(self, song_name, artist_name, songs_data, track_ids, transformed_matrix, interaction_matrix):
        started = perf_counter()
        logger.info("Computing content-based similarities for %s tracks", f"{len(songs_data):,}")
        content_based_similarities = self.__calculate_content_based_similarities(song_name= song_name, 
                                                                               artist_name= artist_name, 
                                                                               songs_data= songs_data, 
                                                                               transformed_matrix= transformed_matrix)
        
        logger.info("Computing collaborative similarities for %s tracks", f"{len(track_ids):,}")
        collaborative_filtering_similarities = self.__calculate_collaborative_filtering_similarities(song_name= song_name, 
                                                                                                   artist_name= artist_name, 
                                                                                                   track_ids= track_ids, 
                                                                                                   songs_data= songs_data, 
                                                                                                   interaction_matrix= interaction_matrix)
    
        # normalize content based similarities
        normalized_content_based_similarities = self.__normalize_similarities(content_based_similarities)
        
        # normalize collaborative filtering similarities
        normalized_collaborative_filtering_similarities = self.__normalize_similarities(collaborative_filtering_similarities)
        
        logger.info(
            "Combining similarities with content weight %.2f and collaborative weight %.2f",
            self.weight_content_based,
            self.weight_collaborative,
        )
        weighted_scores = self.__weighted_combination(content_based_scores= normalized_content_based_similarities, 
                                                    collaborative_filtering_scores= normalized_collaborative_filtering_similarities)
        
        
        # index values of recommendations
        recommendation_indices = np.argsort(weighted_scores.ravel())[-self.number_of_recommendations-1:][::-1] 
        
        # get top k recommendations
        recommendation_track_ids = track_ids[recommendation_indices]
       
        # get top scores
        top_scores = np.sort(weighted_scores.ravel())[-self.number_of_recommendations-1:][::-1]
        
        # Match the scores to catalog entries.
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
        
        logger.info("Ranked %s catalog results in %.2f seconds", f"{len(top_k_songs):,}", perf_counter() - started)
        return top_k_songs


def main():
    parser = argparse.ArgumentParser(
        description="Print hybrid recommendations. With no arguments, use Crazy in Love by Eminem."
    )
    parser.add_argument("song", nargs="?", help="Song title")
    parser.add_argument("artist", nargs="?", help="Artist name")
    args = parser.parse_args()
    if (args.song is None) != (args.artist is None):
        parser.error("provide both a song title and an artist, or omit both to run the example")
    if args.song is None:
        args.song, args.artist = "Crazy in Love", "Eminem"
        logger.info("Using the example track %r by %s", args.song, args.artist)
    song_name = args.song.strip().lower()
    artist_name = args.artist.strip().lower()
    configure_mlflow("hybrid_recommendations")
    data_dir = Path("data")

    logger.info("Loading the filtered catalog from %s", data_dir / "collab_filtered_data.csv")
    songs_data = pd.read_csv(data_dir / "collab_filtered_data.csv")
    query_matches = songs_data["name"].eq(song_name) & songs_data["artist"].eq(artist_name)
    if not query_matches.any():
        raise ValueError(f"Track {args.song!r} by {args.artist!r} was not found in the hybrid catalog")

    logger.info("Loading track IDs and similarity inputs from %s", data_dir)
    track_ids = np.load(data_dir / "track_ids.npy", allow_pickle=True)
    transformed_matrix = load_npz(data_dir / "transformed_hybrid_data.npz")
    interaction_matrix = load_npz(data_dir / "interaction_matrix.npz")

    recommender = HybridRecommenderSystem(number_of_recommendations=5, weight_content_based=0.5)
    started = perf_counter()
    with mlflow.start_run(run_name="hybrid_recommendations"):
        mlflow.set_tag("stage", "hybrid_recommendations")
        mlflow.log_params(
            {
                "query_song": song_name,
                "query_artist": artist_name,
                "number_of_recommendations": recommender.number_of_recommendations,
                "weight_content_based": recommender.weight_content_based,
                "weight_collaborative": recommender.weight_collaborative,
            }
        )
        results = recommender.give_recommendations(
            song_name, artist_name, songs_data, track_ids, transformed_matrix, interaction_matrix
        )
        input_track = results["name"].eq(song_name) & results["artist"].eq(artist_name)
        results = results.loc[~input_track, ["name", "artist"]].head(recommender.number_of_recommendations)
        mlflow.log_metrics(
            {
                "catalog_tracks": len(songs_data),
                "interaction_tracks": len(track_ids),
                "recommendations_returned": len(results),
                "duration_seconds": round(perf_counter() - started, 4),
            }
        )
        mlflow.log_dict(results.to_dict(orient="records"), "recommendations.json")
        if not results.empty:
            print(results.to_string(index=False))
        print(f"Success! Found {len(results):,} recommendations.", flush=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    try:
        main()
    except Exception:
        logger.exception("Hybrid recommendation failed")
        raise SystemExit(1) from None
    
    
