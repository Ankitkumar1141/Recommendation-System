from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz

from hybrid_recommendations import HybridRecommenderSystem


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INPUT_FILES = (
    "collab_filtered_data.csv",
    "track_ids.npy",
    "transformed_hybrid_data.npz",
    "interaction_matrix.npz",
)


@st.cache_resource(show_spinner="Loading the music catalog…")
def load_inputs():
    catalog = pd.read_csv(DATA_DIR / INPUT_FILES[0])
    track_ids = np.load(DATA_DIR / INPUT_FILES[1], allow_pickle=True)
    features = load_npz(DATA_DIR / INPUT_FILES[2])
    interactions = load_npz(DATA_DIR / INPUT_FILES[3])
    if (
        not np.array_equal(catalog["track_id"].to_numpy(), track_ids)
        or len(catalog) != features.shape[0]
        or len(catalog) != interactions.shape[0]
    ):
        raise ValueError("Catalog, track IDs, and matrix rows are out of sync.")
    return catalog, track_ids, features, interactions


def main():
    st.set_page_config(page_title="Music Recommender")
    st.title("Music Recommender")

    missing = [name for name in INPUT_FILES if not (DATA_DIR / name).is_file()]
    if missing:
        st.error(f"Run `dvc repro` to generate the missing files: {', '.join(missing)}")
        st.stop()

    try:
        catalog, track_ids, features, interactions = load_inputs()
    except (OSError, ValueError) as error:
        st.error(f"Could not load the recommendation data. Run `dvc repro`. {error}")
        st.stop()

    artists = sorted(catalog["artist"].dropna().unique(), key=str.casefold)
    artist = st.selectbox("Artist", artists, index=None, placeholder="Search artists")
    artist_tracks = catalog.loc[catalog["artist"].eq(artist), "name"]
    songs = sorted(artist_tracks.dropna().unique(), key=str.casefold)
    song = st.selectbox(
        "Song title", songs, index=None, placeholder="Search this artist’s songs",
        disabled=artist is None,
    )
    submitted = st.button("Find recommendations", disabled=song is None)
    st.download_button(
        "Download full catalog",
        data=catalog[["artist", "name", "track_id"]].to_csv(index=False),
        file_name="recommender-catalog.csv",
        mime="text/csv",
    )

    if not submitted:
        return

    matches = catalog["name"].eq(song) & catalog["artist"].eq(artist)
    if matches.sum() > 1:
        st.warning("The catalog contains multiple versions of this song. Choose another track.")
        return

    recommender = HybridRecommenderSystem(
        number_of_recommendations=5,
        weight_content_based=0.5,
    )
    with st.spinner("Finding similar tracks…"):
        results = recommender.give_recommendations(
            song, artist, catalog, track_ids, features, interactions
        )

    selected = results["name"].eq(song) & results["artist"].eq(artist)
    recommendations = results.loc[~selected, ["name", "artist"]].head(5)
    st.dataframe(
        recommendations.rename(columns={"name": "Song", "artist": "Artist"}),
        hide_index=True,
    )


if __name__ == "__main__":
    main()
