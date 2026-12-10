# Spotify Hybrid Music Recommender

A track-to-track music recommender that combines song features with listening history. The Streamlit app lets you search the catalog by artist and song, find up to five similar tracks, and download the catalog as a CSV.

The current recommendation catalog contains **30,459 tracks from 6,207 artists**. A track must be present in the filtered catalog to be used as a query.

## How recommendations work

- **Content-based filtering** compares track features using cosine similarity. A scikit-learn transformer encodes categorical and text features and scales numerical features.
- **Collaborative filtering** compares tracks using cosine similarity over a sparse matrix of listener play counts.
- **Hybrid ranking** normalizes both similarity scores, weights them equally, and ranks the results. The app removes the selected track from the recommendations.

## Quick start on Windows

Run these commands in PowerShell from the repository root. Use Python 3.12.

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If you already have a project environment such as `spotify_venv`, use it in place of creating `.venv`.

### Prepare the data

If you have a populated DVC cache for this repository, restore the tracked inputs and outputs:

```powershell
dvc checkout
```

To rebuild from the source data, place the CSVs matching the checked-in DVC pointers at `data/Music Info.csv` and `data/User Listening History.csv`, then run:

```powershell
dvc repro
dvc status
```

The [DVC pipeline](dvc.yaml) cleans the catalog, builds the collaborative matrix and track IDs, fits the content transformer, and generates the hybrid feature matrix. DVC versions the pipeline state in [`dvc.lock`](dvc.lock), and MLflow records pipeline runs in a local SQLite database. The repository uses a local DVC cache, so keep a copy of that cache or the source CSVs to restore the data in a fresh checkout.

### Start the app

```powershell
python -m streamlit run src/app.py --server.address 127.0.0.1 --server.port 8000 --browser.gatherUsageStats false
```

Open [the app on port 8000](http://127.0.0.1:8000). To try it, select **Eminem** and **Crazy in Love**, then choose **Find recommendations**.

With the app running, use a second terminal to run the HTTP smoke test:

```powershell
python -m unittest src.test_app -v
```

The test checks that the app’s root endpoint returns HTTP 200.

## Run with Docker

Start Docker Desktop in Linux container mode. Restore or generate the data before building the image. If you started Streamlit directly, stop it to free port 8000.

```powershell
docker build -t spotify-hybrid-recommender .
docker run --rm --name spotify-recommender -p 127.0.0.1:8000:8000 spotify-hybrid-recommender
```

The [Dockerfile](Dockerfile) packages the Python modules and six generated data files. The raw datasets and DVC cache stay on the build machine.

## CI and local deployment

The [GitHub Actions workflow](.github/workflows/ci.yaml) runs on every push. It restores data from the local DVC cache, builds the Docker image, and runs the HTTP smoke test inside a temporary container. Successful builds of the default branch replace the local app container on port 8000.

The workflow requires a self-hosted runner labeled `recommender` with Bash, DVC, and Docker available. Set the repository Actions variable `LOCAL_DVC_CACHE` to the absolute path of a populated cache on that machine. On Windows, launch the runner in the same session that has Git Bash and DVC on `PATH`, and keep Docker Desktop running.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/app.py`](src/app.py) | Streamlit interface and catalog download |
| [`src/hybrid_recommendations.py`](src/hybrid_recommendations.py) | Hybrid similarity scoring and command-line entry point |
| [`src/test_app.py`](src/test_app.py) | HTTP smoke test |
| [`dvc.yaml`](dvc.yaml) | Data preparation and feature generation pipeline |
| [`notebook/`](notebook/) | Exploratory analysis and recommender experiments |
| [`deploy/scripts/`](deploy/scripts/) | Local data restoration and Docker deployment scripts |
