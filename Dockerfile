FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/*.py ./src/
COPY data/cleaned_data.csv \
     data/collab_filtered_data.csv \
     data/interaction_matrix.npz \
     data/track_ids.npy \
     data/transformed_data.npz \
     data/transformed_hybrid_data.npz \
     ./data/

USER 65534:65534
EXPOSE 8000

CMD ["python", "-m", "streamlit", "run", "src/app.py", "--server.address=0.0.0.0", "--server.port=8000", "--server.headless=true", "--browser.gatherUsageStats=false"]
