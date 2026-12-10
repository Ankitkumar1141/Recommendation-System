#!/usr/bin/env bash
set -euo pipefail

image=${1:?Usage: bash deploy/scripts/start_docker.sh IMAGE}
container=spotify-recommender
previous_image=

start_container() {
  docker run --detach --rm --name "$container" \
    --publish 127.0.0.1:8000:8000 "$1"
}

if current_image=$(docker container inspect --format '{{.Config.Image}}' "$container" 2>/dev/null); then
  case "$current_image" in
    spotify-hybrid-recommender | spotify-hybrid-recommender:*) ;;
    *)
      printf 'Container %s belongs to image %s.\n' "$container" "$current_image" >&2
      exit 1
      ;;
  esac
  previous_image=$(docker container inspect --format '{{.Image}}' "$container")
  docker stop "$container"
fi

if start_container "$image"; then
  for attempt in {1..30}; do
    if docker exec "$container" python -m unittest src.test_app -v; then
      exit 0
    fi
    sleep 1
  done
  docker logs "$container" || true
  docker stop "$container" || true
fi

if [[ -n "$previous_image" ]]; then
  start_container "$previous_image"
fi
exit 1
