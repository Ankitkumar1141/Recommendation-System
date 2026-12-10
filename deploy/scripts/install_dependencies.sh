#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

: "${LOCAL_DVC_CACHE:?Set LOCAL_DVC_CACHE to the absolute path of the local DVC cache directory.}"
if [[ ! -d "$LOCAL_DVC_CACHE" ]]; then
  printf 'DVC cache directory not found: %s\n' "$LOCAL_DVC_CACHE" >&2
  exit 1
fi

docker info --format '{{.ServerVersion}}'
dvc config --local cache.dir "$LOCAL_DVC_CACHE"
dvc checkout
