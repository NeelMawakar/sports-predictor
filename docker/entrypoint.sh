#!/bin/sh
# serve (default): build the database if it is missing, then start the API and app.
# build:           download the data and rebuild everything, then exit.
# Anything else is run as given, e.g. `predictor report`.
set -eu
cd /app
db=data/predictor.db

case "${1:-serve}" in
  serve)
    if [ ! -f "$db" ]; then
      echo "No database yet: downloading data and training (about 5 minutes)..."
      predictor download
      predictor build
    fi
    exec node server/dist/index.js
    ;;
  build)
    predictor download --refresh
    predictor build
    ;;
  *)
    exec "$@"
    ;;
esac
