#!/bin/sh
# serve (default): build the database if it is missing, then start the API and app.
# build:           download the data and rebuild everything, then exit.
# Anything else is run as given, e.g. `predictor report`.
set -eu
cd /app
db=data/predictor.db

# As PID 1 this shell would ignore SIGTERM, so a stop during a long build would
# wait for the kill. Run the build in the background and pass signals on.
build_data() {
  [ -w data ] || { echo "/app/data is not writable by uid $(id -u); chown the volume or use --user" >&2; exit 1; }
  "$@" &
  child=$!
  trap 'kill -TERM "$child" 2>/dev/null; wait "$child"; exit 143' TERM INT
  wait "$child"
  trap - TERM INT
}

case "${1:-serve}" in
  serve)
    if [ ! -f "$db" ]; then
      echo "No database yet: downloading data and training (several minutes)..."
      build_data sh -c 'predictor download && predictor build'
    fi
    exec node server/dist/index.js
    ;;
  build)
    build_data sh -c 'predictor download --refresh && predictor build'
    ;;
  *)
    exec "$@"
    ;;
esac
