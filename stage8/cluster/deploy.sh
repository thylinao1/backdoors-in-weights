#!/bin/bash
# Copy stage8/ (code, cluster scripts, tests) to wdb/stage8 on the cluster host (ssh name in CLUSTER_HOST) with a COMMIT
# file. Requires an open connection to that host. It writes only under ~/wdb/stage8 on the cluster and never touches ~/wdb/vpd. Outputs, logs, the
# library's folder, any input data and the deletion manifests (DELETED-*.txt) on the cluster are kept (excluded
# from the copy and from --delete).
set -euo pipefail
cd "$(dirname "$0")/.."
CLUSTER_HOST=${CLUSTER_HOST:?set the cluster host}
DEST="${CLUSTER_HOST}:wdb/stage8/"
[ "$DEST" = "${CLUSTER_HOST}:wdb/stage8/" ] || { echo "refusing destination $DEST"; exit 1; }
commit="$(git rev-parse HEAD)"
if [ -n "$(git status --porcelain -- .)" ]; then commit="${commit}-dirty"; fi
echo "$commit" > COMMIT
trap 'rm -f COMMIT' EXIT
ssh "$CLUSTER_HOST" 'mkdir -p ~/wdb/stage8/logs ~/wdb/stage8/outputs ~/wdb/stage8/pd_out ~/tmp'
rsync -a --delete --exclude '__pycache__' --exclude '/outputs' --exclude '/logs' --exclude '/pd_out' \
  --exclude '/data' --exclude '/inputs' --exclude '/DELETED-*.txt' ./ "$DEST"
echo "deployed $commit to $DEST"
