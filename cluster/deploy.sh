#!/bin/bash
# Copy the working tree to the cluster (code and configs only). Requires an open connection to the cluster host,
# whose ssh name is given in CLUSTER_HOST.
set -euo pipefail
cd "$(dirname "$0")/.."
CLUSTER_HOST=${CLUSTER_HOST:?set the cluster host}
commit="$(git rev-parse HEAD)"
if [ -n "$(git status --porcelain -- src scripts configs cluster tests)" ]; then commit="${commit}-dirty"; fi
echo "$commit" > COMMIT
rsync -a --delete --exclude '.git' --exclude 'data' --exclude 'outputs' --exclude 'logs' \
  --exclude '__pycache__' --exclude 'notes' --exclude 'background' ./ "${CLUSTER_HOST}:wdb/repo/"
ssh "$CLUSTER_HOST" 'mkdir -p ~/wdb/repo/logs ~/wdb/repo/data ~/wdb/repo/outputs'
rm -f COMMIT
echo "deployed $commit"
