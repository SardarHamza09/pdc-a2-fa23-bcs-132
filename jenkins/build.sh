#!/bin/bash
# Jenkins Freestyle -> Build -> Execute shell  (paste this whole file, or call: bash jenkins/build.sh)
# Needs in the job (Build Environment -> "Use secret text(s) or file(s)"):
#   KAGGLE_USERNAME, KAGGLE_KEY, DOCKERHUB_USER, DOCKERHUB_TOKEN
set -euo pipefail

KUSER="sardarhamza09"
BATCH_DS="$KUSER/fa23-bcs-132-food101-batches"
CKPT_DS="$KUSER/fa23-bcs-132-food101-checkpoint"
KERNEL="$KUSER/fa23-bcs-132-food101-train"
IMAGE="sardarhamza09/fa23-bcs-132-food101"
APP_URL="http://localhost:8000"
export PATH="$HOME/.local/bin:$PATH"

wait_dataset_ready () {   # $1 = dataset slug
  for i in $(seq 1 60); do
    s=$(kaggle datasets status "$1" 2>&1 || true)
    echo "dataset $1 status: $s"
    if echo "$s" | grep -qi "ready"; then return 0; fi
    sleep 10
  done
  echo "ERROR: dataset $1 never became ready"; exit 1
}

# (1) newest batch file added/changed by the latest commit
BATCH_FILE=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ 2>/dev/null | grep -E '^data/batch_[^/]+\.csv$' | head -1 || true)
if [ -z "$BATCH_FILE" ]; then
  echo "No batch file in latest commit - nothing to do."
  exit 0
fi
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
echo "Batch file: $BATCH_FILE ($BATCH_NAME), rows: $(($(wc -l < "$BATCH_FILE")-1))"

rm -rf kb ck out && mkdir kb ck out
cp "$BATCH_FILE" kb/
basename "$BATCH_FILE" > kb/current_batch.txt
cat > kb/dataset-metadata.json <<JSON
{"title":"fa23-bcs-132-food101-batches","id":"$BATCH_DS","licenses":[{"name":"CC0-1.0"}]}
JSON
kaggle datasets version -p kb -m "build $BUILD_NUMBER $BATCH_NAME"
wait_dataset_ready "$BATCH_DS"

# (2) retrain on Kaggle T4 x2
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# (3) poll (40 min timeout). First wait for the NEW run to leave the old "complete" state.
START=$(date +%s)
for i in $(seq 1 18); do
  OUT=$(kaggle kernels status "$KERNEL" 2>&1 || true); echo "$OUT"
  if echo "$OUT" | grep -Eqi "running|queued"; then break; fi
  sleep 10
done
while true; do
  OUT=$(kaggle kernels status "$KERNEL" 2>&1 || true); echo "$OUT"
  if echo "$OUT" | grep -qi "complete"; then break; fi
  if echo "$OUT" | grep -Eqi "error|cancel"; then echo "ERROR: Kaggle run failed"; exit 1; fi
  if [ $(( $(date +%s) - START )) -gt 2400 ]; then echo "ERROR: 40 min timeout"; exit 1; fi
  sleep 30
done

# (4) download results
kaggle kernels output "$KERNEL" -p out
test -f out/model.pt && test -f out/metrics.json

# Gate
NEW_ACC=$(python3 -c "import json;print(json.load(open('out/metrics.json'))['accuracy'])")
CUR_ACC=$(curl -s -m 10 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "current accuracy=$CUR_ACC  new accuracy=$NEW_ACC"

if python3 -c "import sys;sys.exit(0 if float('$NEW_ACC')>float('$CUR_ACC') else 1)"; then
  # new version label (train.py always writes build-1)
  python3 - <<PY
import json
p="out/metrics.json"; m=json.load(open(p))
m["model_version"]="build-$BUILD_NUMBER"; m["trained_on_batch"]="$BATCH_NAME"
json.dump(m,open(p,"w"),indent=2)
PY
  cp out/model.pt out/metrics.json .

  cp out/model.pt ck/
  cat > ck/dataset-metadata.json <<JSON
{"title":"fa23-bcs-132-food101-checkpoint","id":"$CKPT_DS","licenses":[{"name":"CC0-1.0"}]}
JSON
  kaggle datasets version -p ck -m "build $BUILD_NUMBER $BATCH_NAME"
  wait_dataset_ready "$CKPT_DS"

  docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
  echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
  docker push "$IMAGE:latest"
  docker push "$IMAGE:build-$BUILD_NUMBER"
  docker rm -f food101 2>/dev/null || true
  docker run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"
  echo "model deployed"
else
  echo "model rejected"
fi
exit 0
