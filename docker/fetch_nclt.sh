#!/bin/bash
# Download the ground-truth paths of two NCLT sessions (about 250 MB, no account needed).
# Usage: docker/fetch_nclt.sh <folder>
set -euo pipefail
dir=${1:?usage: fetch_nclt.sh <folder>}
base=https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/ground_truth
mkdir -p "$dir"
for day in 2012-01-08 2012-01-15; do
    curl -fL --retry 20 --retry-delay 5 -C - -o "$dir/groundtruth_$day.csv" "$base/groundtruth_$day.csv"
done
