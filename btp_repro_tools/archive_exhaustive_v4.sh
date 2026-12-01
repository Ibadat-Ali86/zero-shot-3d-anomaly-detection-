#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

SRC="$PWD/results/paper_claimed_cvpr2026_v4/full"
DEST="$PWD/results/exhaustive_v4_archive_$(date +%Y%m%d_%H%M%S)"

[[ -d "$SRC/eval" ]] || {
  echo "STOP: Evaluation directory missing"
  exit 1
}

[[ ! -e "$DEST" ]] || exit 1

mapfile -d '' -t MARKERS < <(
  find "$SRC/eval" -type f -name .complete.json -print0
)

(( ${#MARKERS[@]} > 0 )) || {
  echo "STOP: No completed evaluations found"
  exit 1
}

mkdir -p "$DEST"/{train,eval,logs,code}

for dir in metadata reports; do
  if [[ -d "$SRC/$dir" ]]; then
    cp -a "$SRC/$dir" "$DEST/"
  fi
done

cp -a train.py test.py loss.py "$DEST/code/"
cp -a btp_repro_tools/full_cvpr.py "$DEST/code/"
cp -a btp_repro_tools/test_cvpr2026_original.py "$DEST/code/"

for marker in "${MARKERS[@]}"; do

  rel="${marker#"$SRC/eval/"}"
  rel="${rel%/.complete.json}"

  parent="$(dirname "$rel")"
  run="$(basename "$rel")"

  [[ -s "$SRC/train/$rel/best.pth" ]] || exit 1
  [[ -s "$SRC/train/$rel/run_summary.json" ]] || exit 1
  [[ -s "$SRC/eval/$rel/test_per_class.csv" ]] || exit 1

  mkdir -p "$DEST/train/$parent"
  mkdir -p "$DEST/eval/$parent"
  mkdir -p "$DEST/logs/$parent"

  cp -a "$SRC/train/$rel" "$DEST/train/$rel"
  cp -a "$SRC/eval/$rel" "$DEST/eval/$rel"

  for kind in train eval; do
    log="$SRC/logs/$parent/${run}_${kind}.log"
    [[ -f "$log" ]] || {
      echo "STOP: Missing log $log"
      exit 1
    }
    cp -a "$log" "$DEST/logs/$parent/"
  done

  cmp -s "$SRC/train/$rel/best.pth" \
         "$DEST/train/$rel/best.pth"

  cmp -s "$SRC/eval/$rel/test_per_class.csv" \
         "$DEST/eval/$rel/test_per_class.csv"

  printf '%s\n' "$rel" >> "$DEST/completed_runs.txt"
  echo "ARCHIVED: $rel"
done

printf '%s\n' "$DEST" > \
  "$PWD/results/exhaustive_v4_latest_archive.txt"

echo "===== BACKUP COMPLETE ====="
echo "Archive: $DEST"
echo "Completed runs: $(wc -l < "$DEST/completed_runs.txt")"
du -sh "$DEST"
