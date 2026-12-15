#!/usr/bin/env bash
# Train direct u_cmd ACT on IL_direct_var. obs q, env_state=obs_duplicate (q).
# steps = round(50 * frames / 8). Subsets are the first N sorted demos.
#
#   ./mm_run/src/mm_run/scripts/train_direct_var.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/mm_run/src:${REPO_ROOT}/mm_utils/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

SAVE_FREQ=2000
EPOCHS=50
BATCH_SIZE=8
ROOT="mm_run/results/mpsf_experiments/teleop_table_wipe/IL_direct_var"

steps_for_epochs() {
  local dataset="$1"
  python - "${dataset}" "${EPOCHS}" "${BATCH_SIZE}" << 'PY'
import json
import sys
from pathlib import Path

info = json.loads((Path(sys.argv[1]) / "meta" / "info.json").read_text())
frames = int(info["total_frames"])
epochs = int(sys.argv[2])
batch = int(sys.argv[3])
print(round(epochs * frames / batch))
PY
}

if ! python -c "import lerobot" >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate mm-il
fi
python -c "import lerobot" >/dev/null 2>&1 || {
  echo "lerobot is not importable. Activate the mm-il env and re-run." >&2
  exit 1
}

LOG_DIR="${REPO_ROOT}/mm_run/results/il/outputs"
mkdir -p "${LOG_DIR}"
LOG_PATH="${LOG_DIR}/train_direct_var.log"
exec > >(tee -a "${LOG_PATH}") 2>&1
echo "==== $(date -Is) direct var, env_state=obs_duplicate ===="

failures=()

for n in 5 10 15 20 25; do
  stem="act_il_direct_ucmd_n${n}_var"
  dataset="mm_run/results/il/datasets/table_wipe_il_direct_ucmd_n${n}_var"
  output="mm_run/results/il/outputs/${stem}"
  echo "---- $(date -Is) ${stem} ----"
  if [[ ! -d "${dataset}" ]]; then
    python mm_run/src/mm_run/scripts/export_teleop_to_lerobot.py \
      --root "${ROOT}" \
      --out "${dataset}" \
      --repo-id "local/$(basename "${dataset}")" \
      --obs q \
      --action u_cmd \
      --env-state obs_duplicate \
      --max-episodes "${n}"
  else
    echo "skip export, dataset exists: ${dataset}"
  fi
  steps="$(steps_for_epochs "${dataset}")"
  echo "    ${EPOCHS} epochs -> ${steps} steps"
  printf -v ckpt '%06d' "${steps}"
  if [[ -f "${output}/checkpoints/${ckpt}/pretrained_model/train_config.json" || -d "${output}/checkpoints/last" ]]; then
    echo "skip train, already finished: ${output}"
    continue
  fi
  if [[ -d "${output}" ]]; then
    echo "incomplete output exists, not overwriting: ${output}" >&2
    failures+=("${stem}")
    continue
  fi
  if ! STEPS="${steps}" SAVE_FREQ="${SAVE_FREQ}" BATCH_SIZE="${BATCH_SIZE}" \
      REPO_ID="local/$(basename "${dataset}")" \
      JOB_NAME="${stem}" \
      ./mm_run/src/mm_run/scripts/train_act_smoke.sh "${dataset}" "${output}"; then
    failures+=("${stem}")
  fi
done

echo "==== $(date -Is) done ===="
if [[ ${#failures[@]} -gt 0 ]]; then
  echo "failed jobs:" >&2
  printf '  %s\n' "${failures[@]}" >&2
  exit 1
fi
echo "log: ${LOG_PATH}"
