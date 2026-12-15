#!/usr/bin/env bash
# Train MPC u_cmd ACT (full-body) on IL_MPC_clean (IL_MPC with demos 1, 6, 9,
# 12, 14, 19 replaced in place). obs q, env_state obs_duplicate, action u_cmd,
# the same recipe as the paper's act_il_mpc_ucmd_n* models, including their
# fixed step counts (constant LR, so n25 at 30000 matches the checkpoint the
# paper used). Subsets are the first N sorted demos (folders 01- to 25-).
#
# Sizes are arguments (default: all five):
#   ./mm_run/src/mm_run/scripts/train_mpc_ucmd_clean.sh 5 10 15
#   ./mm_run/src/mm_run/scripts/train_mpc_ucmd_clean.sh 20 25
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/mm_run/src:${REPO_ROOT}/mm_utils/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

SAVE_FREQ=2000
BATCH_SIZE=8
ROOT="mm_run/results/mpsf_experiments/teleop_table_wipe/IL_MPC_clean"
declare -A STEPS_FOR=([5]=8000 [10]=14000 [15]=20000 [20]=26000 [25]=30000)
SIZES=("$@")
if [[ ${#SIZES[@]} -eq 0 ]]; then
  SIZES=(5 10 15 20 25)
fi
for n in "${SIZES[@]}"; do
  [[ -n "${STEPS_FOR[$n]:-}" ]] || { echo "unknown size ${n}; choose from 5 10 15 20 25" >&2; exit 1; }
done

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
LOG_PATH="${LOG_DIR}/train_mpc_ucmd_clean.log"
exec > >(tee -a "${LOG_PATH}") 2>&1
echo "==== $(date -Is) mpc_ucmd clean, sizes: ${SIZES[*]} ===="

failures=()

for n in "${SIZES[@]}"; do
  stem="act_il_mpc_ucmd_n${n}_clean"
  dataset="mm_run/results/il/datasets/table_wipe_il_mpc_ucmd_n${n}_clean"
  output="mm_run/results/il/outputs/${stem}"
  steps="${STEPS_FOR[$n]}"
  echo "---- $(date -Is) ${stem} (${steps} steps) ----"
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
