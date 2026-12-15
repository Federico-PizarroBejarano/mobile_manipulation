#!/usr/bin/env bash
# Export and train every paper ACT model with env_state=ee_pose.
#
# Same recipe as the horizon-12 models: obs q, chunk 25, n_action_steps 12.
# LeRobot trains for a number of steps, not epochs. One epoch is
# frames / batch_size updates, so each dataset gets
# steps = round(EPOCHS * frames / batch_size). EPOCHS is 50.
# Demo subsets are the first 5/10/15/20/25 episodes under IL_MPC or IL_direct.
#
# mpc_ee action is desired_ee_vel. mpc_ucmd and direct_ucmd action is u_cmd.
# A finished output is skipped. act_il_mpc_ee_n15_eepose is already trained
# at 20000 steps (52 epochs on that dataset) and is not redone. The older
# act_il_mpc_ucmd_eepose directory is separate and is left as it is.
#
# Run from any directory, in the mm-il env (the script activates it if needed):
#   ./mm_run/src/mm_run/scripts/retrain_env_ee_pose.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/mm_run/src:${REPO_ROOT}/mm_utils/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

SAVE_FREQ=2000
EPOCHS=50
BATCH_SIZE=8

# LeRobot has no epoch limit. The logged epoch is step * batch_size / frames.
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
LOG_PATH="${LOG_DIR}/retrain_env_ee_pose.log"
exec > >(tee -a "${LOG_PATH}") 2>&1
echo "==== $(date -Is) retrain env_state=ee_pose ===="

failures=()

export_one() {
  local root="$1" action="$2" n="$3" dataset="$4"
  if [[ -d "${dataset}" ]]; then
    echo "skip export, dataset exists: ${dataset}"
    return 0
  fi
  python mm_run/src/mm_run/scripts/export_teleop_to_lerobot.py \
    --root "${root}" \
    --out "${dataset}" \
    --repo-id "local/$(basename "${dataset}")" \
    --obs q \
    --action "${action}" \
    --env-state ee_pose \
    --max-episodes "${n}"
}

train_one() {
  local dataset="$1" output="$2" job="$3" steps="$4"
  local ckpt
  printf -v ckpt '%06d' "${steps}"
  local done="${output}/checkpoints/${ckpt}/pretrained_model/train_config.json"
  if [[ -f "${done}" ]]; then
    echo "skip train, ${steps}-step checkpoint exists: ${output}"
    return 0
  fi
  if [[ -d "${output}/checkpoints/last" ]]; then
    echo "skip train, output already finished (not retraining): ${output}"
    return 0
  fi
  if [[ -d "${output}" ]]; then
    echo "incomplete output exists, not overwriting: ${output}" >&2
    return 1
  fi
  STEPS="${steps}" SAVE_FREQ="${SAVE_FREQ}" BATCH_SIZE="${BATCH_SIZE}" \
    REPO_ID="local/$(basename "${dataset}")" \
    JOB_NAME="${job}" \
    ./mm_run/src/mm_run/scripts/train_act_smoke.sh "${dataset}" "${output}"
}

run_job() {
  local name="$1" root="$2" action="$3" n="$4"
  local stem="act_il_${name}_n${n}_eepose"
  local dataset="mm_run/results/il/datasets/table_wipe_il_${name}_n${n}_eepose"
  local output="mm_run/results/il/outputs/${stem}"
  echo "---- $(date -Is) ${stem} action=${action} n=${n} ----"
  if ! export_one "${root}" "${action}" "${n}" "${dataset}"; then
    failures+=("${stem} export")
    return 0
  fi
  local steps
  steps="$(steps_for_epochs "${dataset}")"
  echo "    ${EPOCHS} epochs -> ${steps} steps"
  if ! train_one "${dataset}" "${output}" "${stem}" "${steps}"; then
    failures+=("${stem} train")
  fi
}

# End-effector first, so a partial night still covers the policy being compared.
for n in 5 10 15 20 25; do
  run_job mpc_ee \
    mm_run/results/mpsf_experiments/teleop_table_wipe/IL_MPC \
    desired_ee_vel "${n}"
done
for n in 5 10 15 20 25; do
  run_job mpc_ucmd \
    mm_run/results/mpsf_experiments/teleop_table_wipe/IL_MPC \
    u_cmd "${n}"
done
for n in 5 10 15 20 25; do
  run_job direct_ucmd \
    mm_run/results/mpsf_experiments/teleop_table_wipe/IL_direct \
    u_cmd "${n}"
done

echo "==== $(date -Is) done ===="
if [[ ${#failures[@]} -gt 0 ]]; then
  echo "failed jobs:" >&2
  printf '  %s\n' "${failures[@]}" >&2
  exit 1
fi
echo "all 15 jobs exported and trained (finished target-step runs skipped)"
echo "log: ${LOG_PATH}"
