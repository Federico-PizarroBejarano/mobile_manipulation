"""Cell lists and trial-folder bookkeeping for hardware ACT sweeps.

Trials land in ``<results>/<log_dir>/<logging_sub_folder>/<timestamp>/``.
A cell is done when that folder holds ``trials`` timestamp directories.
Deleting a timestamp directory is how a bad attempt is dropped; the next
launch of the sweep fills the gap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

TIMESTAMP_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")

TABLE_WIPE_LOG_DIR = "mpsf_experiments/teleop_table_wipe"
DECAY_SWEEP = "decay_blend"
MODEL_SWEEP = "models"
MODEL_EEPOSE_SWEEP = "models_eepose"
MODEL_EE_XYZ_SWEEP = "models_ee_xyz"
MODEL_EE_XYZ_CLEAN_SWEEP = "models_ee_xyz_clean"
MODEL_MPC_UCMD_CLEAN_SWEEP = "models_mpc_ucmd_clean"
MODEL_EE_POSE_OBS_SWEEP = "models_ee_pose_obs"
MODEL_DIRECT_VAR_SWEEP = "models_direct_var"
ENSEMBLE_SWEEP = "ensemble"

DECAY_BLENDS = (0.0, 0.3, 0.5, 0.7)
# Full 25-demo checkpoints only. Rank blends by smoothness at the chunk
# refresh (velocity jump), not by path coverage, which saturates on these runs.
DECAY_REFERENCE_RUNS = (
    ("act_il_direct_ucmd", "act"),
    ("act_il_mpc_ucmd", "act"),
    ("act_il_mpc_ee", "act_ee"),
)
DECAY_TRIALS = 3
MODEL_TRIALS = 5
# Positive coeff weights older predictions. 0.01 is nearly flat over a chunk
# of 25; 0.1 keeps mostly the early queries. -0.05 is the mirror of 0.05: the
# newest query counts about 3x, which is the offset that can lock the last leg.
ENSEMBLE_COEFFS = (0.01, 0.05, 0.1, -0.05)
ENSEMBLE_TRIALS = 2
# Two checkpoints per policy: the horizon-12 cell that left a leg outside
# 10 cm, then the cell that was already covered.
ENSEMBLE_RUNS = (
    ("act_il_mpc_ucmd_n15", "act"),
    ("act_il_mpc_ucmd", "act"),
    ("act_il_direct_ucmd_n15", "act"),
    ("act_il_direct_ucmd", "act"),
    ("act_il_mpc_ee_n20", "act_ee"),
    ("act_il_mpc_ee_n10", "act_ee"),
)

_MODEL_SIZES = ("n5", "n10", "n15", "n20", "")
_EEPOSE_SIZES = ("n5", "n10", "n15", "n20", "n25")
_MODEL_FAMILIES = (
    ("act_il_direct_ucmd", "act"),
    ("act_il_mpc_ucmd", "act"),
    ("act_il_mpc_ee", "act_ee"),
)


@dataclass(frozen=True)
class SweepCell:
    """One hardware condition: a checkpoint, a teleop backend, and a folder."""

    name: str
    teleop: str
    run_name: str
    logging_sub_folder: str
    boundary_blend: float = 0.5
    boundary_blend_mode: str = "decay"
    n_action_steps: int = 12
    temporal_ensemble_coeff: str = "none"
    obs: str = "q"
    env_state: str = "obs_duplicate"
    trials: int = 3

    def checkpoint(self, outputs_dir: Path) -> Path:
        return (
            Path(outputs_dir)
            / self.run_name
            / "checkpoints"
            / "last"
            / "pretrained_model"
        )


def blend_cell_name(blend: float) -> str:
    return "blend_%s" % ("%g" % float(blend))


def model_run_name(prefix: str, size: str) -> str:
    return prefix if size == "" else "%s_%s" % (prefix, size)


def decay_blend_cells(
    blends: Sequence[float] = DECAY_BLENDS,
    reference_runs: Sequence[tuple] = DECAY_REFERENCE_RUNS,
    trials: int = DECAY_TRIALS,
) -> List[SweepCell]:
    """Decay-blend grid on the three full 25-demo checkpoints.

    Temporal ensemble stays off. Compare smoothness at the action-chunk
    refresh; path coverage will not separate these blends.
    """
    cells = []
    for run_name, teleop in reference_runs:
        for blend in blends:
            blend_name = blend_cell_name(blend)
            name = "%s/%s" % (run_name, blend_name)
            cells.append(
                SweepCell(
                    name=name,
                    teleop=teleop,
                    run_name=run_name,
                    logging_sub_folder="%s/%s/%s" % ("sweeps", DECAY_SWEEP, name),
                    boundary_blend=float(blend),
                    trials=int(trials),
                )
            )
    return cells


def ensemble_coeff_name(coeff: float) -> str:
    return "coeff_%s" % ("%g" % float(coeff))


def ensemble_coeff_cells(
    coeffs: Sequence[float] = ENSEMBLE_COEFFS,
    runs: Sequence[tuple] = ENSEMBLE_RUNS,
    trials: int = ENSEMBLE_TRIALS,
) -> List[SweepCell]:
    """Ensemble-coefficient screen. Two trials, horizon 1, blend off.

    The nodes also force those two settings when a coefficient is set. Passing
    them here keeps the launch command the same as the run that is logged.
    """
    cells = []
    for run_name, teleop in runs:
        for coeff in coeffs:
            coeff_s = "%g" % float(coeff)
            name = "%s/%s" % (run_name, ensemble_coeff_name(coeff))
            cells.append(
                SweepCell(
                    name=name,
                    teleop=teleop,
                    run_name=run_name,
                    logging_sub_folder="%s/%s/%s" % ("sweeps", ENSEMBLE_SWEEP, name),
                    boundary_blend=0.0,
                    n_action_steps=1,
                    temporal_ensemble_coeff=coeff_s,
                    trials=int(trials),
                )
            )
    return cells


def _mpc_ee_obs_cells(
    *,
    suffix: str,
    sweep: str,
    obs: str,
    env_state: str,
    boundary_blend: float,
    trials: int,
    n_action_steps: int,
) -> List[SweepCell]:
    prefix, teleop = "act_il_mpc_ee", "act_ee"
    cells = []
    for size in _EEPOSE_SIZES:
        run_name = "%s_%s_%s" % (prefix, size, suffix)
        cells.append(
            SweepCell(
                name=run_name,
                teleop=teleop,
                run_name=run_name,
                logging_sub_folder="%s/%s/%s" % ("sweeps", sweep, run_name),
                boundary_blend=float(boundary_blend),
                n_action_steps=int(n_action_steps),
                obs=str(obs),
                env_state=str(env_state),
                trials=int(trials),
            )
        )
    return cells


def ee_xyz_model_cells(
    boundary_blend: float = 0.5,
    trials: int = MODEL_TRIALS,
    n_action_steps: int = 12,
) -> List[SweepCell]:
    """Five mpc-ee sizes with ee_xyz as observation and environment state."""
    return _mpc_ee_obs_cells(
        suffix="xyz",
        sweep=MODEL_EE_XYZ_SWEEP,
        obs="ee_xyz",
        env_state="ee_xyz",
        boundary_blend=boundary_blend,
        trials=trials,
        n_action_steps=n_action_steps,
    )


def ee_xyz_clean_model_cells(
    boundary_blend: float = 0.5,
    trials: int = MODEL_TRIALS,
    n_action_steps: int = 12,
) -> List[SweepCell]:
    """ee_xyz mpc-ee sizes trained on IL_MPC_clean (``*_xyz_clean``)."""
    return _mpc_ee_obs_cells(
        suffix="xyz_clean",
        sweep=MODEL_EE_XYZ_CLEAN_SWEEP,
        obs="ee_xyz",
        env_state="ee_xyz",
        boundary_blend=boundary_blend,
        trials=trials,
        n_action_steps=n_action_steps,
    )


def mpc_ucmd_clean_model_cells(
    boundary_blend: float = 0.5,
    trials: int = MODEL_TRIALS,
    n_action_steps: int = 12,
) -> List[SweepCell]:
    """mpc u_cmd sizes trained on IL_MPC_clean (``act_il_mpc_ucmd_n<size>_clean``).

    Observation and environment state are the joint vector, as in ``models``.
    """
    cells = []
    for size in _EEPOSE_SIZES:
        run_name = "act_il_mpc_ucmd_%s_clean" % size
        cells.append(
            SweepCell(
                name=run_name,
                teleop="act",
                run_name=run_name,
                logging_sub_folder="%s/%s/%s"
                % ("sweeps", MODEL_MPC_UCMD_CLEAN_SWEEP, run_name),
                boundary_blend=float(boundary_blend),
                n_action_steps=int(n_action_steps),
                trials=int(trials),
            )
        )
    return cells


def ee_pose_obs_model_cells(
    boundary_blend: float = 0.5,
    trials: int = MODEL_TRIALS,
    n_action_steps: int = 12,
) -> List[SweepCell]:
    """Five mpc-ee sizes with ee_pose as observation and environment state."""
    return _mpc_ee_obs_cells(
        suffix="pose",
        sweep=MODEL_EE_POSE_OBS_SWEEP,
        obs="ee_pose",
        env_state="ee_pose",
        boundary_blend=boundary_blend,
        trials=trials,
        n_action_steps=n_action_steps,
    )


def eepose_model_cells(
    boundary_blend: float = 0.5,
    trials: int = MODEL_TRIALS,
    n_action_steps: int = 12,
) -> List[SweepCell]:
    """Five mpc-ee sizes on the env_state=ee_pose checkpoints.

    Run names are ``act_il_mpc_ee_n<size>_eepose``, including n25.
    """
    prefix, teleop = "act_il_mpc_ee", "act_ee"
    cells = []
    for size in _EEPOSE_SIZES:
        run_name = "%s_%s_eepose" % (prefix, size)
        cells.append(
            SweepCell(
                name=run_name,
                teleop=teleop,
                run_name=run_name,
                logging_sub_folder="%s/%s/%s"
                % ("sweeps", MODEL_EEPOSE_SWEEP, run_name),
                boundary_blend=float(boundary_blend),
                n_action_steps=int(n_action_steps),
                env_state="ee_pose",
                trials=int(trials),
            )
        )
    return cells


def direct_var_model_cells(
    boundary_blend: float = 0.5,
    trials: int = MODEL_TRIALS,
    n_action_steps: int = 12,
) -> List[SweepCell]:
    """Five direct-ucmd sizes trained on the variable demonstrations.

    Run names are ``act_il_direct_ucmd_n<size>_var``. Environment state is
    the joint vector (``obs_duplicate``).
    """
    cells = []
    for size in _EEPOSE_SIZES:
        run_name = "act_il_direct_ucmd_%s_var" % size
        cells.append(
            SweepCell(
                name=run_name,
                teleop="act",
                run_name=run_name,
                logging_sub_folder="%s/%s/%s"
                % ("sweeps", MODEL_DIRECT_VAR_SWEEP, run_name),
                boundary_blend=float(boundary_blend),
                n_action_steps=int(n_action_steps),
                env_state="obs_duplicate",
                trials=int(trials),
            )
        )
    return cells


def model_cells(
    boundary_blend: float = 0.5,
    trials: int = MODEL_TRIALS,
    n_action_steps: int = 12,
) -> List[SweepCell]:
    """Five sizes of direct-ucmd, mpc-ucmd, and mpc-ee. ``last`` checkpoint each."""
    cells = []
    for prefix, teleop in _MODEL_FAMILIES:
        for size in _MODEL_SIZES:
            run_name = model_run_name(prefix, size)
            cells.append(
                SweepCell(
                    name=run_name,
                    teleop=teleop,
                    run_name=run_name,
                    logging_sub_folder="%s/%s/%s" % ("sweeps", MODEL_SWEEP, run_name),
                    boundary_blend=float(boundary_blend),
                    n_action_steps=int(n_action_steps),
                    trials=int(trials),
                )
            )
    return cells


def trial_dirs(cell_dir: Path) -> List[Path]:
    """Timestamp session folders directly inside a cell directory."""
    cell_dir = Path(cell_dir)
    if not cell_dir.is_dir():
        return []
    found = [
        p for p in cell_dir.iterdir() if p.is_dir() and TIMESTAMP_DIR_RE.match(p.name)
    ]
    return sorted(found, key=lambda p: p.name)


def new_trial_dir(cell_dir: Path, before: Iterable[Path]) -> Optional[Path]:
    """The session folder created by the launch that just exited, if any."""
    previous = {Path(p).resolve() for p in before}
    created = [p for p in trial_dirs(cell_dir) if p.resolve() not in previous]
    if not created:
        return None
    return max(created, key=lambda p: p.name)


def after_trial_action(line: str) -> Optional[str]:
    """Map an operator line to keep, collision, delete, skip, or quit.

    Empty input keeps the trial. ``c`` keeps it and marks a collision.
    ``d`` deletes it and repeats the cell. ``s`` leaves the shortfall for a
    later resume and moves to the next cell. ``q`` resets the robot and stops.
    Anything else is a re-prompt.
    """
    key = str(line).strip().lower()
    if key in ("", "k", "keep"):
        return "keep"
    if key in ("c", "collision"):
        return "collision"
    if key in ("d", "delete"):
        return "delete"
    if key in ("s", "skip"):
        return "skip"
    if key in ("q", "quit"):
        return "quit"
    return None
