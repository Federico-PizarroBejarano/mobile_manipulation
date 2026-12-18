"""Export per-trial user-study metrics from teleop session logs.

Only sessions under the configured user names are included. Edit
``DEFAULT_USERS`` or pass ``--users`` to change that list.

Each trial is trimmed to the robot's motion. The window starts at the first
sustained motion (idle time and brief stick flicks before it are dropped) and
ends at the last motion, so time spent before starting or after finishing is
not counted. ``duration_s`` and ``base_path_length_m`` use that window, and
``mode_switch_count`` counts switches up to its end (choosing the starting mode
before moving counts). The columns read from ``metrics/metrics.npz`` cover the
full log. ``start_s`` and ``end_s`` give the window in seconds from the log start.

Known bad trials are listed in ``results/mpsf_experiments/user_study_corrections.csv``.
All rows match on task, user, and session; backend and trial are only checked.
Rows with action ``exclude`` drop a session (practice or test runs). Rows with
action ``override`` narrow the window with ``start_s`` and/or ``end_s``. Rows
with action ``flag`` are printed and left unchanged. Each export copies that
file next to the metrics CSV.

Sessions logged without a ``trial`` field (``prompt_trial_metadata: false``)
are numbered 1, 2, 3 by session timestamp within their task, user, and backend.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

import numpy as np

# Users included by default. Pass --users to override.
DEFAULT_USERS = (
    "mo",
    "ali",
    "wenda",
    "raghav",
    "sebas",
    "sat",
    "abi",
    "ashley",
    "expert",
)

DEFAULT_TASKS = ("teleop_tray", "teleop_table_wipe")

COLUMNS = (
    "task",
    "user",
    "backend",
    "trial",
    "session",
    "start_s",
    "end_s",
    "duration_s",
    "path_coverage",
    "path_coverage_table1",
    "path_coverage_table2",
    "state_violation_count",
    "state_violation_steps",
    "state_violation_max",
    "mean_jerk",
    "mode_switch_count",
    "base_path_length_m",
    "collisions",
    "protective_stops",
    "singularities",
    "bottle_drops",
)

# Sheet names that do not match the results folder.
_INCIDENT_USER_NAMES = {
    "mohammed": "mo",
    "mo": "mo",
    "ali": "ali",
    "wenda": "wenda",
    "sebastian": "sebas",
    "sebas": "sebas",
    "raghav": "raghav",
    "sat": "sat",
    "satoshi": "sat",
    "abhishek": "abi",
    "abi": "abi",
    "ashley": "ashley",
    "expert": "expert",
}
_INCIDENT_TASKS = {"t": "tray", "w": "table_wipe"}
_INCIDENT_BACKENDS = {"m": "mpsf", "d": "direct"}
_INCIDENT_EVENT_PATTERNS = (
    ("bottle_drops", re.compile(r"fall|bottle", re.I)),
    ("protective_stops", re.compile(r"pro(?:tective)?[\s-]*stop", re.I)),
    ("singularities", re.compile(r"singu", re.I)),
    ("collisions", re.compile(r"collis|colls", re.I)),
)

_BASE_EE_MODES = (0, 1)

# Motion trimming. Speed is the larger of the base (x, y) and EE position
# speeds, averaged over MOTION_SMOOTH_S. Moving stretches separated by less
# than MOTION_GAP_S are merged.
MOTION_SPEED_MPS = 0.02
MOTION_SMOOTH_S = 0.5
MOTION_GAP_S = 2.0
MOTION_MIN_START_S = 3.0


def default_results_dir() -> Path | None:
    candidate = Path(__file__).resolve().parents[3] / "results"
    if (candidate / "mpsf_experiments").is_dir():
        return candidate
    return None


def task_label(task_dir_name: str) -> str:
    prefix = "teleop_"
    if task_dir_name.startswith(prefix):
        return task_dir_name[len(prefix) :]
    return task_dir_name


def _scalar(value):
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    if arr.size == 1:
        return arr.reshape(-1)[0]
    raise ValueError(f"expected a scalar, got shape {arr.shape}")


def trial_duration_s(ts: np.ndarray) -> float:
    ts = np.asarray(ts, dtype=float).reshape(-1)
    if ts.size < 2:
        return 0.0
    return float(ts[-1] - ts[0])


def mode_switch_count(modes: np.ndarray) -> int:
    """Count base↔ee changes. The initial mode is not a switch."""
    count = 0
    prev = None
    for raw in np.asarray(modes).reshape(-1):
        mode = int(raw)
        if mode not in _BASE_EE_MODES:
            continue
        if prev is not None and mode != prev:
            count += 1
        prev = mode
    return count


def base_path_length_m(base_pose: np.ndarray) -> float:
    """Arc length of base x,y. Yaw is ignored."""
    xy = np.asarray(base_pose, dtype=float)
    if xy.ndim == 1:
        xy = xy.reshape(-1, 3)
    if xy.shape[0] < 2:
        return 0.0
    steps = np.diff(xy[:, :2], axis=0)
    return float(np.sum(np.linalg.norm(steps, axis=1)))


def state_violations(samples) -> tuple[int, int, float] | None:
    """Return (count, n_steps, max) for logged state-bound violations."""
    samples = np.asarray(samples, dtype=object).reshape(-1)
    if samples.size == 0:
        return None
    count = 0
    max_v = -np.inf
    n = 0
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        state = sample.get("state")
        if not isinstance(state, dict):
            continue
        n += 1
        count += int(state.get("violations", 0) > 0)
        max_v = max(max_v, float(state.get("max", -np.inf)))
    if n == 0:
        return None
    return count, n, float(max_v)


def _optional_float(payload, key: str) -> float | None:
    if key not in payload.files:
        return None
    value = payload[key]
    if np.asarray(value).size == 0:
        return None
    return float(_scalar(value))


def _mean_jerk(payload) -> float | None:
    if "mean_jerk" in payload.files:
        return _optional_float(payload, "mean_jerk")
    if "jerks" not in payload.files:
        return None
    jerks = np.asarray(payload["jerks"], dtype=float).reshape(-1)
    if jerks.size == 0:
        return None
    return float(np.mean(jerks))


def _fmt(value, digits: int) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def _moving_segments(ts, base_pose, ee_pose):
    """Return merged ``[start, end]`` intervals where the base or EE moves."""
    dt = np.diff(ts)
    base_step = np.linalg.norm(np.diff(base_pose[:, :2], axis=0), axis=1)
    ee_step = np.linalg.norm(np.diff(ee_pose[:, :3], axis=0), axis=1)
    speed = np.maximum(base_step, ee_step) / dt
    width = max(1, int(round(MOTION_SMOOTH_S / np.median(dt))))
    speed = np.convolve(speed, np.ones(width) / width, mode="same")
    moving = np.concatenate([[False], speed > MOTION_SPEED_MPS, [False]])
    edges = np.flatnonzero(np.diff(moving.astype(int)))
    segments = []
    for first, last in zip(edges[::2], edges[1::2]):
        start, end = ts[first], ts[last]
        if segments and start - segments[-1][1] < MOTION_GAP_S:
            segments[-1][1] = end
        else:
            segments.append([start, end])
    return segments


def motion_window(ts, base_pose, ee_pose) -> tuple[float, float]:
    """First sustained motion to last motion, in seconds from ``ts[0]``.

    Motion shorter than ``MOTION_MIN_START_S`` that is followed by a pause of
    at least ``MOTION_GAP_S`` (a stick flick before the operator starts) does
    not start the trial.
    """
    segments = _moving_segments(ts, base_pose, ee_pose)
    sustained = [seg for seg in segments if seg[1] - seg[0] >= MOTION_MIN_START_S]
    if not sustained:
        raise ValueError("no sustained motion")
    return float(sustained[0][0]), float(segments[-1][1])


def session_row(task, user, session_dir: Path, window=None) -> dict[str, str]:
    """Metrics for one session. ``window`` is an optional ``(start_s, end_s)``
    override; either bound may be ``None``."""
    control_path = session_dir / "control" / "data.npz"
    with np.load(control_path, allow_pickle=True) as control:
        backend = str(_scalar(control["teleop_backend"]))
        trial = int(_scalar(control["trial"])) if "trial" in control.files else None
        ts = np.asarray(control["ts"], dtype=float).reshape(-1)
        ts = ts - ts[0]
        base_pose = np.asarray(control["base_pose"], dtype=float).reshape(ts.size, -1)
        ee_pose = np.asarray(control["ee_pose"], dtype=float).reshape(ts.size, -1)
        modes = np.asarray(control["teleop_mode"]).reshape(-1)
    if modes.size != ts.size:
        raise ValueError(f"{control_path}: teleop_mode and ts lengths differ")

    start, end = motion_window(ts, base_pose, ee_pose)
    if window is not None:
        if window[0] is not None:
            start = max(start, window[0])
        if window[1] is not None:
            end = min(end, window[1])
    if end <= start:
        raise ValueError(f"{session_dir}: empty window {start:.3f}-{end:.3f} s")
    # Override bounds are rounded to 1 ms, so allow half of that.
    inside = (ts >= start - 5e-4) & (ts <= end + 5e-4)
    duration = end - start
    # Selecting the starting mode before moving is part of the task, so
    # switches are counted from the log start.
    switches = mode_switch_count(modes[ts <= end + 5e-4])
    path_length = base_path_length_m(base_pose[inside])

    coverage = None
    coverage_table1 = None
    coverage_table2 = None
    violations = None
    jerk = None
    metrics_path = session_dir / "metrics" / "metrics.npz"
    if metrics_path.is_file():
        with np.load(metrics_path, allow_pickle=True) as metrics:
            coverage = _optional_float(metrics, "path_coverage")
            coverage_table1 = _optional_float(metrics, "path_coverage_table1")
            coverage_table2 = _optional_float(metrics, "path_coverage_table2")
            if "constraint_violations" in metrics.files:
                violations = state_violations(metrics["constraint_violations"])
            jerk = _mean_jerk(metrics)
    else:
        print(f"Missing metrics: {metrics_path}", file=sys.stderr)

    if violations is None:
        vio_count, vio_steps, vio_max = "", "", ""
    else:
        vio_count = str(violations[0])
        vio_steps = str(violations[1])
        vio_max = _fmt(violations[2], 6)

    return {
        "task": task,
        "user": user,
        "backend": backend,
        "trial": "" if trial is None else str(trial),
        "session": session_dir.name,
        "start_s": _fmt(start, 3),
        "end_s": _fmt(end, 3),
        "duration_s": _fmt(duration, 3),
        "path_coverage": _fmt(coverage, 4),
        "path_coverage_table1": _fmt(coverage_table1, 4),
        "path_coverage_table2": _fmt(coverage_table2, 4),
        "state_violation_count": vio_count,
        "state_violation_steps": vio_steps,
        "state_violation_max": vio_max,
        "mean_jerk": _fmt(jerk, 4),
        "mode_switch_count": str(switches),
        "base_path_length_m": _fmt(path_length, 4),
    }


def iter_sessions(results_dir: Path, tasks: tuple[str, ...], users: tuple[str, ...]):
    root = Path(results_dir) / "mpsf_experiments"
    for task_dir_name in tasks:
        task_dir = root / task_dir_name
        if not task_dir.is_dir():
            print(f"Missing task directory: {task_dir}", file=sys.stderr)
            continue
        label = task_label(task_dir_name)
        for user in users:
            user_dir = task_dir / user
            if not user_dir.is_dir():
                print(
                    f"No sessions for user {user!r} in {task_dir_name}", file=sys.stderr
                )
                continue
            for control_npz in sorted(user_dir.rglob("control/data.npz")):
                yield label, user, control_npz.parent.parent


def number_unlogged_trials(rows) -> None:
    """Number trials by session order where the log has no ``trial`` field."""
    groups = {}
    for row in rows:
        groups.setdefault((row["task"], row["user"], row["backend"]), []).append(row)
    for key, group in groups.items():
        unnumbered = [row for row in group if not row["trial"]]
        if not unnumbered:
            continue
        if len(unnumbered) != len(group):
            raise ValueError(f"Some but not all trials of {key} log a trial number")
        group.sort(key=lambda row: row["session"])
        for index, row in enumerate(group, start=1):
            row["trial"] = str(index)


def collect_rows(results_dir: Path, tasks, users, corrections):
    """Read sessions, drop excluded ones, and apply override windows.

    Returns the rows and the ``(task, user, session)`` keys of every session found.
    """
    rows = []
    seen = set()
    for task, user, session_dir in iter_sessions(results_dir, tasks, users):
        seen.add((task, user, session_dir.name))
        correction = corrections.get((task, user, session_dir.name))
        if correction is not None and correction["action"] == "exclude":
            continue
        window = None
        if correction is not None and correction["action"] == "override":
            window = correction["window"]
        rows.append(session_row(task, user, session_dir, window))
    number_unlogged_trials(rows)
    rows.sort(
        key=lambda row: (
            row["task"],
            row["user"],
            row["backend"],
            int(row["trial"]),
            row["session"],
        )
    )
    return rows, seen


def default_corrections_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "results"
        / "mpsf_experiments"
        / "user_study_corrections.csv"
    )


def _optional_seconds(raw, field):
    text = (raw.get(field) or "").strip()
    return float(text) if text else None


def load_corrections(path: Path):
    """Map ``(task, user, session)`` to the correction row for that session."""
    corrections = {}
    with Path(path).open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {
            "action",
            "task",
            "user",
            "backend",
            "trial",
            "session",
            "start_s",
            "end_s",
            "note",
        }
        missing -= set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for line_no, raw in enumerate(reader, start=2):
            action = (raw.get("action") or "").strip()
            if not action:
                continue
            if action not in ("override", "flag", "exclude"):
                raise ValueError(f"{path}:{line_no}: unknown action {action!r}")
            key = (raw["task"], raw["user"], raw["session"])
            if key in corrections:
                raise ValueError(f"{path}:{line_no}: second row for {key}")
            window = (
                _optional_seconds(raw, "start_s"),
                _optional_seconds(raw, "end_s"),
            )
            if action == "override" and window == (None, None):
                raise ValueError(f"{path}:{line_no}: override has no start_s or end_s")
            corrections[key] = {
                "action": action,
                "backend": raw["backend"].strip(),
                "trial": raw["trial"].strip(),
                "window": window,
                "note": (raw.get("note") or "").strip(),
            }
    return corrections


def check_corrections(rows, corrections, seen_sessions):
    """Return correction keys that match no session or disagree with it."""
    by_key = {(row["task"], row["user"], row["session"]): row for row in rows}
    problems = []
    for key, correction in corrections.items():
        if key not in seen_sessions:
            problems.append((key, "no such session"))
            continue
        row = by_key.get(key)
        if row is None:
            continue  # excluded
        for field in ("backend", "trial"):
            if correction[field] and correction[field] != row[field]:
                problems.append(
                    (key, f"{field} is {row[field]}, not {correction[field]}")
                )
    return problems


def _parse_incident_note(text):
    """Count the four recorded incident types in one trial note.

    Clauses that are not one of those types (for example a backwards wipe)
    are returned separately so they can be printed.
    """
    counts = {name: 0 for name, _pattern in _INCIDENT_EVENT_PATTERNS}
    ignored = []
    for clause in re.split(r"[,;]", text or ""):
        clause = clause.strip()
        if not clause:
            continue
        number = re.search(r"\d+", clause)
        count = int(number.group()) if number else 1
        matched = False
        for name, pattern in _INCIDENT_EVENT_PATTERNS:
            if pattern.search(clause):
                counts[name] += count
                matched = True
                break
        if not matched:
            ignored.append(clause)
    return counts, ignored


def _order_tokens(text, mapping):
    parts = [part.strip().lower() for part in re.split(r"\s*->\s*", text.strip())]
    if len(parts) != 2 or any(part not in mapping for part in parts):
        raise ValueError(f"Expected two codes joined by '->', got {text!r}")
    return [mapping[part] for part in parts]


def load_incidents(path: Path):
    """Map ``(user, task, backend, chronological_trial)`` to incident counts.

    Trial 1/2/3 in the sheet is the order the conditions were run, which is
    session-timestamp order. It is not always the ``trial`` field in the log
    (Mo's MPSF wipes are stored as trials 2, 3, and 4).
    """
    incidents = {}
    ignored_notes = []
    with Path(path).open(newline="") as fh:
        rows = list(csv.reader(fh))
    for raw in rows:
        if len(raw) < 4:
            continue
        name = raw[1].strip()
        task_order = raw[2].strip()
        approach_order = raw[3].strip()
        if not re.fullmatch(r"[WwTt]\s*->\s*[WwTt]", task_order):
            continue
        if not name:
            continue
        user = _INCIDENT_USER_NAMES.get(name.lower())
        if user is None:
            raise ValueError(f"Unknown user name in {path}: {name!r}")
        tasks = _order_tokens(task_order, _INCIDENT_TASKS)
        backends = _order_tokens(approach_order, _INCIDENT_BACKENDS)
        cells = raw[4:16]
        if len(cells) < 12:
            cells = cells + [""] * (12 - len(cells))
        conditions = (
            (tasks[0], backends[0]),
            (tasks[0], backends[1]),
            (tasks[1], backends[0]),
            (tasks[1], backends[1]),
        )
        for condition_index, (task, backend) in enumerate(conditions):
            for trial_index in range(3):
                note = cells[condition_index * 3 + trial_index].strip()
                counts, ignored = _parse_incident_note(note)
                key = (user, task, backend, trial_index + 1)
                if key in incidents:
                    raise ValueError(f"Duplicate incident row for {key}")
                incidents[key] = counts
                for clause in ignored:
                    ignored_notes.append((key, clause))
    return incidents, ignored_notes


def apply_incidents(rows, incidents):
    """Fill incident columns using chronological trial order within each condition.

    Users who do not appear in the notes at all (the expert) are filled with
    zeros. A user who does appear, but is missing a condition, is left blank.
    """
    noted_users = {key[0] for key in incidents}
    groups = {}
    for row in rows:
        groups.setdefault((row["user"], row["task"], row["backend"]), []).append(row)
    missing = []
    unlisted = set()
    zeros = {name: 0 for name, _pattern in _INCIDENT_EVENT_PATTERNS}
    for key, group in groups.items():
        group.sort(key=lambda row: row["session"])
        for index, row in enumerate(group, start=1):
            if key[0] not in noted_users:
                counts = zeros
                unlisted.add(key[0])
            else:
                counts = incidents.get((key[0], key[1], key[2], index))
            if counts is None:
                missing.append((*key, row["session"]))
                for name in zeros:
                    row[name] = ""
                continue
            for name, value in counts.items():
                row[name] = str(value)
    return missing, sorted(unlisted)


def write_csv(rows, output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=default_results_dir(),
        help="Directory that contains mpsf_experiments/ (default: mm_run/results)",
    )
    parser.add_argument(
        "--users",
        nargs="+",
        default=list(DEFAULT_USERS),
        help=f"User folder names to include (default: {' '.join(DEFAULT_USERS)})",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(DEFAULT_TASKS),
        help=f"Task folder names (default: {' '.join(DEFAULT_TASKS)})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV path (default: <results>/mpsf_experiments/user_study_metrics.csv)",
    )
    parser.add_argument(
        "--corrections",
        type=Path,
        default=default_corrections_path(),
        help=(
            "CSV of override and flag rows "
            "(default: results/mpsf_experiments/user_study_corrections.csv)"
        ),
    )
    args = parser.parse_args(argv)

    if args.results is None or not (Path(args.results) / "mpsf_experiments").is_dir():
        print(
            "Pass --results pointing at the mm_run results directory.", file=sys.stderr
        )
        return 1

    output = args.output
    if output is None:
        output = Path(args.results) / "mpsf_experiments" / "user_study_metrics.csv"

    corrections_path = Path(args.corrections)
    if not corrections_path.is_file():
        print(f"Missing corrections file: {corrections_path}", file=sys.stderr)
        return 1

    try:
        corrections = load_corrections(corrections_path)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    users = tuple(args.users)
    tasks = tuple(args.tasks)
    try:
        rows, seen = collect_rows(Path(args.results), tasks, users, corrections)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    problems = check_corrections(rows, corrections, seen)
    incidents_path = output.with_name("user_study_incidents.csv")
    if not incidents_path.is_file():
        print(f"Missing incident notes: {incidents_path}", file=sys.stderr)
        return 1
    try:
        incidents, ignored_notes = load_incidents(incidents_path)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    missing_incidents, unlisted_users = apply_incidents(rows, incidents)
    write_csv(rows, output)

    beside = output.with_name("user_study_corrections.csv")
    if corrections_path.resolve() != beside.resolve():
        beside.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(corrections_path, beside)

    print(f"Wrote {len(rows)} trials to {output}")
    for action in ("exclude", "override", "flag"):
        matched = [
            (key, c)
            for key, c in corrections.items()
            if c["action"] == action and key in seen
        ]
        print(f"{action} ({len(matched)}):")
        for (task, user, session), correction in matched:
            print(f"  {task} {user} {session}: {correction['note']}")
    for key, problem in problems:
        print(f"Correction {key}: {problem}", file=sys.stderr)
    if unlisted_users:
        print(
            "No incident notes for "
            + ", ".join(unlisted_users)
            + "; those trials were filled with zeros."
        )
    if ignored_notes:
        print("Incident notes that are not collisions, stops, singularities, or drops:")
        for key, clause in ignored_notes:
            user, task, backend, trial = key
            print(f"  {user} {task} {backend} run {trial}: {clause}")
    if missing_incidents:
        print("No incident row for these trials (columns left blank):", file=sys.stderr)
        for item in missing_incidents:
            print(f"  {item}", file=sys.stderr)
    if problems or missing_incidents:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
