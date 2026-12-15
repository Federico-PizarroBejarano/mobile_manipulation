#!/usr/bin/env python3
"""Collect hardware teleop demonstrations.

Square starts a trial and Circle ends it. You drive with the joystick.
This script then asks what to do with the folder, backs the base up, and
homes to ``table``.

After Circle:

  Enter   keep the trial
  c       keep the trial and mark a collision
  d       delete that folder and repeat
  s       stop, leaving the count short
  q       back up, home, and stop

The positional argument is the logging folder under
``results/mpsf_experiments/teleop_table_wipe/``. A later run of the same
command fills that folder up to ``--trials``.

Requires thing.launch (robot + joystick) already running.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from mm_utils.hardware_sweep import (
    TABLE_WIPE_LOG_DIR,
    after_trial_action,
    new_trial_dir,
    trial_dirs,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder",
        help="Logging folder under the table-wipe results "
        "(for example IL_direct_var)",
    )
    p.add_argument(
        "--teleop",
        choices=("direct", "mpsf"),
        default="direct",
        help="Joystick mode (default: direct). mpsf is the constrained controller; "
        "stay in EE mode for those demonstrations.",
    )
    p.add_argument(
        "--trials",
        type=int,
        default=25,
        help="Kept timestamp folders to collect (default 25). q stops early.",
    )
    p.add_argument("--backup-distance", type=float, default=0.2)
    p.add_argument("--backup-speed", type=float, default=0.25)
    p.add_argument(
        "--home-max-vel",
        type=float,
        default=0.6,
        help="home.py --max-vel after the backup (default home.py cap is 0.3)",
    )
    p.add_argument("--home-name", default="table")
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Experiment YAML (default: teleop_table_wipe.yaml)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the folder, teleop mode, and saved count, then exit",
    )
    return p.parse_args(argv)


def logging_sub_folder(name: str) -> str:
    """Relative logging path. Rejects absolute paths and '..'."""
    raw = str(name).strip()
    text = raw.rstrip("/")
    parts = Path(text).parts
    if (
        not text
        or Path(raw).is_absolute()
        or raw.startswith("/")
        or not parts
        or any(part in ("", ".", "..") for part in parts)
        or any(ch.isspace() for ch in text)
    ):
        raise SystemExit(
            "folder must be a relative path under the table-wipe results: %s" % name
        )
    return text


def _rospack(package: str) -> Path:
    out = subprocess.check_output(
        ["rospack", "find", package], universal_newlines=True
    ).strip()
    return Path(out)


def _results_root() -> Path:
    return _rospack("mm_run") / "results" / TABLE_WIPE_LOG_DIR


def _default_config() -> Path:
    return _rospack("mm_run") / "config" / "mpsf_experiments" / "teleop_table_wipe.yaml"


def _tty_prompt(msg: str) -> str:
    with open("/dev/tty", "r") as tin, open("/dev/tty", "w") as tout:
        tout.write(msg)
        tout.flush()
        line = tin.readline()
        if line == "":
            raise EOFError("EOF on /dev/tty")
        return line.rstrip("\n")


def _launch(teleop: str, config: Path, folder: str) -> int:
    cmd = [
        "roslaunch",
        "mm_run",
        "hardware_teleop.launch",
        "config:=%s" % config,
        "teleop:=%s" % teleop,
        "logging_sub_folder:=%s" % folder,
        "record_bag:=true",
    ]
    print(
        "Square starts the trial. Circle ends it. Drive with the joystick.", flush=True
    )
    if teleop == "mpsf":
        print("Stay in EE mode for the whole trial.", flush=True)
    print(" ".join(cmd), flush=True)
    return int(subprocess.call(cmd, stdin=subprocess.DEVNULL))


def _backup(distance: float, speed: float) -> int:
    script = Path(__file__).resolve().parent / "backup_base.py"
    return int(
        subprocess.call(
            [
                sys.executable,
                str(script),
                "--distance",
                "%g" % float(distance),
                "--speed",
                "%g" % float(speed),
            ]
        )
    )


def _home(name: str, max_vel: float) -> int:
    home_py = (
        _rospack("mobile_manipulation_central") / "scripts" / "control" / "home.py"
    )
    return int(
        subprocess.call(
            [
                sys.executable,
                str(home_py),
                name,
                "--max-vel",
                "%g" % float(max_vel),
            ]
        )
    )


def _reset(args) -> None:
    print(
        "Backing up %.2fm, then homing to %s at max-vel %g."
        % (args.backup_distance, args.home_name, args.home_max_vel),
        flush=True,
    )
    rc = _backup(args.backup_distance, args.backup_speed)
    if rc != 0:
        print(
            "Backup failed (exit %d). Clear the arm yourself, then Enter to home." % rc,
            flush=True,
        )
        _tty_prompt("")
    rc = _home(args.home_name, args.home_max_vel)
    if rc != 0:
        print("home.py exited %d." % rc, flush=True)


def _ask(new_dir: Path) -> str:
    if new_dir is None or not Path(new_dir).is_dir():
        hint = "\nNo trial folder was saved.\n" "Enter = retry, s = stop, q = stop\n> "
        allowed = {"keep", "skip", "quit"}
    else:
        hint = (
            "\nTrial folder: %s\n"
            "Enter = keep, c = keep and mark a collision, "
            "d = delete and retry, s = stop, q = stop\n> " % new_dir
        )
        allowed = {"keep", "collision", "delete", "skip", "quit"}
    while True:
        action = after_trial_action(_tty_prompt(hint))
        if action in allowed:
            return action
        if "collision" in allowed:
            print("Enter, c, d, s, or q.", flush=True)
        else:
            print("Enter, s, or q.", flush=True)


def run_collect(args) -> int:
    if int(args.trials) < 1:
        raise SystemExit("--trials must be at least 1")
    config = Path(args.config) if args.config else _default_config()
    if not config.is_file():
        raise SystemExit("config not found: %s" % config)
    folder = logging_sub_folder(args.folder)
    root = _results_root()
    cell_dir = root / folder

    print("Results root: %s" % root, flush=True)
    print(
        "  %s  %d/%d  teleop=%s"
        % (folder, len(trial_dirs(cell_dir)), args.trials, args.teleop),
        flush=True,
    )
    if args.dry_run:
        return 0

    while len(trial_dirs(cell_dir)) < args.trials:
        done = len(trial_dirs(cell_dir))
        print(
            "\n=== %s  demo %d/%d  teleop=%s ==="
            % (folder, done + 1, args.trials, args.teleop),
            flush=True,
        )
        before = trial_dirs(cell_dir)
        _launch(args.teleop, config, folder)
        created = new_trial_dir(cell_dir, before)
        action = _ask(created)
        if action == "collision" and created is not None and created.is_dir():
            (created / "collision.txt").write_text("collision\n")
            print("Marked collision in %s" % created, flush=True)
        if action == "delete" and created is not None and created.is_dir():
            shutil.rmtree(created)
            print("Deleted %s" % created, flush=True)
        _reset(args)
        if action in ("quit", "skip"):
            print(
                "Stopped at %d/%d. Run the same command again to resume."
                % (len(trial_dirs(cell_dir)), args.trials),
                flush=True,
            )
            return 0
    print("Collection finished.", flush=True)
    return 0


def main(argv=None) -> int:
    return run_collect(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
