"""Base paths of the N=25 end-effector policy with and without the cylinder.

Writes a pgfplots figure for the paper. Faint lines are the no-obstacle sweep
trials; bold lines are the trials with the cylinder on the demonstrated base
path. For the first trial of each, the base collision footprint (the two base
spheres of mm_assets thing/xacro/collision.urdf.xacro) is drawn at its closest
approach to the cylinder. Axes match figs/cost_base_paths.tex: along-table -y
horizontally, across-table x vertically.

  python3 mm_run/src/mm_run/scripts/plot_il_obstacle.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[4]
RESULTS = REPO / "mm_run" / "results" / "mpsf_experiments" / "teleop_table_wipe"
NO_OBS = RESULTS / "sweeps" / "models_ee_xyz_clean" / "act_il_mpc_ee_n25_xyz_clean"
OBS = RESULTS / "pilots" / "mpc_ee_xyz_clean_obs"
OBS_SCENE = (
    REPO / "mm_run" / "config" / "mpsf_experiments" / "scenes" / "table_wipe_obs.yaml"
)
OUT = REPO / "docs" / "paper" / "figs" / "il_obstacle_base.tex"

# Base collision spheres in the base frame: (x offset, radius).
BASE_SPHERES = ((0.1, 0.39), (-0.05, 0.39))

# Table tops (world x range, world y range), as in figs/cost_base_paths.tex.
TABLES = (
    ("Table 1", (0.6993, 1.4867), (-1.5240, 0.0)),
    ("Table 2", (0.7946, 1.3915), (-2.5273, -1.5240)),
)


def trial_dirs(root: Path):
    dirs = sorted(d for d in root.iterdir() if (d / "control" / "data.npz").is_file())
    if not dirs:
        raise SystemExit("no trials under %s" % root)
    return dirs


def base_pose(trial: Path) -> np.ndarray:
    return np.load(trial / "control" / "data.npz")["base_pose"]


def sphere_centers(pose) -> np.ndarray:
    x, y, th = pose
    return np.array(
        [[x + dx * np.cos(th), y + dx * np.sin(th)] for dx, _ in BASE_SPHERES]
    )


def closest_pose(poses: np.ndarray, cyl) -> np.ndarray:
    """Base pose whose footprint has the smallest signed distance to the cylinder."""
    cx, cy, cr = cyl
    gaps = [
        min(
            np.hypot(*(c - (cx, cy))) - r
            for c, (_, r) in zip(sphere_centers(p), BASE_SPHERES)
        )
        - cr
        for p in poses
    ]
    return poses[int(np.argmin(gaps))]


def footprint_outline(pose) -> np.ndarray:
    """Outline of the union of the base spheres, ordered by angle about the base."""
    centers = sphere_centers(pose)
    th = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    pts = []
    for i, (c, (_, r)) in enumerate(zip(centers, BASE_SPHERES)):
        ring = c + r * np.stack([np.cos(th), np.sin(th)], axis=1)
        others = [
            (oc, orad)
            for j, (oc, (_, orad)) in enumerate(zip(centers, BASE_SPHERES))
            if j != i
        ]
        keep = np.all([np.hypot(*(ring - oc).T) >= orad for oc, orad in others], axis=0)
        pts.append(ring[keep])
    pts = np.concatenate(pts)
    mid = centers.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - mid[1], pts[:, 0] - mid[0]))]


def closed_path(xy: np.ndarray) -> str:
    return " -- ".join("(axis cs:%.4f,%.4f)" % (-y, x) for x, y in xy) + " -- cycle"


def cylinder(scene: Path):
    for c in yaml.safe_load(scene.read_text())["cylinder"]:
        if c["name"] == "cylinder_1":
            return float(c["xyz"][0]), float(c["xyz"][1]), float(c["radius"])
    raise SystemExit("cylinder_1 not in %s" % scene)


def plot_coords(xy: np.ndarray) -> str:
    # Plot frame: horizontal = -y, vertical = x.
    return "\n".join("%.4f %.4f" % (-y, x) for x, y in xy)


def path_plot(xy: np.ndarray, style: str) -> str:
    return "\\addplot [%s, forget plot]\ntable {%%\n%s\n};\n" % (
        style,
        plot_coords(xy[::2]),
    )


def render(no_obs, obs, cyl) -> str:
    cx, cy, cr = cyl
    th = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    circle = closed_path(np.stack([cx + cr * np.cos(th), cy + cr * np.sin(th)], axis=1))
    out = [
        "\\begin{tikzpicture}",
        "\\definecolor{ilEe}{RGB}{30,110,70}",
        "\\definecolor{ilFaint}{RGB}{86,101,115}",
        "\\definecolor{obsFill}{RGB}{205,97,85}",
        "\\definecolor{obsEdge}{RGB}{146,43,33}",
        "\\definecolor{tableFill}{RGB}{213,216,220}",
        "\\definecolor{tableEdge}{RGB}{86,101,115}",
        "\\definecolor{tableText}{RGB}{44,62,80}",
        "\\begin{axis}[",
        "axis equal image,",
        "width=8.0cm,",
        "height=6.15cm,",
        "xmin=-0.05, xmax=2.7,",
        "ymin=-0.65, ymax=1.6,",
        "xlabel={Along-table $-y$ [m]},",
        "ylabel={Across-table $x$ [m]},",
        "label style={font=\\small},",
        "tick label style={font=\\small},",
        "legend style={font=\\scriptsize, draw=none, fill=none, at={(0.98,0.02)}, "
        "anchor=south east, inner sep=1pt, row sep=0.5pt},",
        "legend cell align={left},",
        "xmajorgrids, ymajorgrids,",
        "grid style={gray!20},",
        "tick align=outside,",
        "tick pos=left,",
        "]",
    ]
    for name, (x0, x1), (y0, y1) in TABLES:
        out.append(
            "\\fill[tableFill, draw=tableEdge, line width=0.6pt] "
            "(axis cs:%.4f,%.4f) rectangle (axis cs:%.4f,%.4f);" % (-y1, x0, -y0, x1)
        )
        out.append(
            "\\node[font=\\scriptsize, text=tableText] at (axis cs:%.4f,%.4f) {%s};"
            % (-(y0 + y1) / 2.0, (x0 + x1) / 2.0, name)
        )
    out.append("\\fill[obsFill, draw=obsEdge, line width=0.6pt] %s;" % circle)
    out.append(
        "\\node[font=\\scriptsize, text=white] at (axis cs:%.4f,%.4f) {Cylinder};"
        % (-cy, cx)
    )
    out.append(
        "\\draw[ilFaint, dashed, line width=0.5pt] %s;"
        % closed_path(footprint_outline(closest_pose(no_obs[0], cyl)))
    )
    out.append(
        "\\draw[ilEe, line width=0.7pt] %s;"
        % closed_path(footprint_outline(closest_pose(obs[0], cyl)))
    )
    for poses in obs:
        out.append(path_plot(poses[:, :2], "line width=0.9pt, ilEe"))
    for poses in no_obs:
        out.append(path_plot(poses[:, :2], "line width=0.5pt, ilFaint, opacity=0.8"))
    out += [
        "\\addlegendimage{line width=0.5pt, ilFaint, opacity=0.8}",
        "\\addlegendentry{Without obstacle}",
        "\\addlegendimage{line width=0.9pt, ilEe}",
        "\\addlegendentry{With cylinder}",
        "\\end{axis}",
        "\\end{tikzpicture}",
        "",
    ]
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    no_obs = [base_pose(d) for d in trial_dirs(NO_OBS)]
    obs = [base_pose(d) for d in trial_dirs(OBS)]
    args.out.write_text(render(no_obs, obs, cylinder(OBS_SCENE)))
    print(
        "Wrote %s (%d no-obstacle, %d obstacle trials)"
        % (args.out, len(no_obs), len(obs))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
