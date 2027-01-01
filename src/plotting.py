"""Plots. Trajectories are passed as {label: list of Ensembles}; step n is entry [n - 1]."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator

PINK_RED = LinearSegmentedColormap.from_list(
    "pink_to_red", ["#ffb3b3", "#ff4d4d", "#b30000", "#6e0707"])
NORM = Normalize(0, 1)
RUN_STYLE = {
    "exact": dict(color="black", ls="-", lw=1.2, label="exact"),
    "ideal": dict(color="#6b7280", ls="--", label="ideal (shots only)"),
    "forte-1": dict(color="#5B3FA0", ls="-", marker="o", ms=4, label="IonQ Forte-1 model"),
}


def _style(run):
    return RUN_STYLE.get(run, dict(ls="-", marker="o", ms=4, label=run))


def _colorbar(fig, axes, label, shrink=1.0):
    fig.colorbar(ScalarMappable(NORM, PINK_RED), ax=axes, pad=0.02, fraction=0.03,
                 shrink=shrink).set_label(label)


def _check_step(trajectories, step):
    for label, trajectory in trajectories.items():
        if not 1 <= step <= len(trajectory):
            raise ValueError(f"step must be between 1 and {len(trajectory)} for {label!r}")


def _past(step, n_past):
    first = 1 if n_past is None else max(1, step - n_past)
    return range(first, step)


# --- metrics against step -----------------------------------------------------

def plot_mixedness(tables, D_exact, ax=None):
    """Lambda (red) and D (blue) for each run, with the exact D."""
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    n = np.arange(1, len(D_exact) + 1)
    ax.plot(n, D_exact, color="black", lw=1.2, label=r"$D$ exact")
    for run, t in tables.items():
        if run == "exact":
            continue  # already drawn
        style = {k: v for k, v in _style(run).items() if k not in ("color", "label")}
        ax.plot(t["n"], t["D"], color="#1f6fb4", label=rf"$\tilde D$ {run}", **style)
        ax.plot(t["n"], t["Lambda"], color="#b30000", label=rf"$\Lambda$ {run}", **style)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set(xlabel="Step $n$", ylabel="Mixedness", ylim=(-0.05, 1.05))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8)
    return ax


def plot_metric(tables, key, ylabel, ax=None):
    """One metric against step for each run."""
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    for run, t in tables.items():
        ax.plot(t["n"], t[key], **_style(run))
    ax.set(xlabel="Step $n$", ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=8)
    return ax


# --- ensembles in the (phi, theta) plane --------------------------------------

def _format_angles(ax):
    ax.set(xlim=(0, 2 * np.pi), ylim=(0, np.pi), xlabel=r"$\phi$")
    ax.set_xticks(np.arange(5) * np.pi / 2,
                  [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_yticks([0, np.pi / 2, np.pi], [r"$0$", r"$\pi/2$", r"$\pi$"])


def plot_ensemble_angles(trajectories, step, n_past=None):
    """Directions at `step`, with earlier steps faint. n_past=0 shows only the current step."""
    _check_step(trajectories, step)
    fig, axes = plt.subplots(1, len(trajectories), figsize=(5.5 * len(trajectories), 4.5),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (label, trajectory) in zip(axes[0], trajectories.items()):
        for n in _past(step, n_past):
            theta, phi = trajectory[n - 1].angles
            ax.scatter(phi, theta, c=trajectory[n - 1].p, cmap=PINK_RED, norm=NORM,
                       s=30, alpha=0.2, edgecolors="none")
        theta, phi = trajectory[step - 1].angles
        ax.scatter(phi, theta, c=trajectory[step - 1].p, cmap=PINK_RED, norm=NORM,
                   s=120, edgecolors="black", linewidths=0.5)
        _format_angles(ax)
        ax.set_title(label)
    axes[0, 0].set_ylabel(r"$\theta$")
    fig.suptitle(f"Projected ensemble, step {step}", y=1.02)
    _colorbar(fig, axes[0], r"$p_j$")
    return fig


def plot_reduced_angles(trajectories, step, n_past=None):
    """Direction of r_S at `step`, colored by |r_S|."""
    _check_step(trajectories, step)
    fig, axes = plt.subplots(1, len(trajectories), figsize=(5.5 * len(trajectories), 4.5),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (label, trajectory) in zip(axes[0], trajectories.items()):
        for n in [*_past(step, n_past), step]:
            x, y, z = trajectory[n - 1].r_S
            length = np.linalg.norm([x, y, z])
            if length < 1e-12:
                continue  # fully mixed: no direction
            current = n == step
            ax.scatter(np.mod(np.arctan2(y, x), 2 * np.pi), np.arccos(np.clip(z / length, -1, 1)),
                       c=[length], cmap=PINK_RED, norm=NORM, s=150 if current else 60,
                       alpha=1 if current else 0.3,
                       edgecolors="black" if current else "none")
        _format_angles(ax)
        ax.set_title(f"{label}\n" + rf"$|r_S|$ = {np.linalg.norm(trajectory[step - 1].r_S):.3f}")
    axes[0, 0].set_ylabel(r"$\theta$")
    fig.suptitle(f"Reduced state, step {step}", y=1.05)
    _colorbar(fig, axes[0], r"$|r_S|$")
    return fig


# --- on the Bloch sphere ------------------------------------------------------

def draw_bloch_sphere(ax, elev=20, azim=35):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, np.pi, 30), indexing="ij")
    ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
                    color="lightgray", alpha=0.08, linewidth=0, shade=False, zorder=0)
    t = np.linspace(0, 2 * np.pi, 200)
    line = dict(color="gray", lw=0.8, alpha=0.6, zorder=1)
    ax.plot(np.cos(t), np.sin(t), 0 * t, **line)
    ax.plot(np.sin(t), 0 * t, np.cos(t), **line)
    ax.plot(0 * t, np.sin(t), np.cos(t), **line)
    for d in np.eye(3):
        ax.plot(*np.stack([-d, d]).T, color="gray", lw=0.6, ls="--", alpha=0.6, zorder=1)
    ax.text(0, 0, 1.18, r"$|0\rangle$", ha="center")
    ax.text(0, 0, -1.3, r"$|1\rangle$", ha="center")
    ax.text(1.25, 0, 0, r"$x$")
    ax.text(0, 1.2, 0, r"$y$")
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-1.05, 1.05))
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)


def _sphere_axes(count, elev, azim):
    fig = plt.figure(figsize=(5.5 * count, 5.5))
    axes = [fig.add_subplot(1, count, i + 1, projection="3d", computed_zorder=False)
            for i in range(count)]
    for ax in axes:
        draw_bloch_sphere(ax, elev, azim)
    return fig, axes


def plot_ensemble_sphere(trajectories, step, n_past=None, stems=False, elev=20, azim=35):
    """Members at `step` as Bloch vectors r_j, colored by p_j. Points at the back are faint."""
    _check_step(trajectories, step)
    fig, axes = _sphere_axes(len(trajectories), elev, azim)
    e, a = np.deg2rad([elev, azim])
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    for ax, (label, trajectory) in zip(axes, trajectories.items()):
        past = list(_past(step, n_past))
        for k, n in enumerate(past):
            ax.scatter(*trajectory[n - 1].r.T, c=trajectory[n - 1].p, cmap=PINK_RED, norm=NORM,
                       s=9, linewidths=0, alpha=0.08 + 0.32 * (k + 1) / len(past),
                       depthshade=False, zorder=2)
        ens = trajectory[step - 1]
        if stems:
            for r in ens.r:
                ax.plot(*np.stack([np.zeros(3), r]).T, color="gray", lw=0.8, alpha=0.6, zorder=3)
        front = ens.r @ view >= 0
        for mask, alpha, z in ((~front, 0.3, 3), (front, 1.0, 4)):
            if mask.any():
                ax.scatter(*ens.r[mask].T, c=ens.p[mask], cmap=PINK_RED, norm=NORM, s=30,
                           edgecolors="black", linewidths=0.5, alpha=alpha,
                           depthshade=False, zorder=z)
        ax.set_title(label)
    fig.suptitle(f"Projected ensemble, step {step}")
    _colorbar(fig, axes, r"$p_j$", shrink=0.7)
    return fig


# --- grids: one row per model or run, one column per kick ---------------------

def _grid_kicks(rows, kicks):
    if kicks is None:
        kicks = sorted(next(iter(rows.values())))
    for label, row in rows.items():
        absent = [n for n in kicks if n not in row]
        if absent:
            raise ValueError(f"{label!r} has no ensemble for kicks {absent}")
    return list(kicks)


def _trail(row, n, n_past):
    """Earlier kicks to draw behind kick n, oldest first."""
    return [m for m in sorted(row) if m < n and (n_past is None or m >= n - n_past)]


def _trail_alpha(k, count):
    """Older kicks are fainter."""
    return 0.15 + 0.35 * (k + 1) / count


def plot_snapshots_sphere(rows, kicks=None, title=None, n_past=None, elev=20, azim=35):
    """Bloch vectors r_j at chosen kicks, with the earlier ensembles as a trail.

    rows = {row label: {kick: ensemble}}. The trail uses every earlier kick in
    the row, so pass all kicks and choose the columns with `kicks`. The current
    members have a black outline and a line to the centre; the trail is small,
    without an outline, and fainter for older kicks. n_past limits the trail to
    that many kicks (0 for none).
    """
    kicks = _grid_kicks(rows, kicks)
    fig = plt.figure(figsize=(3.1 * len(kicks), 3.0 * len(rows)))
    e, a = np.deg2rad([elev, azim])
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    axes = []
    for i, (label, row) in enumerate(rows.items()):
        for k, n in enumerate(kicks):
            ax = fig.add_subplot(len(rows), len(kicks), i * len(kicks) + k + 1,
                                 projection="3d", computed_zorder=False)
            axes.append(ax)
            draw_bloch_sphere(ax, elev, azim)
            ax.set_box_aspect((1, 1, 1), zoom=1.25)
            past = _trail(row, n, n_past)
            for q, m in enumerate(past):
                ax.scatter(*row[m].r.T, c=row[m].p, cmap=PINK_RED, norm=NORM, s=12,
                           linewidths=0, alpha=_trail_alpha(q, len(past)),
                           depthshade=False, zorder=2)
            ens = row[n]
            for r, p, front in zip(ens.r, ens.p, ens.r @ view >= 0):
                color, alpha = PINK_RED(NORM(p)), 1.0 if front else 0.45
                ax.plot(*np.stack([np.zeros(3), r]).T, color=color, lw=1.2,
                        alpha=0.6 * alpha, zorder=3)
                ax.scatter(*r, color=color, s=38, edgecolors="black", linewidths=0.8,
                           alpha=alpha, depthshade=False, zorder=5 if front else 4)
            if i == 0:
                ax.set_title(f"kick {n}")
            if k == 0:
                ax.text2D(-0.08, 0.5, label, transform=ax.transAxes, rotation=90,
                          va="center", ha="center", fontsize=12)
    fig.subplots_adjust(left=0.03, right=0.9, wspace=0, hspace=0.08, top=0.87, bottom=0.02)
    _colorbar(fig, axes, r"$p_j$", shrink=0.7)
    if title:
        fig.suptitle(title, y=0.99)
    return fig


def plot_snapshots_angles(rows, kicks=None, title=None, n_past=None, pole=0.1):
    """Directions (theta_j, phi_j) at chosen kicks, with the earlier ensembles as a trail.

    Takes the same rows, kicks and n_past as plot_snapshots_sphere. phi has no
    meaning at the poles and is mostly shot noise close to them, so members
    within `pole` radians of a pole are drawn as a horizontal bar.
    """
    kicks = _grid_kicks(rows, kicks)
    fig, axes = plt.subplots(len(rows), len(kicks), squeeze=False, sharex=True, sharey=True,
                             figsize=(3.1 * len(kicks), 2.7 * len(rows)),
                             layout="constrained")

    def draw(ax, ens, current, alpha):
        theta, phi = ens.angles
        phi = np.where(2 * np.pi - phi < 1e-6, 0, phi)  # rounding just below 0
        at_pole = np.minimum(theta, np.pi - theta) < pole
        for t, p in zip(theta[at_pole], ens.p[at_pole]):
            ax.plot([0, 2 * np.pi], [t, t], color=PINK_RED(NORM(p)), lw=4 if current else 1.5,
                    alpha=0.8 * alpha, solid_capstyle="butt", zorder=3 if current else 2)
        ax.scatter(phi[~at_pole], theta[~at_pole], c=ens.p[~at_pole], cmap=PINK_RED, norm=NORM,
                   s=75 if current else 22, alpha=alpha, clip_on=False,
                   edgecolors="black" if current else "none", linewidths=0.8,
                   zorder=4 if current else 2)

    for i, (label, row) in enumerate(rows.items()):
        for ax, n in zip(axes[i], kicks):
            _format_angles(ax)
            ax.set(ylim=(-0.15, np.pi + 0.15), xlabel=r"$\phi$" if i == len(rows) - 1 else "")
            past = _trail(row, n, n_past)
            for q, m in enumerate(past):
                draw(ax, row[m], False, _trail_alpha(q, len(past)))
            draw(ax, row[n], True, 1.0)
            if i == 0:
                ax.set_title(f"kick {n}")
        axes[i, 0].set_ylabel(f"{label}\n" + r"$\theta$")
    _colorbar(fig, axes, r"$p_j$")
    if title:
        fig.suptitle(title)
    return fig


def plot_reduced_sphere(trajectories, step, elev=20, azim=35):
    """r_S at `step` as an arrow, with its path so far."""
    _check_step(trajectories, step)
    fig, axes = _sphere_axes(len(trajectories), elev, azim)
    for ax, (label, trajectory), color in zip(axes, trajectories.items(),
                                              plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        path = np.array([ens.r_S for ens in trajectory[:step]])
        ax.plot(*path.T, color=color, lw=1, alpha=0.4, zorder=2)
        ax.scatter(*path[:-1].T, color=color, s=12, alpha=0.4, depthshade=False, zorder=2)
        ax.quiver(0, 0, 0, *path[-1], color=color, lw=2.5, arrow_length_ratio=0.12, zorder=4)
        ax.set_title(f"{label}\n" + rf"$|r_S|$ = {np.linalg.norm(path[-1]):.3f}")
    fig.suptitle(f"Reduced state, step {step}")
    return fig


def make_gif(plot, trajectories, path, steps=None, seconds_per_frame=0.8, dpi=100, **kwargs):
    """Animate any plot above that takes (trajectories, step)."""
    import imageio.v2 as imageio

    steps = steps or min(len(t) for t in trajectories.values())
    frames = []
    for step in range(1, steps + 1):
        fig = plot(trajectories, step, **kwargs)
        fig.set_dpi(dpi)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # GIF frame durations are given in milliseconds.
    imageio.mimsave(path, frames, duration=1000 * seconds_per_frame, loop=0)
