from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import animation, cm, colors
from matplotlib import pyplot as plt

PUBLICATION_DPI = 320


def style_axis(
    axis,
    *,
    title: str,
    xlabel: str | None = None,
    ylabel: str | None = None,
    yscale: str | None = None,
    xscale: str | None = None,
    grid: str = "y",
) -> None:
    axis.set_title(title, fontsize=13.5, fontweight="semibold", pad=8.0)
    if xlabel is not None:
        axis.set_xlabel(xlabel, fontsize=12.0)
    if ylabel is not None:
        axis.set_ylabel(ylabel, fontsize=12.0)
    if yscale is not None:
        axis.set_yscale(yscale)
    if xscale is not None:
        axis.set_xscale(xscale)
    axis.grid(alpha=0.22, axis=grid, linewidth=0.8)
    axis.tick_params(labelsize=11.0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def annotate_bars(
    axis,
    x: np.ndarray,
    values: np.ndarray,
    *,
    fmt: str = "{:.2e}",
    fontsize: float = 9.0,
    rotation: float = 0.0,
) -> None:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return
    positive = np.abs(values[np.nonzero(values)])
    scale = float(np.max(positive)) if positive.size else 1.0
    offset = 0.03 * scale
    for xi, value in zip(np.asarray(x, dtype=np.float64), values, strict=True):
        va = "bottom" if value >= 0.0 else "top"
        delta = offset if value >= 0.0 else -offset
        axis.text(
            float(xi),
            float(value + delta),
            fmt.format(float(value)),
            ha="center",
            va=va,
            fontsize=fontsize,
            rotation=rotation,
        )


def save_publication_figure(figure, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        dpi=PUBLICATION_DPI,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def extract_2d_slice(array: np.ndarray, time_index: int) -> np.ndarray:
    """Return a 2D ``(nx, ny)`` slice from a 3D or singleton-z 4D field history."""

    field = np.asarray(array, dtype=np.float64)[time_index]
    if field.ndim == 3 and field.shape[-1] == 1:
        return field[:, :, 0]
    if field.ndim == 2:
        return field
    raise ValueError(f"expected a 2D field or singleton-z field, got shape {field.shape}")


def save_restart_qa_plots(
    *,
    first_payload: Mapping[str, Any],
    resumed_payload: Mapping[str, Any],
    uninterrupted_payload: Mapping[str, Any],
    stitched_payload: Mapping[str, Any],
    images_dir: str | Path,
    case_name: str,
    make_movie: bool = True,
    movies_dir: str | Path | None = None,
    movie_fps: int = 4,
) -> dict[str, Path | None]:
    """Render density snapshots, restart-consistency, 3D surface, and optional GIF QA artifacts."""

    img_dir = Path(images_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    # 2x2 density snapshots
    figure, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    snapshot_entries = (
        ("initial density", extract_2d_slice(np.asarray(first_payload["variables"]["Nh"]), 0)),
        ("first segment final", extract_2d_slice(np.asarray(first_payload["variables"]["Nh"]), -1)),
        ("resumed final", extract_2d_slice(np.asarray(resumed_payload["variables"]["Nh"]), -1)),
        ("uninterrupted final", extract_2d_slice(np.asarray(uninterrupted_payload["variables"]["Nh"]), -1)),
    )
    for axis, (title, field) in zip(axes.flat, snapshot_entries, strict=True):
        image = axis.imshow(field.T, origin="lower", aspect="auto", cmap="viridis")
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        figure.colorbar(image, ax=axis, shrink=0.85)
    snapshots_path = img_dir / f"{case_name}_density_snapshots.png"
    figure.savefig(snapshots_path, dpi=180)
    plt.close(figure)

    # Restarted vs uninterrupted peak histories and pointwise error trace
    stitched_density = np.asarray(stitched_payload["variables"]["Nh"], dtype=np.float64)
    full_density = np.asarray(uninterrupted_payload["variables"]["Nh"], dtype=np.float64)
    stitched_pressure = np.asarray(stitched_payload["variables"]["Ph"], dtype=np.float64)
    full_pressure = np.asarray(uninterrupted_payload["variables"]["Ph"], dtype=np.float64)
    time_points = np.asarray(stitched_payload["time_points"], dtype=np.float64)

    figure, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    axes[0].plot(time_points, stitched_density.max(axis=(1, 2, 3)), marker="o", label="restarted peak Nh")
    axes[0].plot(time_points, full_density.max(axis=(1, 2, 3)), marker="s", linestyle="--", label="full peak Nh")
    axes[0].plot(time_points, stitched_pressure.max(axis=(1, 2, 3)), marker="^", label="restarted peak Ph")
    axes[0].plot(time_points, full_pressure.max(axis=(1, 2, 3)), marker="v", linestyle="--", label="full peak Ph")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("peak field value")
    axes[0].set_title("Restarted vs uninterrupted histories")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    density_error = np.max(np.abs(stitched_density - full_density), axis=(1, 2, 3))
    pressure_error = np.max(np.abs(stitched_pressure - full_pressure), axis=(1, 2, 3))
    axes[1].semilogy(time_points, density_error + 1e-30, marker="o", label="max |Nh restarted-full|")
    axes[1].semilogy(time_points, pressure_error + 1e-30, marker="s", label="max |Ph restarted-full|")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("max abs difference")
    axes[1].set_title("Restart consistency error")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    consistency_path = img_dir / f"{case_name}_restart_consistency.png"
    figure.savefig(consistency_path, dpi=180)
    plt.close(figure)

    # 3D surface of the final restarted density
    final_density = extract_2d_slice(stitched_density, -1)
    x = np.arange(final_density.shape[0], dtype=np.float64)
    y = np.arange(final_density.shape[1], dtype=np.float64)
    grid_y, grid_x = np.meshgrid(y, x)
    figure = plt.figure(figsize=(8, 5.5), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    axis.plot_surface(grid_y, grid_x, final_density, cmap="viridis", linewidth=0.0, antialiased=True)
    axis.set_xlabel("y")
    axis.set_ylabel("x")
    axis.set_zlabel("Nh")
    axis.set_title("Final restarted density surface")
    surface_path = img_dir / f"{case_name}_density_surface.png"
    figure.savefig(surface_path, dpi=180)
    plt.close(figure)

    # Optional GIF movie
    movie_path: Path | None = None
    if make_movie:
        mov_dir = Path(movies_dir) if movies_dir is not None else img_dir.parent / "movies"
        mov_dir.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
        image = axis.imshow(extract_2d_slice(stitched_density, 0).T, origin="lower", aspect="auto", cmap="viridis")
        title = axis.set_title(f"Nh, t = {time_points[0]:.2f}")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        figure.colorbar(image, ax=axis, shrink=0.85)

        def _update(frame_index: int):
            image.set_data(extract_2d_slice(stitched_density, frame_index).T)
            title.set_text(f"Nh, t = {time_points[frame_index]:.2f}")
            return image, title

        movie = animation.FuncAnimation(figure, _update, frames=len(time_points), interval=300, blit=False)
        movie_path = mov_dir / f"{case_name}_density.gif"
        try:
            movie.save(movie_path, writer=animation.PillowWriter(fps=movie_fps))
        except (OSError, RuntimeError, ValueError):
            movie_path = None
        plt.close(figure)

    return {
        "density_snapshots": snapshots_path,
        "restart_consistency": consistency_path,
        "density_surface": surface_path,
        "density_movie": movie_path,
    }


def _periodic_upsample(field: np.ndarray, coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """Periodic linear interpolation along the last axis of ``field``."""

    return np.apply_along_axis(
        lambda row: np.interp(fine, coarse, row, period=2.0 * np.pi),
        -1,
        field,
    )


def load_or_run_stellarator_turbulence(
    cache_path: str | Path | None,
    geometry,
    *,
    steps: int,
    dt: float,
    amplitude: float = 0.08,
    seed: int = 0,
    sheath_sink: bool = False,
    frame_stride: int = 1,
):
    """Load cached stellarator turbulence frames from ``cache_path`` or run and cache them."""

    from ..native.stellarator_turbulence import (
        TurbulenceRun,
        run_stellarator_turbulence,
    )

    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists():
        with np.load(cache) as data:
            return TurbulenceRun(data["density"], data["omega"], data["times"], data["content"], data["flux"])

    run = run_stellarator_turbulence(
        geometry,
        steps=steps,
        dt=dt,
        amplitude=amplitude,
        seed=seed,
        sheath_sink=sheath_sink,
        frame_stride=frame_stride,
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache,
            density=run.density_frames,
            omega=run.omega_frames,
            times=run.times,
            content=run.particle_content,
            flux=run.target_flux,
        )
    return run


def render_rotating_ellipse_3d_movie(
    run,
    geometry,
    path: str | Path,
    *,
    r0: float,
    elongation: float,
    n_field_periods: int,
    x_min: float,
    x_max: float,
    wedge: float = 0.25 * 2.0 * np.pi,
    fine_theta: int = 96,
    fine_zeta: int = 120,
    fps: int = 9,
    dpi: int = 80,
) -> Path:
    """Render a cutaway 3D rotating-ellipse turbulence GIF with poloidal cross-section caps."""

    import jax.numpy as jnp

    from ..geometry import rotating_ellipse_position

    def _positions(x, theta, zeta):
        p = np.asarray(
            rotating_ellipse_position(
                jnp.asarray(x),
                jnp.asarray(theta),
                jnp.asarray(zeta),
                r0=r0,
                elongation=elongation,
                n_field_periods=n_field_periods,
            )
        )
        return p[..., 0], p[..., 1], p[..., 2]

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    x_centers = np.asarray(geometry.grid.x.centers)
    theta_c = np.asarray(geometry.grid.y.centers)
    zeta_c = np.asarray(geometry.grid.z.centers)
    fluctuation = run.density_frames - 1.0

    x_target = x_min + 0.8 * (x_max - x_min)
    surface_index = int(np.argmin(np.abs(x_centers - x_target)))
    x_surface = float(x_centers[surface_index])

    theta_f = np.linspace(0.0, 2.0 * np.pi, fine_theta)
    zeta_f = np.linspace(wedge, 2.0 * np.pi, fine_zeta)
    theta_grid, zeta_grid = np.meshgrid(theta_f, zeta_f, indexing="ij")
    Xs, Ys, Zs = _positions(np.full_like(theta_grid, x_surface), theta_grid, zeta_grid)

    x_cap = np.linspace(x_min, x_surface, 24)
    cap_x, cap_theta = np.meshgrid(x_cap, theta_f, indexing="ij")
    caps = [_positions(cap_x, cap_theta, np.full_like(cap_x, z)) for z in (wedge, 2.0 * np.pi)]

    start_idx = 2 if len(run.times) > 2 else 0
    vmax = float(np.percentile(np.abs(fluctuation[start_idx:]), 99.5)) or 1.0
    norm = colors.Normalize(-vmax, vmax)
    cmap = cm.RdBu_r

    def _bilinear(field_tz):
        fine_zeta_arr = _periodic_upsample(field_tz, zeta_c, zeta_f)
        return _periodic_upsample(fine_zeta_arr.T, theta_c, theta_f).T

    def _cap_colors(frame, z_index):
        field_xt = fluctuation[frame][:, :, z_index]
        fine = _periodic_upsample(field_xt, theta_c, theta_f)
        return cmap(norm(np.stack([np.interp(x_cap, x_centers, fine[:, j]) for j in range(fine_theta)], axis=1)))

    cap_z_indices = (int(np.argmin(np.abs(zeta_c - wedge))), 0)

    fig = plt.figure(figsize=(7.2, 4.2))
    ax = fig.add_axes([-0.12, -0.12, 0.92, 1.2], projection="3d")
    fig.colorbar(
        cm.ScalarMappable(norm, cmap),
        cax=fig.add_axes([0.84, 0.2, 0.02, 0.55]),
        label=r"density fluctuation $\delta n / n_0$",
    )

    def _draw(frame):
        ax.clear()
        ax.set_axis_off()
        colors_s = _bilinear(fluctuation[frame][surface_index])
        ax.plot_surface(Xs, Ys, Zs, facecolors=cmap(norm(colors_s)), shade=False, rstride=1, cstride=1, linewidth=0, antialiased=False)
        for (cx, cy, cz), z_index in zip(caps, cap_z_indices):
            ax.plot_surface(cx, cy, cz, facecolors=_cap_colors(frame, z_index), shade=False, rstride=1, cstride=1, linewidth=0, antialiased=False)
        ax.set_box_aspect((1, 1, 0.34), zoom=1.3)
        ax.set_xlim(-3.85, 3.85)
        ax.set_ylim(-3.85, 3.85)
        ax.set_zlim(-1.35, 1.35)
        ax.view_init(elev=24, azim=-55 + 1.2 * frame)
        ax.text2D(0.5, 0.93, f"Four-field turbulence on a rotating-ellipse stellarator:  t = {run.times[frame]:.3f}", transform=fig.transFigure, ha="center", fontsize=10)
        ax.text2D(0.04, 0.05, "flux surface at 80% radius with poloidal cross-sections of the interior", transform=fig.transFigure, fontsize=8, color="0.3")

    frame_indices = list(range(start_idx, len(run.times), 2)) or [0]
    movie = animation.FuncAnimation(fig, _draw, frames=frame_indices, interval=110, blit=False)
    movie.save(out, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out


def render_rotating_ellipse_field_lines(
    path: str | Path,
    *,
    r0: float,
    elongation: float,
    n_field_periods: int,
    iota: float,
    x_max: float,
    limiter_radius: float,
    wedge: float = 0.25 * 2.0 * np.pi,
) -> Path:
    """Render closed core and limiter-open SOL helical field lines in 3D."""

    import jax.numpy as jnp

    from ..geometry import rotating_ellipse_position

    def _positions(x, theta, zeta):
        p = np.asarray(
            rotating_ellipse_position(
                jnp.asarray(x),
                jnp.asarray(theta),
                jnp.asarray(zeta),
                r0=r0,
                elongation=elongation,
                n_field_periods=n_field_periods,
            )
        )
        return p[..., 0], p[..., 1], p[..., 2]

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.4, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()

    theta_f = np.linspace(0.0, 2.0 * np.pi, 60)
    zeta_f = np.linspace(wedge, 2.0 * np.pi, 90)
    tg, zg = np.meshgrid(theta_f, zeta_f, indexing="ij")
    Xb, Yb, Zb = _positions(np.full_like(tg, x_max), tg, zg)
    ax.plot_surface(Xb, Yb, Zb, color="lightsteelblue", alpha=0.10, shade=False, rstride=2, cstride=2, linewidth=0, antialiased=False)

    zeta_line = np.linspace(0.0, 6.0 * np.pi, 900)
    for theta0 in np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False):
        X, Y, Z = _positions(np.full_like(zeta_line, 0.45), theta0 + iota * zeta_line, zeta_line)
        ax.plot(X, Y, Z, color="#1f77b4", lw=0.9, alpha=0.9)

    zeta_open = np.linspace(0.0, 2.0 * np.pi, 300)
    for theta0 in np.linspace(0.0, 2.0 * np.pi, 7, endpoint=False):
        X, Y, Z = _positions(np.full_like(zeta_open, 0.82), theta0 + iota * zeta_open, zeta_open)
        ax.plot(X, Y, Z, color="#d62728", lw=1.3)
        ax.scatter(X[[0, -1]], Y[[0, -1]], Z[[0, -1]], color="#d62728", s=14)

    x_ann = np.linspace(limiter_radius, x_max, 8)
    ta, xa = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 60), x_ann, indexing="ij")
    Xl, Yl, Zl = _positions(xa, ta, np.zeros_like(xa))
    ax.plot_surface(Xl, Yl, Zl, color="dimgray", alpha=0.45, shade=False, linewidth=0)

    ax.set_box_aspect((1, 1, 0.45))
    ax.view_init(elev=26, azim=-50)
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-3.4, 3.4)
    ax.set_zlim(-1.5, 1.5)
    ax.set_title(
        "Rotating-ellipse stellarator: closed core field lines (blue) and\n"
        "open scrape-off-layer field lines ending on the limiter (red)",
        fontsize=10,
        y=0.92,
    )
    fig.subplots_adjust(left=0, right=1, bottom=-0.12, top=1.05)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def render_rotating_ellipse_cross_section_movie(
    run,
    geometry,
    title: str,
    path: str | Path,
    *,
    r0: float,
    elongation: float,
    n_field_periods: int,
    upsample: int = 4,
    fps: int = 10,
    dpi: int = 88,
) -> Path:
    """Render a four-panel toroidal cross-section GIF of rotating-ellipse density fluctuations."""

    import jax.numpy as jnp

    from ..geometry import rotating_ellipse_position

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    nz = geometry.shape[2]
    z_indices = [0, nz // 4, nz // 2, (3 * nz) // 4]
    zeta_values = [float(geometry.grid.z.centers[k]) for k in z_indices]
    fluctuation = run.density_frames - 1.0
    vmax = float(np.abs(fluctuation).max()) or 1.0

    x_coarse = np.asarray(geometry.grid.x.centers)
    theta_coarse = np.asarray(geometry.grid.y.centers)
    x_fine = np.linspace(x_coarse[0], x_coarse[-1], len(x_coarse) * upsample)
    theta_fine = np.linspace(0.0, 2.0 * np.pi, len(theta_coarse) * upsample + 1)

    def _upsample_plane(field_xt):
        fine_theta = np.apply_along_axis(
            lambda row: np.interp(theta_fine, theta_coarse, row, period=2.0 * np.pi), 1, field_xt
        )
        return np.apply_along_axis(lambda col: np.interp(x_fine, x_coarse, col), 0, fine_theta)

    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.5), constrained_layout=True)
    meshes = []
    xx, tt = np.meshgrid(x_fine, theta_fine, indexing="ij")
    for ax, z_index, zeta in zip(axes, z_indices, zeta_values):
        pos = np.asarray(
            rotating_ellipse_position(
                jnp.asarray(xx),
                jnp.asarray(tt),
                jnp.asarray(zeta),
                r0=r0,
                elongation=elongation,
                n_field_periods=n_field_periods,
            )
        )
        R, Z = np.hypot(pos[..., 0], pos[..., 1]), pos[..., 2]
        field = _upsample_plane(fluctuation[0][:, :, z_index])
        mesh = ax.pcolormesh(R, Z, field, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="gouraud")
        ax.set_aspect("equal")
        ax.set_title(f"zeta = {zeta:.2f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        meshes.append((mesh, z_index))
    fig.colorbar(meshes[-1][0], ax=axes, shrink=0.85, label="density fluctuation")
    suptitle = fig.suptitle(f"{title}   t = 0.000")

    def _update(frame_index):
        for mesh, z_index in meshes:
            mesh.set_array(_upsample_plane(fluctuation[frame_index][:, :, z_index]).ravel())
        suptitle.set_text(f"{title}   t = {run.times[frame_index]:.3f}")
        return [m for m, _ in meshes]

    movie = animation.FuncAnimation(fig, _update, frames=len(run.times), interval=100, blit=False)
    movie.save(out, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out


def save_closed_vs_open_turbulence_summary(
    closed_run,
    open_run,
    path: str | Path,
    *,
    suptitle: str = "Stellarator turbulence: closed vs open field lines (rotating ellipse)",
) -> Path:
    """Plot particle content and limiter sheath-flux histories for closed vs open runs."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].plot(closed_run.times, closed_run.particle_content / closed_run.particle_content[0], label="closed", color="#1f77b4")
    axes[0].plot(open_run.times, open_run.particle_content / open_run.particle_content[0], label="open (limiter SOL)", color="#d62728")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("particle content (norm.)")
    axes[0].set_title("Open field lines drain to the limiter")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, ls=":", alpha=0.4)

    axes[1].plot(open_run.times, open_run.target_flux, color="#d62728")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("total limiter ion flux")
    axes[1].set_title("Bohm sheath flux at the limiter")
    axes[1].grid(True, ls=":", alpha=0.4)

    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def trace_island_divertor_poincare(field, *, n_lines: int = 120, transits: int = 600, steps: int = 64, seed: int = 0):
    """Trace island-divertor field lines and collect ``(x, theta)`` crossings at ``zeta = 0``."""

    from ..geometry import island_divertor_field_line_rhs

    rng = np.random.default_rng(seed)
    starts = [(x0, rng.uniform(0, 2 * np.pi)) for x0 in np.linspace(0.3, 0.98, n_lines)]
    dz = 2.0 * np.pi / steps
    sections = []
    for x0, th0 in starts:
        x, th = float(x0), float(th0)
        points = [(x, th % (2 * np.pi))]
        escaped = False
        for _ in range(transits):
            for k in range(steps):
                ze = k * dz

                def _rhs(xv, tv, zv):
                    dx, dt_val = island_divertor_field_line_rhs(field, xv, tv, zv)
                    return float(dx), float(dt_val)

                k1 = _rhs(x, th, ze)
                k2 = _rhs(x + dz / 2 * k1[0], th + dz / 2 * k1[1], ze + dz / 2)
                k3 = _rhs(x + dz / 2 * k2[0], th + dz / 2 * k2[1], ze + dz / 2)
                k4 = _rhs(x + dz * k3[0], th + dz * k3[1], ze + dz)
                x = max(x + dz / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), field.x_min)
                th += dz / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                if x >= field.x_max:
                    escaped = True
                    break
            if escaped:
                break
            points.append((x, th % (2 * np.pi)))
        sections.append((np.asarray(points), escaped))
    return sections


def compute_island_divertor_connection_map(field, *, nx: int = 150, ntheta: int = 160, max_transits: int = 60):
    """Evaluate the outboard-midplane connection-length map on an ``IslandDivertorField``."""

    import jax.numpy as jnp

    from ..geometry import island_divertor_connection_length

    x = jnp.linspace(field.x_min + 0.01, field.x_max - 0.01, nx)
    theta = jnp.linspace(0.0, 2.0 * np.pi, ntheta)
    xx, tt = jnp.meshgrid(x, theta, indexing="ij")
    transits, is_open = island_divertor_connection_length(field, xx, tt, jnp.zeros_like(xx), max_transits=max_transits)
    return np.asarray(x), np.asarray(theta), np.asarray(transits), np.asarray(is_open)


def save_island_divertor_figure(
    field,
    sections,
    x_map: np.ndarray,
    theta_map: np.ndarray,
    transits: np.ndarray,
    is_open: np.ndarray,
    closed_run,
    open_run,
    path: str | Path,
) -> Path:
    """Save the three-panel island-divertor figure (Poincare, connection length, divertor drain)."""

    from PIL import Image

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10}):
        fig = plt.figure(figsize=(9.0, 6.6))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85])
        ax_poin = fig.add_subplot(gs[0, 0])
        ax_conn = fig.add_subplot(gs[0, 1])
        ax_drain = fig.add_subplot(gs[1, :])

        for points, escaped in sections:
            ax_poin.scatter(
                points[:, 1],
                points[:, 0],
                s=1.2 if escaped else 0.6,
                color="#d62728" if escaped else "#1f77b4",
                linewidths=0,
            )
        ax_poin.set_xlabel("poloidal angle theta")
        ax_poin.set_ylabel("radius x")
        ax_poin.set_title("Poincare: closed (blue), open (red)")
        ax_poin.set_xlim(0, 2 * np.pi)
        ax_poin.set_ylim(field.x_min, field.x_max)

        shown = np.where(is_open, transits, np.nan)
        mesh = ax_conn.pcolormesh(theta_map, x_map, shown, cmap="magma_r", norm=colors.LogNorm(vmin=1.0, vmax=40.0), shading="auto")
        ax_conn.set_facecolor("#dce6f2")
        fig.colorbar(mesh, ax=ax_conn, label="transits")
        ax_conn.set_xlabel("poloidal angle theta")
        ax_conn.set_ylabel("radius x")
        ax_conn.set_title("Connection length (closed: blue)")

        ax_drain.plot(closed_run.times, closed_run.particle_content / closed_run.particle_content[0], color="#1f77b4", label="closed reference")
        ax_drain.plot(open_run.times, open_run.particle_content / open_run.particle_content[0], color="#d62728", label="island divertor")
        ax_drain.set_xlabel("time")
        ax_drain.set_ylabel("particle content (norm.)")
        ax_drain.set_title("Turbulence drains through the emergent divertor")
        ax_drain.legend(fontsize=10)
        ax_drain.grid(True, ls=":", alpha=0.4)
        twin = ax_drain.twinx()
        twin.plot(open_run.times, open_run.target_flux, color="#d62728", ls=":", alpha=0.7)
        twin.set_ylabel("divertor sheath flux", color="#d62728")

        fig.suptitle("Island divertor: island chains, stochastic edge, drain to the wall")
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        plt.close(fig)

    Image.open(buffer).convert("RGB").quantize(128, dither=Image.Dither.NONE).save(out, optimize=True)
    return out
