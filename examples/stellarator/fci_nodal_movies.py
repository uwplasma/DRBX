"""Render the README movies of the fci_nodal HSX grid and the seeded blob runs.

The input contains the difference between the seeded and background runs, the
node positions, the u = 1 vessel surface and the coil-field lines. To regenerate
it, follow the instructions in examples/stellarator/fci_nodal_movie_data.py.
Run from the repository root with drbx[viz] installed.

    PYTHONPATH=src python examples/stellarator/fci_nodal_movies.py

The camera orbits once while time runs forward and back. The renderer writes
three animated WebP files.
"""

from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw
from scipy.spatial import Delaunay

# ---- PARAMETERS ----------------------------------------------------------
DATA = Path("output/fci_nodal_movies/movie_data.npz")
OUT = Path("docs/media")
FRAMES, FPS, SIZE, QUALITY = 96, 15, (720, 480), 40   # frames per loop, rate, pixels, WebP quality
RENDER = (1440, 960)                                    # rendered at twice the size, then downscaled
# ---------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
d = np.load(DATA, allow_pickle=True)
times, P, E = d["t"], int(d["P"]), int(d["n_eta"])
xyz, plane, local, active = d["xyz"], d["plane"], d["local"], d["active"]
tri = Delaunay(np.stack([d["node_u"] * np.cos(d["node_theta"]), d["node_u"] * np.sin(d["node_theta"])], -1)).simplices
faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
shell = pv.StructuredGrid(*np.moveaxis(d["shell"], -1, 0))
centre = xyz.mean(0)
order = {k: np.argsort(local[plane == k]) for k in range(E)}   # nodes of plane k in layout order
index = {k: np.flatnonzero(plane == k)[order[k]] for k in range(E)}


def plane_mesh(k, values=None):
    m = pv.PolyData(xyz[index[k]], faces)
    if values is not None:
        m["v"] = values[index[k]]
    return m


def walls(plotter):
    plotter.add_mesh(shell, color="#7d8793", opacity=0.10, smooth_shading=True)
    for k in range(E):
        edge = plane_mesh(k).extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
        plotter.add_mesh(edge, color="#4b5563", line_width=1.2)


def render(name, build, update, title):
    p = pv.Plotter(off_screen=True, window_size=RENDER)
    p.set_background("white")
    walls(p)
    bar = build(p)
    label = p.add_text(title(0), position=(24, 20), font_size=11, color="black")
    images = []
    for f in range(FRAMES):
        phase = f / FRAMES
        i = int(round((len(times) - 1) * (1 - abs(2 * phase - 1))))   # forward and back
        update(i)
        label.input = title(i)
        a = 0.6 + 2 * np.pi * phase
        p.camera_position = [(centre[0] + 4 * np.cos(a), centre[1] + 4 * np.sin(a), centre[2] + 2.3), tuple(centre), (0, 0, 1)]
        p.camera.view_angle = 30
        if bar is not None:
            p.camera.SetWindowCenter(0, -0.17)
            p.camera.view_angle = 32
        p.render()
        frame = Image.fromarray(p.screenshot(return_img=True))
        if bar is not None:
            bounds = [0, 0, 0, 0]
            bar.GetScalarBarRect(bounds, p.renderer)
            x, y, width, height = bounds
            top = frame.height - y - height
            ImageDraw.Draw(frame).rectangle((x - 1, top - 1, x + width, top + height),
                                            outline="#4b5563", width=2)
        images.append(frame.resize(SIZE, Image.LANCZOS).convert("RGB"))
    p.close()
    images[0].save(OUT / name, save_all=True, append_images=images[1:], duration=round(1000 / FPS), loop=0, quality=QUALITY, method=6)
    print(OUT / name, (OUT / name).stat().st_size, "bytes", flush=True)


def fields(field, cmap, clim, label, every):
    meshes = {k: plane_mesh(k, field[0]) for k in range(0, E, every)}

    def build(p):
        for m in meshes.values():
            p.add_mesh(m, scalars="v", cmap=cmap, clim=clim, lighting=False, show_scalar_bar=False)
        p.add_text(label, position=(895, 87), font_size=11, color="black")
        return p.add_scalar_bar(title="", n_labels=3, fmt="%.2f", position_x=0.62, position_y=0.033,
                                width=0.34, height=0.052, label_font_size=18, color="black")

    def update(i):
        for k, m in meshes.items():
            m["v"] = field[i][index[k]]

    return build, update


def field_title(i):
    return f"HSX, N = {E}, t = {times[i]:.3f}"


dn, dphi = d["dn"] * active, d["dphi"] * active
top = float(dn.max())
build, update = fields(dn, "magma_r", (0.0, top), "density perturbation", 1)
render("fci_nodal_blob_density.webp", build, update, field_title)
a = float(np.percentile(np.abs(dphi), 98))
# Keep the sign changes readable by displaying at most 16 cross-sections.
build, update = fields(dphi, "coolwarm", (-a, a), "potential perturbation", (E + 15) // 16)
render("fci_nodal_blob_potential.webp", build, update, field_title)


def geometry(p):
    for k in range(1, E):
        p.add_mesh(plane_mesh(k), color="#a8c8ee", opacity=0.6, lighting=False)
    node_plane = plane_mesh(0)
    p.add_mesh(node_plane.extract_all_edges(), color="#c2410c", line_width=1.0)
    p.add_points(xyz[index[0]], color="#c2410c", point_size=6, render_points_as_spheres=True)
    for line in d["lines"]:
        p.add_mesh(pv.lines_from_points(line), color="#15803d", line_width=2.5)
        p.add_points(line[-1:], color="#dc2626", point_size=11, render_points_as_spheres=True)


render("fci_nodal_hsx_grid.webp", geometry, lambda i: None, lambda i: f"HSX nodal grid N = {E}: {E} planes x {P} nodes")
