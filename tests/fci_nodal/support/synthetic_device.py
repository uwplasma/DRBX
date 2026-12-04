"""Small analytic device for nodal case tests: no measured field or vessel files.

The field B = B0 R0 / R e_phi + Bz e_z is curl-free (B = grad(B0 R0 phi + Bz z)), so the
spline scalar-potential fit recovers it to round-off. The uniform Bz makes every field line
leave the circular vessel within a fraction of a turn, so the wall routes are exercised.
"""

import numpy as np


def write_device(directory, *, R0=0.5, a=0.06, B0=1.0, Bz=0.01, nfp=8, nr=31, nz=31, kp=8,
                 vessel_planes=9, vessel_points=65):
    """Write a one-group MAKEGRID file and a Kisslinger vessel; return both paths."""
    from netCDF4 import Dataset

    makegrid = directory / "mgrid_synthetic.nc"
    vessel = directory / "vessel_synthetic.txt"
    R = np.linspace(R0 - 2.5 * a, R0 + 2.5 * a, nr)
    Z = np.linspace(-2.5 * a, 2.5 * a, nz)
    with Dataset(makegrid, "w") as ds:
        for name, size in (("phi", kp), ("zee", nz), ("rad", nr), ("external_coils", 1), ("mode", 1)):
            ds.createDimension(name, size)
        for name, value in (("ir", nr), ("jz", nz), ("kp", kp), ("nfp", nfp), ("nextcur", 1),
                            ("rmin", R[0]), ("rmax", R[-1]), ("zmin", Z[0]), ("zmax", Z[-1])):
            ds.createVariable(name, "f8" if isinstance(value, float) else "i4")[...] = value
        ds.createVariable("mgrid_mode", "S1", ("mode",))[:] = np.array([b"S"])
        ds.createVariable("raw_coil_cur", "f8", ("external_coils",))[:] = [1.0]
        shape = (kp, nz, nr)
        for prefix, values in (("br", np.zeros(shape)), ("bp", np.broadcast_to(B0 * R0 / R, shape)),
                               ("bz", np.full(shape, Bz))):
            ds.createVariable(f"{prefix}_001", "f8", ("phi", "zee", "rad"))[:] = values
    theta = np.linspace(0.0, 2 * np.pi, vessel_points)
    contour = " ".join(f"{R0 + a * np.cos(t):.17g} {a * np.sin(t):.17g}" for t in theta)
    rows = [f"{vessel_planes} {vessel_points} {nfp}"]
    rows += [f"{angle:.17g} {contour}" for angle in np.linspace(0.0, 360.0 / nfp, vessel_planes)]
    vessel.write_text("\n".join(rows) + "\n")
    return makegrid, vessel
