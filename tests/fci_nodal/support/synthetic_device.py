"""Small analytic device for nodal case tests: no measured field or vessel files.

B = grad(chi) with chi = B0 R0 (phi + eps/N (R/R0)^N sin(N phi)) + Bz z and N = nfp. The ripple
term is harmonic, so B is curl- and divergence-free and differs between neighbouring planes of a
field period. The uniform Bz takes every field line into the circular vessel: up to 3.9 toroidal
turns, 1.5 on average, so the wall routes are exercised.
"""

import numpy as np


def write_device(directory, *, R0=0.5, a=0.06, B0=1.0, Bz=0.01, eps=0.02, nfp=8, nr=31, nz=31, kp=16,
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
        phi = np.arange(kp)[:, None, None] * 2 * np.pi / (nfp * kp)
        rho = np.broadcast_to(R / R0, (kp, nz, nr))
        for prefix, values in (("br", B0 * eps * rho ** (nfp - 1) * np.sin(nfp * phi)),
                               ("bp", B0 / rho * (1 + eps * rho ** nfp * np.cos(nfp * phi))),
                               ("bz", np.full(rho.shape, Bz))):
            ds.createVariable(f"{prefix}_001", "f8", ("phi", "zee", "rad"))[:] = values
    theta = np.linspace(0.0, 2 * np.pi, vessel_points)
    contour = " ".join(f"{R0 + a * np.cos(t):.17g} {a * np.sin(t):.17g}" for t in theta)
    rows = [f"{vessel_planes} {vessel_points} {nfp}"]
    rows += [f"{angle:.17g} {contour}" for angle in np.linspace(0.0, 360.0 / nfp, vessel_planes)]
    vessel.write_text("\n".join(rows) + "\n")
    return makegrid, vessel
