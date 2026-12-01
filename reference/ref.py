"""Reference values from PoreSpy 3.3 for the Rust tests.

Run:  uv run -q -p 3.12 --with porespy python reference/ref.py  (from apps/pores)
Writes src/testdata.rs.

Deterministic pieces are compared exactly (distance transform, blur, lattice spheres, TPMS,
Sierpinski foam, local thickness on a given image). Random generators can't match voxel for
voxel, so their statistics are compared: porosity reached, spheres packed, and the two-point
correlation along the axes, averaged over seeds.
"""

import numpy as np
import porespy as ps
from edt import edt
import scipy.ndimage as spim
from pathlib import Path

out = []


def emit(name, v):
    if isinstance(v, (list, tuple, np.ndarray)):
        vals = ", ".join(repr(float(x)) for x in np.ravel(v))
        out.append(f"pub const {name}: &[f64] = &[{vals}];")
    else:
        out.append(f"pub const {name}: f64 = {float(v)!r};")


def hashed(n, frac):
    i = np.arange(n**3, dtype=np.uint64)
    h = (i * np.uint64(2654435761)) % np.uint64(2**32)
    return (h.astype(np.float64) / 2**32).reshape(n, n, n), None


def checksum(im):
    im = np.asarray(im, dtype=np.float64).ravel()
    i = np.arange(im.size)
    return [im.sum(), (im * (i % 7)).sum(), (im * (i % 13)).sum()]


# --- distance transform on a hashed image (True where u > 0.3)
u, _ = hashed(24, 0.3)
fg = u > 0.3
d2 = np.round(edt(fg) ** 2)
emit("EDT_CHECK", checksum(d2))

# --- Gaussian blur, wrap mode, on the hashed field
g = spim.gaussian_filter(u, sigma=1.7, mode="wrap")
emit("GAUSS_CHECK", checksum(g))

# --- lattice spheres
for name, lat, r, sp in [("SC", "sc", 5, None), ("BCC", "bcc", 4, 12), ("FCC", "fcc", 4, 14)]:
    im = ps.generators.lattice_spheres([40, 40, 40], r=r, spacing=sp, lattice=lat)
    emit(f"LAT_{name}", checksum(im))

# --- TPMS
for m in ["schoen", "primitive", "diamond", "iWP", "neovius"]:
    im = ps.generators.tile_tpms(ps.generators.tpms_unit_cell(20, method=m, skew=0.2, phi=0.6), 2)
    emit(f"TPMS_{m.upper()}", checksum(im))

# --- Sierpinski foam
emit("SIERP_81_3", checksum(ps.generators.sierpinski_foam([81, 81, 81], n=3)))
emit("SIERP_50_4", checksum(ps.generators.sierpinski_foam([50, 50, 50], n=4)))

# --- local thickness on a fixed blobs image, sent to Rust bit-packed
im = ps.generators.blobs([40, 40, 40], porosity=0.6, blobiness=0.6, seed=3)
bits = np.packbits(im.ravel().astype(np.uint8))
out.append("pub const LT_IMAGE: &[u8] = &[" + ", ".join(str(int(b)) for b in bits) + "];")
lt = ps.filters.local_thickness(im, method="dt")
emit("LT_HIST", np.bincount(lt.astype(int).ravel(), minlength=1))


# --- non-cubic shapes
i = np.arange(20 * 24 * 28, dtype=np.uint64)
u3 = (((i * np.uint64(2654435761)) % np.uint64(2**32)).astype(np.float64) / 2**32).reshape(20, 24, 28)
emit("EDT_NC", checksum(np.round(edt(u3 > 0.3) ** 2)))
emit("GAUSS_NC", checksum(spim.gaussian_filter(u3, sigma=1.3, mode="wrap")))
emit("LAT_NC", checksum(ps.generators.lattice_spheres([40, 30, 50], r=4, spacing=12, lattice="bcc")))
emit("TPMS_NC", checksum(ps.generators.tile_tpms(ps.generators.tpms_unit_cell(16, method="diamond", skew=0.1, phi=0.5), (2, 3, 1))))
emit("SIERP_NC", checksum(ps.generators.sierpinski_foam([50, 40, 30], n=3)))
im = ps.generators.blobs([30, 40, 24], porosity=0.6, blobiness=0.6, seed=5)
out.append("pub const LT_NC_IMAGE: &[u8] = &[" + ", ".join(str(int(b)) for b in np.packbits(im.ravel().astype(np.uint8))) + "];")
emit("LT_NC_HIST", np.bincount(ps.filters.local_thickness(im, method="dt").astype(int).ravel()))

# --- statistics of the random generators
def s2_axes(im, lmax):
    im = im.astype(np.float64)
    res = []
    for l in range(lmax + 1):
        t = p = 0.0
        for ax in range(3):
            a = np.moveaxis(im, ax, 0)
            n = a.shape[0]
            t += (a[: n - l] * a[l:]).sum()
            p += a[: n - l].size
        res.append(t / p)
    return np.array(res)


seeds = range(4)
many = range(12)


def emit_stat(name, vals):
    emit(name, [np.mean(vals), np.std(vals) / np.sqrt(len(vals))])


s2 = np.mean([s2_axes(ps.generators.blobs([64] * 3, porosity=0.5, blobiness=1.5, seed=s), 16) for s in seeds], axis=0)
emit("BLOBS_S2", s2)

ph = [ps.generators.overlapping_spheres([64] * 3, r=5, porosity=0.6, seed=s).mean() for s in many]
emit_stat("OVERLAP_PHI", ph)

pk = [1 - ps.generators.random_spheres([64] * 3, r=4, seed=s).mean() for s in many]
emit_stat("RSA_PHI", pk)  # PoreSpy returns the spheres as True

gp = [1 - ps.generators.pseudo_gravity_packing([64] * 3, r=4, axis=2, seed=s).mean() for s in many]
emit_stat("GRAV_PHI", gp)

cy = [ps.generators.cylinders([64] * 3, r=3, porosity=0.8, seed=s).mean() for s in many]
emit_stat("CYL_PHI", cy)

vo = [ps.generators.voronoi_edges([64] * 3, ncells=30, r=2, seed=s).mean() for s in many]
emit_stat("VOR_PHI", vo)

from scipy import stats

pd = [ps.generators.polydisperse_spheres([64] * 3, porosity=0.6, dist=stats.norm(loc=6, scale=2), nbins=4, r_min=3, seed=s).mean() for s in many]
emit_stat("POLY_PHI", pd)
Rs = np.vstack(stats.norm(loc=6, scale=2).interval(np.linspace(0.05, 0.95, 4))).T
Rs = np.clip(((Rs[:-1] + Rs[1:]) / 2).flatten(), 3, None)
emit("POLY_RADII", Rs)

cd = [ps.generators.random_cantor_dust([64] * 3, n=5, p=2, f=0.8, seed=s).mean() for s in many]
emit_stat("CANTOR_PHI", cd)

Path(__file__).resolve().parents[1].joinpath("src/testdata.rs").write_text(
    "// Generated by reference/ref.py from PoreSpy 3.3. Do not edit.\n#![allow(dead_code)]\n" + "\n".join(out) + "\n"
)
print("\n".join(l[:140] for l in out))
