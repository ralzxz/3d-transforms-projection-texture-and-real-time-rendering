"""Module 3 -- DIAGNOSE-AND-FIX: three broken renders, each fixed by one change.

  python broken_scene.py --bug inside-out   # winding / backface convention
  python broken_scene.py --bug zfight       # near plane 1e-3 -> depth crush
  python broken_scene.py --bug stretched    # matrix multiply order swapped
  python broken_scene.py --all              # evidence table for all three

Your Lab 2 task: from the EVIDENCE (the render, the depth image, the printed
matrices/values) -- write the diagnosis BEFORE reading the fix -- identify the
cause, apply the one change, and prove it (SSIM to the reference; a depth
histogram for z-fighting).
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from transforms import perspective, look_at, rot_y, scale, translate
from objio import load_obj, Mesh
from ppm_io import read_ppm, write_ppm
from metrics import psnr, ssim
import raster3d


def _load():
    mesh = load_obj("data/pusaka_model.obj")
    tex = read_ppm("data/relief.ppm")
    return mesh, tex


GOOD_MODEL = translate((0, 0, 0)) @ rot_y(35) @ scale((1.4, 1.4, 1.4))


def _depth_to_u8(dep):
    fin = np.isfinite(dep)
    dvis = np.where(fin, (dep + 1.0) * 0.5, 1.0)
    return np.repeat((np.clip(dvis, 0.0, 1.0) * 255).astype(np.uint8)[..., None], 3, axis=2)


def bug_inside_out(mesh, tex, w=192, h=192):
    # BUG: make_model.py (pusaka_model.obj) has CW box winding (signed_volume < 0),
    # while raster3d.py expects CCW front-faces (area < 0 in y-down screen space).
    # Rendering pusaka_model.obj with back-face culling on culls the outward front
    # faces and reveals the interior (`bad`). FIX: re-wind faces to CCW ([:, ::-1]).
    rewound = Mesh(mesh.positions, mesh.uvs,
                   mesh.faces[:, ::-1].copy(),
                   None if mesh.face_uvs is None else mesh.face_uvs[:, ::-1].copy())
    bad, db, fbad = raster3d.render(mesh, w=w, h=h, tex_u8=tex, model=GOOD_MODEL,
                                    cull_back=True)
    good, dg, fgood = raster3d.render(rewound, w=w, h=h, tex_u8=tex, model=GOOD_MODEL,
                                      cull_back=True)
    ref, _, _ = raster3d.render(mesh, w=w, h=h, tex_u8=tex, model=GOOD_MODEL,
                                cull_back=False)
    fin = np.isfinite(db) & np.isfinite(dg)
    dz = float(np.mean(np.abs(db[fin] - dg[fin])))
    ev = (f"CW winding in pusaka_model.obj + back-face cull (CCW expected): "
          f"outward faces are treated as back-facing and culled, revealing the "
          f"interior (`bad`). Re-winding faces to CCW (`[:, ::-1]`) restores "
          f"the solid exterior (`fixed`). Visible depth differs by {dz:.3f} NDC "
          f"on average; {fbad} vs {fgood} fragments.")
    return bad, good, ref, db, dg, ev


def _zfight_scene():
    """Two quads that CROSS: A is flat at z=-9; B is A tilted ~1.2 deg about its
    own centre, so B's top is a few cm in front of A and B's bottom a few cm
    behind. They intersect along a near-horizontal line. With a float depth
    buffer the crossing is a crisp edge; with a low-precision buffer and a tiny
    `near`, the two depths collapse to one code across a wide band and draw
    order (A first) wins it -- z-fighting."""
    cy, cz = 1.0, -9.0
    quadA = np.array([[-3.0, -1, 0], [3, -1, 0], [3, 3, 0], [-3, 3, 0]]) + [0, 0, cz]
    a = np.radians(1.2)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    quadB = (quadA - [0, cy, cz]) @ R.T + [0, cy, cz]
    pos = np.vstack([quadA, quadB])
    faces = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
    return Mesh(pos, np.zeros((0, 2)), faces, [])


TRI_COLS = [(230, 130, 40), (230, 130, 40), (60, 120, 210), (60, 120, 210)]  # A orange, B blue


def _depth_histogram_report(db, dg):
    """Quantify 16-bit depth crush on finite pixels using [0,1] depth histograms."""
    fb = (db[np.isfinite(db)] + 1.0) * 0.5
    fg = (dg[np.isfinite(dg)] + 1.0) * 0.5
    bins = [0.0, 0.90, 0.95, 0.99, 0.999, 1.000001]
    hb, _ = np.histogram(fb, bins=bins)
    hg, _ = np.histogram(fg, bins=bins)
    ub = int(np.unique(np.round(fb * 65536)).size)
    ug = int(np.unique(np.round(fg * 65536)).size)
    labels = ["[0.000,0.900)", "[0.900,0.950)", "[0.950,0.990)", "[0.990,0.999)", "[0.999,1.000]"]
    lines = [
        f"depth[0,1] bad (near=1e-3): min={fb.min():.6f}, max={fb.max():.6f}, unique 16-bit codes={ub}",
        f"depth[0,1] fix (near=1.0) : min={fg.min():.6f}, max={fg.max():.6f}, unique 16-bit codes={ug}",
        "depth histogram (pixel counts per [0,1] bin):"
    ]
    for lbl, cb, cg in zip(labels, hb, hg):
        lines.append(f"  {lbl}: bad={int(cb):5d}  |  fixed={int(cg):5d}")
    return "\n".join(lines)


def bug_zfight(mesh, tex, w=192, h=192):
    m = _zfight_scene()
    cam = dict(eye=(0, 1, 6), center=(0, 1, -1), cull_back=False, far=200,
               tri_colors=TRI_COLS, light_dir=(0, 0.2, 1))
    # low-precision (16-bit) depth buffer; the float-depth render is the truth
    bad, db, _ = raster3d.render(m, w=w, h=h, near=1e-3, depth_bits=16, **cam)
    good, dg, _ = raster3d.render(m, w=w, h=h, near=1.0, depth_bits=16, **cam)
    ref, _, _ = raster3d.render(m, w=w, h=h, near=1.0, depth_bits=None, **cam)
    fight_bad = int(np.sum(np.abs(bad.astype(int) - ref.astype(int)).max(2) > 60))
    fight_good = int(np.sum(np.abs(good.astype(int) - ref.astype(int)).max(2) > 60))
    hist_txt = _depth_histogram_report(db, dg)
    ev = (f"near=1e-3 + 16-bit depth: {fight_bad} pixels wrong vs the float-depth "
          f"reference (the two quads collapse to one depth code and draw order "
          f"decides).  near=1.0 + 16-bit depth: only {fight_good} pixels differ "
          f"-> raising `near` is the fix.\n{hist_txt}")
    return bad, good, ref, db, dg, ev


def bug_stretched(mesh, tex, w=192, h=192):
    # WRONG: apply scale AFTER rotate-in-world by writing the product backwards
    wrong_model = scale((1.4, 1.4, 1.4)) @ rot_y(35) @ translate((0, 0, 0))
    wrong_model = wrong_model @ np.diag([2.2, 0.5, 1.0, 1.0])  # non-uniform, wrong place
    bad, db, _ = raster3d.render(mesh, w=w, h=h, tex_u8=tex, model=wrong_model)
    good, dg, _ = raster3d.render(mesh, w=w, h=h, tex_u8=tex, model=GOOD_MODEL)
    ev = ("model matrix rows (bad):\n" + np.array2string(wrong_model[:3], precision=2) +
          "\nvs good:\n" + np.array2string(GOOD_MODEL[:3], precision=2))
    return bad, good, good, db, dg, ev


BUGS = {"inside-out": bug_inside_out, "zfight": bug_zfight, "stretched": bug_stretched}


def run(name, mesh, tex):
    bad, good, ref, db, dg, evidence = BUGS[name](mesh, tex)
    os.makedirs("out", exist_ok=True)
    write_ppm(f"out/bug_{name}_bad.ppm", bad)
    write_ppm(f"out/bug_{name}_fixed.ppm", good)
    write_ppm(f"out/bug_{name}_bad_depth.ppm", _depth_to_u8(db))
    write_ppm(f"out/bug_{name}_fixed_depth.ppm", _depth_to_u8(dg))
    s_bad_ref = ssim(bad, ref)
    s_fix_ref = ssim(good, ref)
    p = psnr(bad, good)
    print(f"\n== bug: {name} ==")
    print("evidence:", evidence)
    print(f"SSIM(bad, ref) = {s_bad_ref:.3f}   SSIM(fixed, ref) = {s_fix_ref:.3f}   "
          f"PSNR(bad, fixed) = {'inf' if np.isinf(p) else f'{p:.1f}'} dB "
          f"  -> {'large visible difference' if s_bad_ref < 0.9 else 'subtle'}")
    print(f"wrote out/bug_{name}_bad.ppm, out/bug_{name}_fixed.ppm, "
          f"out/bug_{name}_bad_depth.ppm, out/bug_{name}_fixed_depth.ppm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bug", choices=list(BUGS))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    mesh, tex = _load()
    if args.all or not args.bug:
        for k in BUGS:
            run(k, mesh, tex)
    else:
        run(args.bug, mesh, tex)


if __name__ == "__main__":
    main()
