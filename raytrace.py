"""Module 3 -- a one-frame ray tracer: pinhole rays + Moller-Trumbore, nearest
hit, the SAME texture and Lambert light as raster3d.py.

This is the "backward" (image-order) rendering direction from Module 2, in 3D:
for each pixel, shoot a ray, find the nearest triangle. It should produce the
same primary-visibility image as the rasteriser (compare.py checks).

Run:  python raytrace.py --model data/pusaka_model.obj --w 256 --h 256
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from transforms import look_at, rot_y, scale, translate
from objio import load_obj
from ppm_io import read_ppm, write_ppm
from srgb import srgb_to_linear, linear_to_srgb
from raster3d import sample_bilinear


def moller_trumbore(orig, dirs, v0, v1, v2):
    """Vectorised over `dirs` (P,3). Returns (t, u, v) with t=inf on miss."""
    eps = 1e-8
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(dirs, e2)
    det = pvec @ e1
    inv = np.where(np.abs(det) < eps, 0.0, 1.0 / np.where(det == 0, 1, det))
    tvec = orig - v0
    u = (pvec @ tvec) * inv
    qvec = np.cross(tvec, e1)
    v = (dirs @ qvec) * inv
    t = (qvec @ e2) * inv
    hit = (np.abs(det) >= eps) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > eps)
    t = np.where(hit, t, np.inf)
    return t, u, v


def _shadow_hit(origs, light_vec, v0, v1, v2, eps=1e-4):
    """Vectorised shadow ray check from many `origs` (P,3) along one `light_vec` (3,)."""
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(light_vec, e2)
    det = float(pvec @ e1)
    if abs(det) < 1e-8:
        return np.zeros(len(origs), dtype=bool)
    inv = 1.0 / det
    tvec = origs - v0
    u = (tvec @ pvec) * inv
    qvec = np.cross(tvec, e1)
    v = (qvec @ light_vec) * inv
    t = (qvec @ e2) * inv
    return (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > eps)


def _ground_world_tris(half=2.2, y=-0.001):
    """Two CCW (+Y normal) ground triangles in world space."""
    g = np.array([
        [-half, y,  half],
        [ half, y,  half],
        [ half, y, -half],
        [-half, y, -half],
    ], dtype=float)
    return np.array([[g[0], g[1], g[2]], [g[0], g[2], g[3]]], dtype=float)


def render(mesh, *, w, h, tex_u8=None, model=None,
           eye=(2.6, 2.0, 3.4), center=(0, 0.7, 0), fovy=45.0,
           light_dir=(0.4, 0.9, 0.6), ambient=0.15,
           shadow=False, ground=False, stats=None):
    t0 = time.perf_counter()
    if model is None:
        model = np.eye(4)
    pos_h = np.c_[mesh.positions, np.ones(len(mesh.positions))]
    world = (model @ pos_h.T).T[:, :3]
    tris = world[mesh.faces]                        # (F,3,3)
    tuv = mesh.triangle_uvs()                       # (F,3,2)
    n_mesh_tris = len(tris)
    if ground:
        g_tris = _ground_world_tris()
        tris = np.concatenate([tris, g_tris], axis=0)
        tuv = np.concatenate([tuv, np.zeros((2, 3, 2))], axis=0)

    eye = np.asarray(eye, float)
    fwd = np.asarray(center, float) - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, (0, 1, 0)); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    aspect = w / h
    th = np.tan(np.radians(fovy) / 2)

    ii, jj = np.mgrid[0:h, 0:w]
    ndc_x = (jj + 0.5) / w * 2 - 1
    ndc_y = 1 - (ii + 0.5) / h * 2
    dirs = (ndc_x[..., None] * right * th * aspect +
            ndc_y[..., None] * up * th +
            fwd)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    D = dirs.reshape(-1, 3)

    best_t = np.full(len(D), np.inf)
    best_f = np.full(len(D), -1, np.int64)
    best_uv = np.zeros((len(D), 2))
    for fi in range(len(tris)):
        v0, v1, v2 = tris[fi]
        t, bu, bv = moller_trumbore(eye, D, v0, v1, v2)
        closer = t < best_t
        if closer.any():
            best_t[closer] = t[closer]
            best_f[closer] = fi
            bw = 1 - bu - bv
            uvv = (bw[:, None] * tuv[fi, 0] + bu[:, None] * tuv[fi, 1] + bv[:, None] * tuv[fi, 2])
            best_uv[closer] = uvv[closer]

    L = np.asarray(light_dir, float); L /= np.linalg.norm(L)
    col = np.zeros((len(D), 3))
    tex_lin = None if tex_u8 is None else srgb_to_linear(tex_u8.astype(float) / 255)
    ground_lin = srgb_to_linear(np.array([110.0, 112.0, 118.0]) / 255.0)
    shadow_px = 0
    for fi in np.unique(best_f):
        if fi < 0:
            continue
        m = best_f == fi
        v0, v1, v2 = tris[fi]
        n = np.cross(v1 - v0, v2 - v0); n /= np.linalg.norm(n) + 1e-12
        # orient toward the camera (same rule as raster3d), then one-sided Lambert
        if n @ (eye - (v0 + v1 + v2) / 3.0) < 0:
            n = -n
        ndotl = max(0.0, float(n @ L))
        if shadow and ndotl > 0.0:
            hit_p = eye + best_t[m, None] * D[m] + n * 1e-4
            occluded = np.zeros(len(hit_p), dtype=bool)
            for fj in range(len(tris)):
                if fj == fi:
                    continue
                tv0, tv1, tv2 = tris[fj]
                occluded |= _shadow_hit(hit_p, L, tv0, tv1, tv2)
                if occluded.all():
                    break
            shadow_px += int(occluded.sum())
            shade = np.where(occluded, ambient, ambient + (1.0 - ambient) * ndotl)[:, None]
        else:
            shade = ambient + (1.0 - ambient) * ndotl
        if fi >= n_mesh_tris:
            rgb = np.broadcast_to(ground_lin, (m.sum(), 3))
        elif tex_lin is not None:
            rgb = sample_bilinear(tex_lin, best_uv[m, 0], best_uv[m, 1])
        else:
            rgb = np.full((m.sum(), 3), 0.7)
        col[m] = np.clip(rgb * shade, 0, 1)
    img = linear_to_srgb(col).reshape(h, w, 3)
    if stats is not None:
        stats.update({
            "tris_total": len(tris),
            "pixels_hit": int(np.isfinite(best_t).sum()),
            "shadow_pixels": shadow_px,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        })
    return (np.clip(img * 255, 0, 255).astype(np.uint8), best_t.reshape(h, w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tex", default="data/relief.ppm")
    ap.add_argument("--w", type=int, default=256)
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--out", default="out/temple_rt.ppm")
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--ground", action="store_true")
    ap.add_argument("--light", nargs=3, type=float, default=(0.4, 0.9, 0.6))
    args = ap.parse_args()
    mesh = load_obj(args.model)
    tex = read_ppm(args.tex) if args.tex and os.path.exists(args.tex) else None
    model = translate((0, 0, 0)) @ rot_y(35) @ scale((1.4, 1.4, 1.4))
    st = {}
    img, t = render(mesh, w=args.w, h=args.h, tex_u8=tex, model=model,
                    light_dir=tuple(args.light),
                    shadow=args.shadow, ground=args.ground, stats=st)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_ppm(args.out, img)
    hit = np.isfinite(t)
    print(f"model: {mesh.n_tris} triangles   {args.w}x{args.h}   "
          f"pixels hit: {int(hit.sum())}/{args.w*args.h}   "
          f"time: {st['elapsed_ms']:.1f} ms"
          + (f"   shadow_px: {st['shadow_pixels']}" if args.shadow else ""))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
