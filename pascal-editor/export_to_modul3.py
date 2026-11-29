#!/usr/bin/env python3
"""Export Jam Gadang model & procedural atlas from jam-gadang-export.py
into Modul 3's native Wavefront OBJ + binary P6 PPM format.

Non-destructive: imports model() and shade() from jam-gadang-export.py
without triggering its __main__ GLB/PNG output, normalizes scale to match
the default Modul 3 camera, and converts glTF UVs (top-left) to OBJ UVs
(bottom-left) so objio.load_obj(flip_v=True) and Three.js tex.flipY=true
both sample the atlas right-side up.

Run from repo root:
  .venv/Scripts/python.exe pascal-editor/export_to_modul3.py
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ppm_io import write_ppm  # noqa: E402


def _load_source_module(path: Path):
    spec = importlib.util.spec_from_file_location("jam_gadang_export", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_atlas_rgb(jg_mod, size: int = 1024) -> np.ndarray:
    """Reproduce jam-gadang-export.py's 4x4 tile atlas as an (H, W, 3) uint8 array."""
    if size % 4 != 0:
        raise ValueError("Atlas size must be divisible by 4")
    tile = size // 4
    coord = [jg_mod.clamp(((i + 0.5) / tile - 0.03125) / 0.9375) for i in range(tile)]
    buf = bytearray()
    for y in range(size):
        row = (y // tile) * 4
        v = 1.0 - coord[y % tile]
        for x in range(size):
            buf.extend(jg_mod.shade(row + x // tile, coord[x % tile], v))
    return np.frombuffer(buf, dtype=np.uint8).reshape((size, size, 3)).copy()


def export_obj(path: Path, verts, faces, uvs, scale_factor: float = 1.0 / 16.0) -> tuple[int, int, int]:
    """Scale positions uniformly, flip UV v for OBJ origin, deduplicate UVs, and write OBJ."""
    unique_uvs: list[tuple[float, float]] = []
    uv_index: dict[tuple[float, float], int] = {}
    face_uvs: list[tuple[int, int, int]] = []

    for tri_uv in uvs:
        idx_triplet = []
        for u, v in tri_uv:
            uv_obj = (round(float(u), 7), round(1.0 - float(v), 7))
            if uv_obj not in uv_index:
                uv_index[uv_obj] = len(unique_uvs)
                unique_uvs.append(uv_obj)
            idx_triplet.append(uv_index[uv_obj])
        face_uvs.append((idx_triplet[0], idx_triplet[1], idx_triplet[2]))

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Module 3 -- Jam Gadang low-poly heritage model (Lab 1 Point 2)\n")
        fh.write(f"# Uniform scale: {scale_factor:.6f}, UV origin: OBJ bottom-left\n")
        for x, y, z in verts:
            fh.write(f"v {x * scale_factor:.6f} {y * scale_factor:.6f} {z * scale_factor:.6f}\n")
        for u, v in unique_uvs:
            fh.write(f"vt {u:.6f} {v:.6f}\n")
        for (a, b, c), (ua, ub, uc) in zip(faces, face_uvs):
            fh.write(f"f {a + 1}/{ua + 1} {b + 1}/{ub + 1} {c + 1}/{uc + 1}\n")

    return len(verts), len(unique_uvs), len(faces)


def main():
    ap = argparse.ArgumentParser(description="Export Jam Gadang to Modul 3 OBJ + P6 PPM")
    ap.add_argument("--src", type=Path, default=Path(__file__).resolve().parent / "jam-gadang-export.py")
    ap.add_argument("--obj", type=Path, default=ROOT / "data" / "mymodel.obj")
    ap.add_argument("--tex", type=Path, default=ROOT / "data" / "mytexture.ppm")
    ap.add_argument("--scale", type=float, default=1.0 / 16.0)
    ap.add_argument("--tex-size", type=int, default=1024)
    args = ap.parse_args()

    jg_mod = _load_source_module(args.src)
    verts, faces, uvs, _normals = jg_mod.model()

    n_v, n_vt, n_f = export_obj(args.obj, verts, faces, uvs, scale_factor=args.scale)
    atlas = build_atlas_rgb(jg_mod, size=args.tex_size)
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    nbytes = write_ppm(str(args.tex), atlas)

    print(f"Wrote {args.obj}: {n_v} vertices, {n_vt} UVs, {n_f} triangles (scale={args.scale:.6f})")
    print(f"Wrote {args.tex}: {args.tex_size}x{args.tex_size} P6 PPM ({nbytes} bytes)")


if __name__ == "__main__":
    main()
