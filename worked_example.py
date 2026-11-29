"""Module 3 -- Fully Worked Example, Step 1: trace a point through every
coordinate space (object -> world -> view -> clip -> NDC -> screen).

Default (no args): reproduces the starter point (2,3,4) with
  M = Ry(90) @ T(1,0,-1), V = lookAt((0,0,8),(0,0,0)), 800x600.

Custom model vertex (e.g. Lab 1 Point 3):
  python worked_example.py --obj data/mymodel.obj --vertex 268 --scene render
"""
from __future__ import annotations

import argparse

import numpy as np

from objio import load_obj
from transforms import (translate, scale, rot_y, look_at, perspective,
                        viewport, perspective_divide_2d)


def trace_point(p, M, V, P, w, h, m_label, v_label, p_label,
                precision=3, run_e1_check=False):
    np.set_printoptions(precision=precision, suppress=True)
    p_hom = np.r_[p, 1.0]
    print(f"object p        = {p_hom}")

    world = M @ p_hom
    print(f"model  {m_label}; world  = M p       = {world}")

    eye = V @ world
    print(f"view   {v_label}; eye    = V world   = {eye}   "
          f"(z={eye[2]:.3f}: {'in front' if eye[2] < 0 else 'BEHIND'}, dist {abs(eye[2]):.3f})")

    clip = P @ eye
    print(f"proj   {p_label}")
    print(f"clip            = P eye              = {clip}")
    ndc = clip[:3] / clip[3]
    print(f"ndc  = clip/clip.w                   = {ndc}")

    scr = viewport(ndc[None, :], w, h)[0]
    print(f"screen ({w}x{h}) = [{scr[0]:.3f} {scr[1]:.3f}]  "
          f"(px [{scr[0]:.0f} {scr[1]:.0f}])  depth {(ndc[2] + 1) * 0.5:.3f}")

    if run_e1_check:
        print()
        print("--- Example E1 cross-check (bare similar-triangles projection) ---")
        print(f"world point (pre-view) = {world[:3]}   -> after Ry(90) of (3,3,3): (3,3,-3)")
        proj2d = perspective_divide_2d(world[:3], d=2)
        print(f"perspective divide d=2 of (3,3,-3)   = {proj2d}   (expected [2. 2.])")


def main():
    ap = argparse.ArgumentParser(description="Trace one vertex through all 6 coordinate spaces")
    ap.add_argument("--obj", help="Optional path to OBJ model (e.g. data/mymodel.obj)")
    ap.add_argument("--vertex", type=int, default=0, help="0-based vertex index in OBJ")
    ap.add_argument("--scene", choices=["worked", "render"], default="worked",
                    help="Transform preset: 'worked' (E1 default) or 'render' (raster3d/Three.js)")
    ap.add_argument("--show-matrices", action="store_true", help="Print 4x4 M and V matrices")
    args = ap.parse_args()

    if args.obj:
        mesh = load_obj(args.obj)
        if not (0 <= args.vertex < len(mesh.positions)):
            raise SystemExit(f"vertex index {args.vertex} out of range [0, {len(mesh.positions) - 1}]")
        p = mesh.positions[args.vertex]
        print(f"model file      = {args.obj}  (vertex index {args.vertex} / OBJ v {args.vertex + 1})")
    else:
        p = np.array([2.0, 3.0, 4.0])

    if args.scene == "render":
        M = translate((0, 0, 0)) @ rot_y(35) @ scale((1.4, 1.4, 1.4))
        V = look_at(eye=(2.6, 2.0, 3.4), center=(0, 0.7, 0))
        P = perspective(45, 1.0, 1.0, 14.0)
        W, H = 512, 512
        m_label = "M = Ry(35) . S(1.4,1.4,1.4)       "
        v_label = "V = lookAt([2.6,2,3.4],[0,0.7,0])"
        p_label = "P = perspective(45deg, 1, 1, 14)"
        prec = 6
    else:
        M = rot_y(90) @ translate((1, 0, -1))
        V = look_at(eye=(0, 0, 8), center=(0, 0, 0))
        P = perspective(60, 1.0, 1.0, 50.0)
        W, H = 800, 600
        m_label = "M = Ry(90) . T(1,0,-1)       "
        v_label = "V = lookAt(eye=[0,0,8], ctr=0)"
        p_label = "P = perspective(60deg, 1, 1, 50)"
        prec = 3

    if args.show_matrices:
        np.set_printoptions(precision=6, suppress=True)
        print("M =\n", M)
        print("V =\n", V)
        print()

    trace_point(p, M, V, P, W, H, m_label, v_label, p_label,
                precision=prec, run_e1_check=(args.obj is None and args.scene == "worked"))


if __name__ == "__main__":
    main()

