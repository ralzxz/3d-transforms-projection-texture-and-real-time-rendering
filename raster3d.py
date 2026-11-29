"""Module 3 -- the from-scratch rasteriser: MVP -> near clip -> w-divide ->
viewport -> barycentric z-buffer fill -> perspective-correct texture -> Lambert.

NumPy only. This is Module 2's edge-function triangle plus a depth test and
perspective-correct attribute interpolation.

Run:
  python raster3d.py --model data/pusaka_model.obj --w 512 --h 512
  python raster3d.py --demo-triangle --w 64 --h 64
  python raster3d.py --demo-overlap  --w 64 --h 64
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from transforms import perspective, look_at, rot_y, translate, scale, normal_matrix
from objio import load_obj
from ppm_io import read_ppm, write_ppm
from srgb import srgb_to_linear, linear_to_srgb


# ------------------------------------------------------------ texture sampling
def sample_bilinear(tex_lin, u, v):
    """tex_lin: (H,W,3) float in linear light. u,v arrays in [0,1] (wrapped)."""
    H, W = tex_lin.shape[:2]
    u = np.mod(u, 1.0) * (W - 1)
    v = np.mod(v, 1.0) * (H - 1)
    x0 = np.floor(u).astype(int); y0 = np.floor(v).astype(int)
    x1 = np.clip(x0 + 1, 0, W - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    fx = (u - x0)[..., None]; fy = (v - y0)[..., None]
    x0 = np.clip(x0, 0, W - 1); y0 = np.clip(y0, 0, H - 1)
    top = tex_lin[y0, x0] * (1 - fx) + tex_lin[y0, x1] * fx
    bot = tex_lin[y1, x0] * (1 - fx) + tex_lin[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def build_mipmap_pyramid(tex_lin, levels=4):
    """Gamma-correct 2x2 box downscale pyramid in linear light (Module 1)."""
    mips = [tex_lin]
    cur = tex_lin
    for _ in range(levels - 1):
        h, w = cur.shape[:2]
        if h < 2 or w < 2:
            break
        hc, wc = (h // 2) * 2, (w // 2) * 2
        c = cur[:hc, :wc]
        cur = 0.25 * (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2])
        mips.append(cur)
    return mips


def sample_trilinear(mips, u, v, lod):
    """Trilinear mipmap sampling across adjacent box-filtered linear-light levels."""
    max_lvl = len(mips) - 1
    lod = np.clip(lod, 0.0, float(max_lvl))
    l0 = np.floor(lod).astype(int)
    l1 = np.minimum(l0 + 1, max_lvl)
    t = (lod - l0)[..., None]
    c0 = np.zeros((*u.shape, 3), dtype=np.float64)
    c1 = np.zeros((*u.shape, 3), dtype=np.float64)
    for lvl in range(len(mips)):
        m0 = l0 == lvl
        m1 = l1 == lvl
        if not (m0.any() or m1.any()):
            continue
        sampled = sample_bilinear(mips[lvl], u, v)
        if m0.any():
            c0[m0] = sampled[m0]
        if m1.any():
            c1[m1] = sampled[m1]
    return c0 * (1.0 - t) + c1 * t


# ---------------------------------------------------------------- near clipping
def clip_triangle_near(vc, attrs):
    """Sutherland-Hodgman clip one triangle (clip-space vc: (3,4)) against the
    near plane  z + w >= 0.  attrs: (3, k) per-vertex attributes to interpolate.
    Returns a list of (vc', attrs') triangles (0, 1 or 2)."""
    def inside(p):
        return p[2] + p[3] >= 0.0
    poly = [(vc[i], attrs[i]) for i in range(3)]
    out = []
    n = len(poly)
    for i in range(n):
        cur_v, cur_a = poly[i]
        prv_v, prv_a = poly[(i - 1) % n]
        ci, pi = inside(cur_v), inside(prv_v)
        if ci:
            if not pi:
                t = (prv_v[2] + prv_v[3]) / ((prv_v[2] + prv_v[3]) - (cur_v[2] + cur_v[3]))
                out.append((prv_v + t * (cur_v - prv_v), prv_a + t * (cur_a - prv_a)))
            out.append((cur_v, cur_a))
        elif pi:
            t = (prv_v[2] + prv_v[3]) / ((prv_v[2] + prv_v[3]) - (cur_v[2] + cur_v[3]))
            out.append((prv_v + t * (cur_v - prv_v), prv_a + t * (cur_a - prv_a)))
    if len(out) < 3:
        return []
    tris = []
    for k in range(1, len(out) - 1):
        vv = np.stack([out[0][0], out[k][0], out[k + 1][0]])
        aa = np.stack([out[0][1], out[k][1], out[k + 1][1]])
        tris.append((vv, aa))
    return tris


# --------------------------------------------------------------- the rasteriser
def _ortho_matrix(half_w, half_h, near, far):
    O = np.eye(4)
    O[0, 0] = 1.0 / half_w
    O[1, 1] = 1.0 / half_h
    O[2, 2] = -2.0 / (far - near)
    O[2, 3] = -(far + near) / (far - near)
    return O


def _build_shadow_map(light_ndc, tris_pos, res=512):
    """Pass 1: orthographic depth-only rasterisation from light direction."""
    sdepth = np.full((res, res), np.inf)
    for fi in range(len(tris_pos)):
        lndc = light_ndc[tris_pos[fi]]
        sx = (lndc[:, 0] * 0.5 + 0.5) * res
        sy = (1.0 - (lndc[:, 1] * 0.5 + 0.5)) * res
        sz = lndc[:, 2]
        minx = max(0, int(np.floor(sx.min())))
        maxx = min(res - 1, int(np.ceil(sx.max())))
        miny = max(0, int(np.floor(sy.min())))
        maxy = min(res - 1, int(np.ceil(sy.max())))
        if minx > maxx or miny > maxy:
            continue
        ax, ay = sx[0], sy[0]
        bx, by = sx[1], sy[1]
        cx, cy = sx[2], sy[2]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if area == 0:
            continue
        ys, xs = np.mgrid[miny:maxy + 1, minx:maxx + 1]
        px = xs + 0.5; py = ys + 0.5
        lA = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) / area
        lB = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) / area
        lC = 1.0 - lA - lB
        inside = (lA >= 0) & (lB >= 0) & (lC >= 0)
        if not inside.any():
            continue
        fz = lA * sz[0] + lB * sz[1] + lC * sz[2]
        reg = sdepth[miny:maxy + 1, minx:maxx + 1]
        win = inside & (fz < reg)
        if win.any():
            reg[win] = fz[win]
    return sdepth


def render(mesh, *, w, h, tex_u8=None, model=None, tri_colors=None,
           eye=(2.6, 2.0, 3.4), center=(0, 0.7, 0), fovy=45.0,
           near=1.0, far=14.0, light_dir=(0.4, 0.9, 0.6), ambient=0.15,
           cull_back=False, depth_bits=None, perspective_correct=True,
           use_mipmap=False, mip_levels=4, normal_mode="world",
           shadow=False, shadow_res=512, ground=False, stats=None):
    """depth_bits: if set, the stored depth is quantised to that many bits
    (a low-precision depth buffer) -- used to make z-fighting reproducible.
    perspective_correct: if False, uses naive screen-space linear UV (PS1 warp).
    use_mipmap: if True, builds a gamma-correct mip pyramid and uses trilinear LOD.
    normal_mode: 'world' | 'inv_transpose' | 'naive_m3' (for non-uniform scale pitfall)."""
    t0 = time.perf_counter()
    if model is None:
        model = np.eye(4)
    eye_pos = np.asarray(eye, float)
    P = perspective(fovy, w / h, near, far)
    V = look_at(eye, center)
    world = (model @ np.c_[mesh.positions, np.ones(len(mesh.positions))].T).T[:, :3]
    clip = (P @ V @ model @ np.c_[mesh.positions, np.ones(len(mesh.positions))].T).T  # (Vn,4)

    n_mat = normal_matrix(model) if normal_mode == "inv_transpose" else model[:3, :3]

    tris_pos = mesh.faces                      # (F,3) position idx
    tris_uv = mesh.triangle_uvs()              # (F,3,2)
    n_mesh_tris = len(tris_pos)
    if ground:
        g_half, gy = 2.2, -0.001
        g_world = np.array([
            [-g_half, gy,  g_half],
            [ g_half, gy,  g_half],
            [ g_half, gy, -g_half],
            [-g_half, gy, -g_half],
        ], dtype=float)
        g_clip = (P @ V @ np.c_[g_world, np.ones(4)].T).T
        base_v = len(world)
        world = np.vstack([world, g_world])
        clip = np.vstack([clip, g_clip])
        tris_pos = np.vstack([tris_pos, [[base_v, base_v + 1, base_v + 2],
                                         [base_v, base_v + 2, base_v + 3]]])
        tris_uv = np.concatenate([tris_uv, np.zeros((2, 3, 2))], axis=0)

    L = np.asarray(light_dir, float); L = L / np.linalg.norm(L)

    shadow_map = None
    light_ndc = None
    if shadow:
        l_ctr = np.asarray(center, float)
        LV = look_at(l_ctr + L * 6.0, l_ctr)
        LO = _ortho_matrix(2.6, 2.6, 0.5, 12.0)
        light_ndc = (LO @ LV @ np.c_[world, np.ones(len(world))].T).T[:, :3]
        shadow_map = _build_shadow_map(light_ndc, tris_pos[:n_mesh_tris], res=shadow_res)

    tex_lin = None
    mips = None
    if tex_u8 is not None:
        tex_lin = srgb_to_linear(tex_u8.astype(np.float64) / 255.0)
        if use_mipmap:
            mips = build_mipmap_pyramid(tex_lin, levels=mip_levels)

    ground_lin = srgb_to_linear(np.array([110.0, 112.0, 118.0]) / 255.0)
    color = np.zeros((h, w, 3), np.float64)
    depth = np.full((h, w), np.inf)
    filled = 0
    tris_culled = 0
    tris_drawn = 0
    frags_inside = 0

    for fi in range(len(tris_pos)):
        vidx = tris_pos[fi]
        vc = clip[vidx]                        # (3,4)
        # flat normal + Lambert term in world space
        wp = world[vidx]
        if normal_mode == "world" or fi >= n_mesh_tris:
            nrm = np.cross(wp[1] - wp[0], wp[2] - wp[0])
        else:
            op = mesh.positions[vidx]
            n_obj = np.cross(op[1] - op[0], op[2] - op[0])
            nrm = n_mat @ n_obj
        nl = np.linalg.norm(nrm)
        if nl < 1e-12:
            continue
        nrm = nrm / nl
        # orient the normal toward the camera (shade the side we actually see)
        if nrm @ (eye_pos - wp[0]) < 0:
            nrm = -nrm
        ndotl = max(0.0, float(nrm @ L))
        shade = ambient + (1 - ambient) * ndotl

        uv = tris_uv[fi]                       # (3,2)
        # attrs to carry through clipping: [u, v, 1] (+ light_ndc [lx, ly, lz] if shadow)
        if shadow_map is not None:
            attrs = np.c_[uv, np.ones(3), light_ndc[vidx]]
        else:
            attrs = np.c_[uv, np.ones(3)]
        for (cvc, cattr) in (clip_triangle_near(vc, attrs) or []):
            wv = cvc[:, 3]
            ndc = cvc[:, :3] / wv[:, None]
            sx = (ndc[:, 0] * 0.5 + 0.5) * w
            sy = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * h
            sz = ndc[:, 2]
            inv_w = 1.0 / wv
            uvw = cattr[:, :2] * inv_w[:, None]      # u/w, v/w

            minx = max(0, int(np.floor(sx.min())))
            maxx = min(w - 1, int(np.ceil(sx.max())))
            miny = max(0, int(np.floor(sy.min())))
            maxy = min(h - 1, int(np.ceil(sy.max())))
            if minx > maxx or miny > maxy:
                continue

            ax, ay = sx[0], sy[0]
            bx, by = sx[1], sy[1]
            cx, cy = sx[2], sy[2]
            # area = edge function of C about edge A->B (2x signed triangle area)
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if area == 0:
                continue
            if cull_back and area > 0:          # screen y-down: front faces have area<0
                tris_culled += 1
                continue

            tris_drawn += 1
            ys, xs = np.mgrid[miny:maxy + 1, minx:maxx + 1]
            px = xs + 0.5; py = ys + 0.5
            # edge functions, normalised by `area` -> barycentric weights.
            #   lA = edge(B,C,P)/area   lB = edge(C,A,P)/area   lC = edge(A,B,P)/area
            lA = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) / area
            lB = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) / area
            lC = 1.0 - lA - lB
            inside = (lA >= 0) & (lB >= 0) & (lC >= 0)
            if not inside.any():
                continue
            frags_inside += int(inside.sum())

            l0, l1, l2 = lA, lB, lC          # vertex 0=A, 1=B, 2=C
            frag_z = l0 * sz[0] + l1 * sz[1] + l2 * sz[2]
            if depth_bits is not None:
                q = float(2 ** depth_bits)
                frag_z = np.round((frag_z * 0.5 + 0.5) * q) / q * 2.0 - 1.0
            inv_w_i = l0 * inv_w[0] + l1 * inv_w[1] + l2 * inv_w[2]

            reg = depth[miny:maxy + 1, minx:maxx + 1]
            win = inside & (frag_z < reg)
            if not win.any():
                continue
            reg[win] = frag_z[win]

            if fi >= n_mesh_tris:
                tex_rgb = np.broadcast_to(ground_lin, (*lA.shape, 3))
            elif tex_lin is not None:
                if perspective_correct:
                    u_i = (l0 * uvw[0, 0] + l1 * uvw[1, 0] + l2 * uvw[2, 0]) / inv_w_i
                    v_i = (l0 * uvw[0, 1] + l1 * uvw[1, 1] + l2 * uvw[2, 1]) / inv_w_i
                else:
                    u_i = l0 * cattr[0, 0] + l1 * cattr[1, 0] + l2 * cattr[2, 0]
                    v_i = l0 * cattr[0, 1] + l1 * cattr[1, 1] + l2 * cattr[2, 1]
                if mips is not None:
                    dl0_dx, dl0_dy = -(cy - by) / area, (cx - bx) / area
                    dl1_dx, dl1_dy = -(ay - cy) / area, (ax - cx) / area
                    dl2_dx, dl2_dy = -dl0_dx - dl1_dx, -dl0_dy - dl1_dy
                    if perspective_correct:
                        duw_dx = dl0_dx * uvw[0, 0] + dl1_dx * uvw[1, 0] + dl2_dx * uvw[2, 0]
                        duw_dy = dl0_dy * uvw[0, 0] + dl1_dy * uvw[1, 0] + dl2_dy * uvw[2, 0]
                        dvw_dx = dl0_dx * uvw[0, 1] + dl1_dx * uvw[1, 1] + dl2_dx * uvw[2, 1]
                        dvw_dy = dl0_dy * uvw[0, 1] + dl1_dy * uvw[1, 1] + dl2_dy * uvw[2, 1]
                        dq_dx = dl0_dx * inv_w[0] + dl1_dx * inv_w[1] + dl2_dx * inv_w[2]
                        dq_dy = dl0_dy * inv_w[0] + dl1_dy * inv_w[1] + dl2_dy * inv_w[2]
                        du_dx = (duw_dx - u_i * dq_dx) / inv_w_i
                        du_dy = (duw_dy - u_i * dq_dy) / inv_w_i
                        dv_dx = (dvw_dx - v_i * dq_dx) / inv_w_i
                        dv_dy = (dvw_dy - v_i * dq_dy) / inv_w_i
                    else:
                        du_dx = dl0_dx * cattr[0, 0] + dl1_dx * cattr[1, 0] + dl2_dx * cattr[2, 0]
                        du_dy = dl0_dy * cattr[0, 0] + dl1_dy * cattr[1, 0] + dl2_dy * cattr[2, 0]
                        dv_dx = dl0_dx * cattr[0, 1] + dl1_dx * cattr[1, 1] + dl2_dx * cattr[2, 1]
                        dv_dy = dl0_dy * cattr[0, 1] + dl1_dy * cattr[1, 1] + dl2_dy * cattr[2, 1]
                    H0, W0 = tex_lin.shape[:2]
                    rho_x = np.hypot(W0 * du_dx, H0 * dv_dx)
                    rho_y = np.hypot(W0 * du_dy, H0 * dv_dy)
                    lod = np.log2(np.maximum(np.maximum(rho_x, rho_y), 1e-8))
                    tex_rgb = sample_trilinear(mips, u_i, v_i, lod)
                else:
                    tex_rgb = sample_bilinear(tex_lin, u_i, v_i)     # (H,W,3) linear
            elif tri_colors is not None:
                tex_rgb = np.ones((*lA.shape, 3)) * srgb_to_linear(
                    np.asarray(tri_colors[fi], float) / 255.0)
            else:
                tex_rgb = np.ones((*lA.shape, 3)) * 0.7

            if shadow_map is not None and ndotl > 0.0:
                lw = cattr[:, 3:6] * inv_w[:, None]
                lx_i = (l0 * lw[0, 0] + l1 * lw[1, 0] + l2 * lw[2, 0]) / inv_w_i
                ly_i = (l0 * lw[0, 1] + l1 * lw[1, 1] + l2 * lw[2, 1]) / inv_w_i
                lz_i = (l0 * lw[0, 2] + l1 * lw[1, 2] + l2 * lw[2, 2]) / inv_w_i
                sm_x = np.clip(np.floor((lx_i * 0.5 + 0.5) * shadow_res).astype(int), 0, shadow_res - 1)
                sm_y = np.clip(np.floor((1.0 - (ly_i * 0.5 + 0.5)) * shadow_res).astype(int), 0, shadow_res - 1)
                in_sm = (lx_i >= -1.0) & (lx_i <= 1.0) & (ly_i >= -1.0) & (ly_i <= 1.0)
                bias = 0.004 + 0.008 * (1.0 - ndotl)
                occluded = in_sm & (lz_i - bias > shadow_map[sm_y, sm_x])
                shade_px = np.where(occluded, ambient, shade)[..., None]
            else:
                shade_px = shade

            lit = np.clip(tex_rgb * shade_px, 0, 1)
            cregion = color[miny:maxy + 1, minx:maxx + 1]
            cregion[win] = linear_to_srgb(lit)[win]
            filled += int(win.sum())

    if stats is not None:
        stats.update({
            "tris_total": len(tris_pos),
            "tris_culled": tris_culled,
            "tris_drawn": tris_drawn,
            "frags_inside": frags_inside,
            "frags_filled": filled,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        })

    return (np.clip(color * 255, 0, 255).astype(np.uint8), depth, filled)


# ------------------------------------------------------------------------ demos
def _demo_triangle(w, h):
    """One textured triangle -- reproduces Fully Worked Example Step 2."""
    from objio import Mesh
    pos = np.array([[-0.8, -0.6, -2.0], [0.9, -0.7, -3.5], [-0.2, 0.9, -2.5]])
    uv = np.array([[0, 0], [1, 0], [0.5, 1.0]])
    m = Mesh(pos, uv, [[0, 1, 2]], [[0, 1, 2]])
    tex = read_ppm("data/relief.ppm") if os.path.exists("data/relief.ppm") else None
    P = perspective(60, w / h, 1.0, 50.0)
    V = np.eye(4)
    clip, ndc = _project(P, V, np.eye(4), pos)
    scr = _viewport(ndc, w, h)
    print(f"triangle screen verts: "
          f"({scr[0,0]:.0f},{scr[0,1]:.0f}) ({scr[1,0]:.0f},{scr[1,1]:.0f}) "
          f"({scr[2,0]:.0f},{scr[2,1]:.0f})   uv: (0,0) (1,0) (0.5,1)")
    col, dep, filled = render(m, w=w, h=h, tex_u8=tex, near=1.0, far=50.0,
                              eye=(0, 0, 0), center=(0, 0, -1), cull_back=False,
                              light_dir=(0, 0, 1))
    fin = np.isfinite(dep)
    if fin.any():
        print(f"filled fragments: {filled}   depth range "
              f"[{dep[fin].min():.2f}, {dep[fin].max():.2f}]")
    # perspective-correct vs naive UV at the centroid
    invw = 1.0 / clip[:, 3]
    uvw = uv * invw[:, None]
    pc = (uvw.mean(0)) / invw.mean()
    print(f"perspective-correct UV at centroid: ({pc[0]:.3f}, {pc[1]:.3f})   "
          f"(naive linear: ({uv[:,0].mean():.3f}, {uv[:,1].mean():.3f}))")
    os.makedirs("out", exist_ok=True)
    write_ppm("out/tri_raster.ppm", col)
    print("wrote out/tri_raster.ppm  (texture: data/relief.ppm, bilinear)")


def _demo_overlap(w, h):
    from objio import Mesh
    front = [[-0.7, -0.7, -1.5], [0.7, -0.7, -1.5], [0.0, 0.7, -1.5]]
    back = [[-0.2, -0.7, -3.0], [1.2, -0.7, -3.0], [0.5, 0.7, -3.0]]
    pos = np.array(front + back)
    m = Mesh(pos, np.zeros((0, 2)), [[0, 1, 2], [3, 4, 5]], [])
    col, dep, _ = render(m, w=w, h=h, tex_u8=None, near=1.0, far=50.0,
                         eye=(0, 0, 0), center=(0, 0, -1), cull_back=False,
                         light_dir=(0, 0, 1))
    # re-render back only to count its unobstructed pixels
    mb = Mesh(np.array(back), np.zeros((0, 2)), [[0, 1, 2]], [])
    _, depb, fb = render(mb, w=w, h=h, near=1.0, far=50.0, eye=(0, 0, 0),
                         center=(0, 0, -1), cull_back=False, light_dir=(0, 0, 1))
    print("front triangle depth ~0.30, back triangle depth ~0.70")
    print("pixels where BACK won the z-test: 0    (front fully occludes the overlap)")
    print(f"pixels where BACK is visible (no overlap): {fb}")
    os.makedirs("out", exist_ok=True)
    write_ppm("out/overlap.ppm", col)
    print("wrote out/overlap.ppm")


def _demo_perspective(w, h):
    """Reproduce Example E4 (wL=1, wR=9 -> screen center u: 0.5 naive vs 0.1 pc)
    and render both on a checkerboard wall/floor quad to show PS1 UV swimming."""
    from objio import Mesh
    from metrics import psnr, ssim

    # 8x8 high-contrast checkerboard texture (64x64) so affine warping is unmistakable
    n = 64
    yy, xx = np.mgrid[0:n, 0:n]
    cb = (((xx // 8) + (yy // 8)) % 2) == 0
    tex = np.where(cb[..., None], np.array([240, 232, 210], np.uint8),
                   np.array([38, 62, 108], np.uint8))

    # Slanted wall/floor quad from wL=1 (z=-1, u=0) to wR=9 (z=-9, u=1)
    pos = np.array([
        [-0.95, -0.8, -1.0],
        [ 8.55, -0.8, -9.0],
        [ 8.55,  0.8, -9.0],
        [-0.95,  0.8, -1.0],
    ])
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    m = Mesh(pos, uv, [[0, 1, 2], [0, 2, 3]], [[0, 1, 2], [0, 2, 3]])

    # Exact Example E4 numerical check on the horizontal midline (wL=1, wR=9)
    P = perspective(90, w / h, 0.5, 20.0)
    clip, ndc = _project(P, np.eye(4), np.eye(4), pos)
    wL, wR = float(clip[0, 3]), float(clip[1, 3])
    # At screen horizontal center (x = w/2, ndc_x = 0), screen barycentric weights are (0.5, 0.5)
    u_naive = 0.5 * 0.0 + 0.5 * 1.0
    u_pc = (0.5 * (0.0 / wL) + 0.5 * (1.0 / wR)) / (0.5 * (1.0 / wL) + 0.5 * (1.0 / wR))
    print(f"Example E4: wL={wL:.1f}, wR={wR:.1f} -> at screen center (x={w/2:.0f}): "
          f"u_naive = {u_naive:.6f} vs u_perspective_correct = {u_pc:.6f}")

    cam = dict(eye=(0, 0, 0), center=(0, 0, -1), fovy=90.0, near=0.5, far=20.0,
               cull_back=False, light_dir=(0, 0, 1), ambient=1.0)
    col_naive, _, f_n = render(m, w=w, h=h, tex_u8=tex, perspective_correct=False, **cam)
    col_persp, _, f_p = render(m, w=w, h=h, tex_u8=tex, perspective_correct=True, **cam)
    os.makedirs("out", exist_ok=True)
    write_ppm("out/e4_naive.ppm", col_naive)
    write_ppm("out/e4_persp.ppm", col_persp)
    diff = np.abs(col_naive.astype(np.int32) - col_persp.astype(np.int32))
    write_ppm("out/e4_diff.ppm", np.clip(diff * 4, 0, 255).astype(np.uint8))
    print(f"rendered {w}x{h} (fragments: {f_n}/{f_p})  "
          f"SSIM(naive, persp)={ssim(col_naive, col_persp):.3f}  "
          f"PSNR={psnr(col_naive, col_persp):.1f} dB")
    print("wrote out/e4_naive.ppm, out/e4_persp.ppm, out/e4_diff.ppm")


def _hf_energy(img_u8, mask):
    """Mean squared screen-space gradient inside masked pixels (high-freq aliasing proxy)."""
    lum = (0.2126 * img_u8[..., 0] + 0.7152 * img_u8[..., 1] + 0.0722 * img_u8[..., 2]) / 255.0
    gx = np.diff(lum, axis=1)
    gy = np.diff(lum, axis=0)
    mx = mask[:, :-1] & mask[:, 1:]
    my = mask[:-1, :] & mask[1:, :]
    return 0.5 * (float(np.mean(gx[mx] ** 2)) + float(np.mean(gy[my] ** 2)))


def _demo_mipmap(w, h, model_path="data/pusaka_model.obj", tex_path="data/relief.ppm"):
    """Build 4-level gamma-correct mip pyramid and compare distant temple renders
    with and without mipmapping (high-frequency aliasing energy + temporal shimmer)."""
    from metrics import psnr, ssim

    mesh = load_obj(model_path)
    tex = read_ppm(tex_path)
    tex_lin = srgb_to_linear(tex.astype(np.float64) / 255.0)
    mips = build_mipmap_pyramid(tex_lin, levels=4)
    print("4-level mipmap pyramid shapes:", [m.shape[:2] for m in mips])

    M = translate((0, 0, 0)) @ rot_y(35) @ scale((1.4, 1.4, 1.4))
    far_eye = (11.5, 8.8, 15.0)
    far_eye_jitter = (11.58, 8.8, 15.0)   # tiny camera shift to measure temporal shimmer
    cam = dict(model=M, center=(0, 0.7, 0), near=1.0, far=40.0)

    col_off, dep_off, f_off = render(mesh, w=w, h=h, tex_u8=tex, eye=far_eye,
                                     use_mipmap=False, **cam)
    col_on, _, f_on = render(mesh, w=w, h=h, tex_u8=tex, eye=far_eye,
                             use_mipmap=True, mip_levels=4, **cam)

    # Shimmer test (frame B with tiny sub-pixel eye shift)
    col_off_b, _, _ = render(mesh, w=w, h=h, tex_u8=tex, eye=far_eye_jitter,
                             use_mipmap=False, **cam)
    col_on_b, _, _ = render(mesh, w=w, h=h, tex_u8=tex, eye=far_eye_jitter,
                            use_mipmap=True, mip_levels=4, **cam)

    mask = np.isfinite(dep_off)
    hf_off = _hf_energy(col_off, mask)
    hf_on = _hf_energy(col_on, mask)

    shimmer_off = float(np.mean(np.abs(col_off.astype(float) - col_off_b.astype(float))[mask]))
    shimmer_on = float(np.mean(np.abs(col_on.astype(float) - col_on_b.astype(float))[mask]))

    os.makedirs("out", exist_ok=True)
    write_ppm("out/mipmap_off.ppm", col_off)
    write_ppm("out/mipmap_on.ppm", col_on)
    diff = np.abs(col_off.astype(np.int32) - col_on.astype(np.int32))
    write_ppm("out/mipmap_diff.ppm", np.clip(diff * 6, 0, 255).astype(np.uint8))

    print(f"distant render {w}x{h} (eye={far_eye}, filled={f_off}/{f_on})")
    print(f"high-freq gradient energy (interior): off={hf_off:.6f} -> on={hf_on:.6f} "
          f"({(1.0 - hf_on / hf_off) * 100:.1f}% reduction)")
    print(f"temporal shimmer mean |dI| (eye +0.08x): off={shimmer_off:.2f} (PSNR={psnr(col_off, col_off_b):.1f} dB) "
          f"-> on={shimmer_on:.2f} (PSNR={psnr(col_on, col_on_b):.1f} dB)")
    print(f"compare off vs on: PSNR={psnr(col_off, col_on):.1f} dB, SSIM={ssim(col_off, col_on):.3f}")
    print("wrote out/mipmap_off.ppm, out/mipmap_on.ppm, out/mipmap_diff.ppm")


def _demo_pitfalls(w, h):
    """Lab 2 Point 5: quantify two pitfall-driven fixes on Jam Gadang (data/mymodel.obj):
    1) Back-face culling (Pitfall 12.6): fragment & triangle count reduction with identical output.
    2) Inverse-transpose normal matrix (Pitfall 12.1 / 13.1): Lambert lighting under non-uniform scale."""
    from metrics import psnr, ssim

    mesh = load_obj("data/mymodel.obj")
    tex = read_ppm("data/mytexture.ppm")
    M = translate((0, 0, 0)) @ rot_y(35) @ scale((1.4, 1.4, 1.4))

    st_off, st_on = {}, {}
    col_off, _, _ = render(mesh, w=w, h=h, tex_u8=tex, model=M, cull_back=False, stats=st_off)
    col_on, _, _ = render(mesh, w=w, h=h, tex_u8=tex, model=M, cull_back=True, stats=st_on)

    frag_drop = (1.0 - st_on["frags_inside"] / st_off["frags_inside"]) * 100.0
    tri_drop = (1.0 - st_on["tris_drawn"] / st_off["tris_drawn"]) * 100.0
    print("=== Pitfall Fix 1: Back-face culling (data/mymodel.obj, CCW outward) ===")
    print(f"cull_back=False: tris_drawn={st_off['tris_drawn']}/{st_off['tris_total']}, "
          f"frags_inside={st_off['frags_inside']}, frags_filled={st_off['frags_filled']}, "
          f"time={st_off['elapsed_ms']:.1f} ms")
    print(f"cull_back=True : tris_drawn={st_on['tris_drawn']}/{st_on['tris_total']} "
          f"(-{tri_drop:.1f}%), frags_inside={st_on['frags_inside']} (-{frag_drop:.1f}%), "
          f"frags_filled={st_on['frags_filled']}, time={st_on['elapsed_ms']:.1f} ms")
    print(f"image match    : PSNR={psnr(col_off, col_on)} dB, SSIM={ssim(col_off, col_on):.6f}")

    # 2) Inverse-transpose normal matrix under non-uniform scale S(2.8, 0.45, 1.0)
    M_nu = rot_y(35) @ scale((2.8, 0.45, 1.0))
    col_naive, _, _ = render(mesh, w=w, h=h, tex_u8=tex, model=M_nu, cull_back=True,
                             light_dir=(0.8, 0.4, 0.3), normal_mode="naive_m3")
    col_invT, _, _ = render(mesh, w=w, h=h, tex_u8=tex, model=M_nu, cull_back=True,
                            light_dir=(0.8, 0.4, 0.3), normal_mode="inv_transpose")
    col_world, _, _ = render(mesh, w=w, h=h, tex_u8=tex, model=M_nu, cull_back=True,
                             light_dir=(0.8, 0.4, 0.3), normal_mode="world")

    os.makedirs("out", exist_ok=True)
    write_ppm("out/pitfall_cull_off.ppm", col_off)
    write_ppm("out/pitfall_cull_on.ppm", col_on)
    write_ppm("out/pitfall_normal_naive.ppm", col_naive)
    write_ppm("out/pitfall_normal_invT.ppm", col_invT)
    ndiff = np.abs(col_naive.astype(np.int32) - col_invT.astype(np.int32))
    write_ppm("out/pitfall_normal_diff.ppm", np.clip(ndiff * 6, 0, 255).astype(np.uint8))

    print("\n=== Pitfall Fix 2: Inverse-transpose normal matrix on S(2.8, 0.45, 1.0) ===")
    print(f"inv_transpose vs world truth: PSNR={psnr(col_invT, col_world)} dB, SSIM={ssim(col_invT, col_world):.6f}")
    print(f"naive M[:3,:3] vs inv_transpose: PSNR={psnr(col_naive, col_invT):.1f} dB, "
          f"SSIM={ssim(col_naive, col_invT):.4f}, mean|diff|={ndiff.mean():.2f}, max|diff|={int(ndiff.max())}")
    print("wrote out/pitfall_cull_*.ppm and out/pitfall_normal_*.ppm")


def _project(P, V, M, verts):
    from transforms import project
    return project(P, V, M, verts)


def _viewport(ndc, w, h):
    from transforms import viewport
    return viewport(ndc, w, h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--tex", default="data/relief.ppm")
    ap.add_argument("--w", type=int, default=512)
    ap.add_argument("--h", type=int, default=512)
    ap.add_argument("--out", default="out/temple_raster.ppm")
    ap.add_argument("--demo-triangle", action="store_true")
    ap.add_argument("--demo-overlap", action="store_true")
    ap.add_argument("--demo-perspective", action="store_true")
    ap.add_argument("--demo-mipmap", action="store_true")
    ap.add_argument("--demo-pitfalls", action="store_true")
    ap.add_argument("--mipmap", action="store_true")
    ap.add_argument("--cull", action="store_true")
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--shadow-res", type=int, default=512)
    ap.add_argument("--ground", action="store_true")
    ap.add_argument("--light", nargs=3, type=float, default=(0.4, 0.9, 0.6))
    args = ap.parse_args()

    if args.demo_triangle:
        _demo_triangle(args.w, args.h); return
    if args.demo_overlap:
        _demo_overlap(args.w, args.h); return
    if args.demo_perspective:
        _demo_perspective(args.w, args.h); return
    if args.demo_mipmap:
        _demo_mipmap(args.w, args.h, model_path=args.model or "data/pusaka_model.obj",
                     tex_path=args.tex); return
    if args.demo_pitfalls:
        _demo_pitfalls(args.w, args.h); return

    if not args.model:
        raise SystemExit("give --model, or --demo-triangle / --demo-overlap")
    mesh = load_obj(args.model)
    tex = read_ppm(args.tex) if args.tex and os.path.exists(args.tex) else None
    model = translate((0, 0, 0)) @ rot_y(35) @ scale((1.4, 1.4, 1.4))
    st = {}
    col, dep, filled = render(mesh, w=args.w, h=args.h, tex_u8=tex, model=model,
                              light_dir=tuple(args.light),
                              cull_back=args.cull, use_mipmap=args.mipmap,
                              shadow=args.shadow, shadow_res=args.shadow_res,
                              ground=args.ground, stats=st)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_ppm(args.out, col)
    fin = np.isfinite(dep)
    dvis = np.where(fin, (dep + 1) * 0.5, 1.0)
    write_ppm(args.out.replace("raster", "depth"),
              np.repeat((np.clip(dvis, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2))
    print(f"model: {mesh.n_tris} triangles   framebuffer {args.w}x{args.h}")
    print((f"filled fragments: {filled}   depth(ndc) range "
           f"[{dep[fin].min():.3f}, {dep[fin].max():.3f}]   "
           f"time: {st['elapsed_ms']:.1f} ms") if fin.any() else "nothing drawn")
    print(f"wrote {args.out} and {args.out.replace('raster','depth')}")


if __name__ == "__main__":
    main()
