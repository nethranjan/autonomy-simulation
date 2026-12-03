"""
Generates assets for the Shaastra 2027 Caterpillar Autonomy Challenge Arena (9m x 5m):
  - arena_heightfield.png : 360x200 terrain heightfield (tilled dry sand + 4 sculpted 3D craters)
  - arena_surface.png     : 1800x1000 dry sand albedo texture with subtle competition zone overlays
                            (Starting Zone, Construction Zone, 1.25m x 0.9m Target Berm, Excavation Zone)
  - boulder_1..4.stl      : 4 distinct faceted 3D boulder meshes (unit diameter = 1.0 m, scaled in XML)
  - aruco_0..2.png        : 3 high-contrast 4x4 ArUco navigation fiducial textures (25cm x 25cm)
"""
import os
import struct
import math
import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = r"c:\mujoco simulation\rover_workspace\meshes"

ARENA_X = 9.0
ARENA_Y = 5.0
Z_MAX = 0.30       # 30 cm depth of tilled dry sand
Z_NOM = 0.20       # flat ground plane sits at 0.20 m inside hfield (placed at z=-0.20 -> world Z=0.0)

# Exact crater definitions: (cx, cy, radius_m, depth_m, rim_height_m)
# 3 craters in Obstacle Zone (up to 40-50cm width) + 1 crater in Excavation Zone
CRATERS = [
    (4.20, 4.15, 0.25, 0.145, 0.024),  # 50 cm crater (top-mid obstacle zone)
    (4.55, 1.95, 0.24, 0.135, 0.022),  # 48 cm crater (lower-mid obstacle zone)
    (6.35, 3.15, 0.21, 0.115, 0.018),  # 42 cm crater (east obstacle zone)
    (8.45, 2.05, 0.23, 0.125, 0.020),  # 46 cm crater (excavation zone)
]


def generate_random_craters():
    """Generate 3 fresh random Obstacle-Zone craters (40-50cm) + 1 Excavation-Zone crater."""
    rng = np.random.default_rng()
    obs_craters = []
    specs = [(0.25, 0.145, 0.024), (0.24, 0.135, 0.022), (0.21, 0.115, 0.018)]
    for rad, depth, rim in specs:
        for _ in range(200):
            cx = float(rng.uniform(2.60, 6.90))
            cy = float(rng.uniform(0.80, 4.20))
            if any(math.hypot(cx - px, cy - py) < 1.35 for px, py, *_ in obs_craters):
                continue
            obs_craters.append((cx, cy, rad, depth, rim))
            break
    obs_craters.append((8.45, 2.05, 0.23, 0.125, 0.020))
    return obs_craters


def build_heightfield_and_texture(craters=None, quiet=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(2027)
    active_craters = craters if craters is not None else CRATERS

    # 1. Heightfield: 360 (X) x 200 (Y) -> 2.5 cm/pixel resolution
    nx, ny = 360, 200
    xs = np.linspace(0.0, ARENA_X, nx)
    # MuJoCo hfield PNG row 0 = +Y (top), row ny-1 = -Y (bottom)
    ys = np.linspace(ARENA_Y, 0.0, ny)
    X, Y = np.meshgrid(xs, ys)

    H = np.full((ny, nx), Z_NOM, dtype=np.float64)

    # Subtle tilled-sand undulations outside flat Starting & Construction zones
    sand_ripples = (
        0.005 * np.sin(2.0 * math.pi * X / 1.8 + 0.4) * np.cos(2.0 * math.pi * Y / 1.4)
        + 0.003 * np.sin(2.0 * math.pi * (X + 0.7 * Y) / 0.65)
        + rng.normal(0.0, 0.0018, size=(ny, nx))
    )
    # Keep Starting Zone (X<2, Y>2.5) and Construction Zone (X<2, Y<1.5) extra level
    flat_mask = np.ones((ny, nx), dtype=np.float64)
    in_start = (X < 2.05) & (Y > 2.45)
    in_const = (X < 2.05) & (Y < 1.55)
    flat_mask[in_start | in_const] = 0.15
    H += sand_ripples * flat_mask

    # Sculpt 3D craters (parabolic bowl + smooth Gaussian raised rim)
    for cx, cy, r, depth, rim in active_craters:
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        u = dist / r
        bowl = np.where(u < 1.0, -depth * np.maximum(0.0, 1.0 - u ** 2) ** 1.3, 0.0)
        rim_profile = rim * np.exp(-((u - 1.08) / 0.24) ** 2)
        H += bowl + rim_profile

    H = np.clip(H, 0.01, Z_MAX - 0.005)
    # Anchor exact [0, Z_MAX] range on two corner pixels tucked under the perimeter walls
    # so MuJoCo's PNG hfield normalization preserves exact Z_NOM = 0.20 m -> world Z = 0.000 m
    H[0, 0] = 0.0
    H[0, 1] = Z_MAX
    h_u8 = np.round((H / Z_MAX) * 255.0).astype(np.uint8)
    Image.fromarray(h_u8, mode="L").save(os.path.join(OUT_DIR, "arena_heightfield.png"))
    if not quiet:
        print(f"Saved arena_heightfield.png ({nx}x{ny}), nominal Z_NOM={Z_NOM:.3f}m anchored exactly")

    # 2. High-res Arena Surface Albedo Texture: 1800 x 1000 (5 mm/pixel)
    tw, th = 1800, 1000
    tx = np.linspace(0.0, ARENA_X, tw)
    ty = np.linspace(ARENA_Y, 0.0, th)
    TX, TY = np.meshgrid(tx, ty)

    # Rich warm dry tilled sand base color (balanced so directional lights never blow out)
    grain = rng.normal(0.0, 9.0, size=(th, tw))
    streak = 6.0 * np.sin(2.0 * math.pi * (TX * 1.1 + TY * 0.2) / 0.16)
    base_r = np.clip(164 + grain + streak, 0, 255)
    base_g = np.clip(138 + grain * 0.9 + streak * 0.85, 0, 255)
    base_b = np.clip(104 + grain * 0.8 + streak * 0.7, 0, 255)
    rgb = np.stack([base_r, base_g, base_b], axis=-1)

    # Darken inside craters and brighten rims slightly for realistic depth cues
    for cx, cy, r, depth, rim in active_craters:
        u = np.sqrt((TX - cx) ** 2 + (TY - cy) ** 2) / r
        shade = np.where(u < 1.0, 1.0 - 0.34 * np.maximum(0.0, 1.0 - u ** 2), 1.0 + 0.08 * np.exp(-((u - 1.08) / 0.22) ** 2))
        rgb *= shade[..., None]

    # Clear competition zone tints matching Page 2 diagram
    def blend_rect(x0, x1, y0, y1, color, alpha):
        m = (TX >= x0) & (TX <= x1) & (TY >= y0) & (TY <= y1)
        rgb[m] = (1.0 - alpha) * rgb[m] + alpha * np.array(color, dtype=np.float64)

    # Green Starting Zone: X in [0, 2.0], Y in [2.5, 5.0]
    blend_rect(0.0, 2.0, 2.5, 5.0, (95, 195, 85), 0.34)
    # Blue-Grey Construction Zone: X in [0, 2.0], Y in [0.0, 1.5]
    blend_rect(0.0, 2.0, 0.0, 1.5, (85, 115, 168), 0.36)
    # Lighter Target Berm Box inside Construction Zone: 1.25m x 0.90m centered at (1.0, 0.75)
    blend_rect(0.375, 1.625, 0.30, 1.20, (215, 205, 190), 0.35)
    # Pink Excavation Zone: X in [7.5, 9.0], Y in [0.0, 5.0]
    blend_rect(7.5, 9.0, 0.0, 5.0, (215, 115, 175), 0.32)

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    def m2px(x, y):
        return (int(round(x / ARENA_X * (tw - 1))), int(round((ARENA_Y - y) / ARENA_Y * (th - 1))))

    def draw_dashed_line(p0, p1, color, width=6, dash=28, gap=18):
        x0, y0 = m2px(*p0)
        x1, y1 = m2px(*p1)
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1:
            return
        dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + dash, dist)
            draw.line(
                [(x0 + dx * pos, y0 + dy * pos), (x0 + dx * end, y0 + dy * end)],
                fill=color, width=width,
            )
            pos += dash + gap

    # Dashed black zone dividers matching Page 2 diagram
    draw_dashed_line((2.0, 2.5), (2.0, 5.0), (45, 55, 45), width=7)
    draw_dashed_line((0.0, 2.5), (2.0, 2.5), (45, 55, 45), width=7)
    draw_dashed_line((0.0, 1.5), (2.0, 1.5), (40, 50, 70), width=7)
    draw_dashed_line((2.0, 0.0), (2.0, 1.5), (40, 50, 70), width=7)
    draw_dashed_line((7.5, 0.0), (7.5, 5.0), (95, 45, 75), width=7)

    # Crisp red Target Berm rectangle (1.25 m x 0.90 m: X=[0.375, 1.625], Y=[0.30, 1.20])
    tl = m2px(0.375, 1.20)
    br = m2px(1.625, 0.30)
    draw.rectangle([tl, br], outline=(215, 42, 42), width=8)

    # Inner rounded berm footprint guide + target crosshair (X=1.0, Y=0.75)
    btl = m2px(0.50, 1.08)
    bbr = m2px(1.50, 0.42)
    draw.rounded_rectangle([btl, bbr], radius=40, outline=(35, 125, 130), width=5)
    cx, cy = m2px(1.0, 0.75)
    draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], outline=(35, 125, 130), width=4)
    draw.line([(cx - 10, cy - 10), (cx + 10, cy + 10)], fill=(35, 125, 130), width=4)
    draw.line([(cx - 10, cy + 10), (cx + 10, cy - 10)], fill=(35, 125, 130), width=4)

    img.save(os.path.join(OUT_DIR, "arena_surface.png"))
    if not quiet:
        print(f"Saved arena_surface.png ({tw}x{th})")


def make_icosphere(subdivisions=2):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]
    verts = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(subdivisions):
        cache = {}
        new_faces = []
        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (verts[a] + verts[b]) * 0.5
                m /= np.linalg.norm(m)
                cache[key] = len(verts)
                verts.append(m)
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def build_boulder_meshes():
    base_v, faces = make_icosphere(subdivisions=2)
    stl_dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])

    for idx in range(1, 5):
        rng = np.random.default_rng(100 + idx * 37)
        v = base_v.copy()
        # Apply random multi-frequency rock faceting + slight base flattening
        dirs = rng.normal(size=(8, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        amps = rng.uniform(0.06, 0.16, size=8)
        radii = np.ones(len(v))
        for d, a in zip(dirs, amps):
            radii += a * np.cos(2.4 * (v @ d) + rng.uniform(0, 6.28))
        radii *= rng.uniform(0.92, 1.08, size=len(v))
        v *= radii[:, None]
        # Normalize horizontal radius to 0.5 m (unit diameter = 1.0 m) and flatten bottom slightly
        horiz_max = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2).max()
        v[:, 0] /= (2.0 * horiz_max)
        v[:, 1] /= (2.0 * horiz_max)
        v[:, 2] /= (2.0 * horiz_max)
        v[:, 2] = np.where(v[:, 2] < -0.22, -0.22 + 0.3 * (v[:, 2] + 0.22), v[:, 2])
        # Shift bottom to z = 0
        v[:, 2] -= v[:, 2].min()

        tris = np.zeros(len(faces), dtype=stl_dtype)
        for fi, (a, b, c) in enumerate(faces):
            va, vb, vc = v[a], v[b], v[c]
            n = np.cross(vb - va, vc - va)
            nl = np.linalg.norm(n)
            tris["n"][fi] = (n / nl) if nl > 1e-12 else (0, 0, 1)
            tris["v"][fi] = [va, vb, vc]

        out_path = os.path.join(OUT_DIR, f"boulder_{idx}.stl")
        with open(out_path, "wb") as f:
            f.write(b"Procedural Arena Boulder STL".ljust(80, b"\x00"))
            f.write(struct.pack("<I", len(tris)))
            f.write(tris.tobytes())
        print(f"Saved boulder_{idx}.stl ({len(tris)} tris, height={v[:,2].max():.3f} per unit diam)")


def build_aruco_markers():
    """Generate 3 crisp 4x4 ArUco-style fiducial textures (25cm x 25cm compliance, Page 12)."""
    patterns = [
        # ID 0 (4x4 interior bits: 1=white, 0=black)
        [
            [1, 0, 1, 1],
            [0, 1, 0, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 0],
        ],
        # ID 1
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [1, 0, 0, 1],
            [1, 0, 1, 0],
        ],
        # ID 2
        [
            [0, 0, 1, 0],
            [0, 0, 1, 0],
            [0, 0, 1, 1],
            [1, 1, 0, 1],
        ],
    ]
    # 8x8 grid: 1-cell white quiet border + 1-cell black frame + 4x4 data
    cell = 32
    size = 8 * cell
    for idx, pat in enumerate(patterns):
        arr = np.full((size, size), 245, dtype=np.uint8)  # non-glare white border
        # Black outer fiducial frame (cells 1..6)
        arr[cell:7 * cell, cell:7 * cell] = 18
        for r in range(4):
            for c in range(4):
                if pat[r][c] == 1:
                    r0, c0 = (r + 2) * cell, (c + 2) * cell
                    arr[r0:r0 + cell, c0:c0 + cell] = 245
        Image.fromarray(arr, mode="L").convert("RGB").save(
            os.path.join(OUT_DIR, f"aruco_{idx}.png")
        )
    print("Saved aruco_0.png, aruco_1.png, aruco_2.png")


if __name__ == "__main__":
    build_heightfield_and_texture()
    build_boulder_meshes()
    build_aruco_markers()
