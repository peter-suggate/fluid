"""Build Canal Digger's kitchen garden. All coordinates are metres in the Y-up game.
blender -b -P tools/blender/canal_digger_scenery.py [-- --preview-only | --bake-only]
"""

import json
import math
import random
import subprocess
import sys
from math import cos, sin, pi, tau
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
GAME = json.loads((ROOT / "lib/games/canal-digger/canal-digger.generated.json").read_text())
OUT = ROOT / "public/assets/canal-digger"
SOURCE = ROOT / "assets/canal-digger/kitchen-garden.blend"
LAYOUT = ROOT / "lib/core/imported-assets/metadata/canal-kitchen-garden.json"
SCRATCH = Path.home() / "code/me/fluid-scratch/games/scenes/canal-digger"
CAMERA = dict(
    azimuth_rad=0.81,
    elevation_rad=0.425,
    distance_m=5.51,
    tanHalfFov=0.248,
    target_m=dict(x=0.31, y=0.737, z=-0.42),
)
SUN = [0.29, 0.61, 0.74]
SUN_COLOR = [1, 0.785, 0.56]
SUN_ENERGY = 3.67
EXPOSURE = 1.035
TUSSOCK_CENTRES = [
    (-1.90, -0.28),
    (-1.81, -0.49),
    (-1.65, -0.85),
    (-1.32, -0.64),
    (-1.04, 0.91),
    (-0.88, -0.74),
    (-0.19, -1.04),
    (-0.11, -0.72),
    (0.42, 0.94),
    (0.56, 0.86),
    (0.65, -0.85),
    (1.34, -0.82),
    (1.49, 0.64),
    (1.45, 0.94),
    (1.38, 1.1),
    (-1.70, 1.14),
    (-1.94, 1.05),
    (-1.11, 1.34),
    (-1.18, 1.25),
]
rng = random.Random(43157)
materials, assets, instances = {}, {}, []


def xyz(p):
    return Vector((p[0], -p[2], p[1]))


def paint(name, rgb, rough=0.83, texture=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    color = np.array(rgb) / 255
    linear = np.where(color < 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    p.inputs["Base Color"].default_value = (*linear, 1)
    p.inputs["Roughness"].default_value = rough
    if texture:
        size = 128
        y, x = np.mgrid[0:size, 0:size] * tau / size
        band = np.sin
        gen = np.random.default_rng(171)
        freq = np.fft.fftfreq(size) * size
        power = freq[:, None] ** 2 + freq[None, :] ** 2
        spectrum = np.fft.fft2(gen.normal(size=(size, size)))
        broad = np.fft.ifft2(spectrum * np.exp(-power / 28)).real
        broad = np.tanh(broad / broad.std() * 1.2)
        fleck = np.fft.ifft2(spectrum * np.exp(-power / 170)).real
        broad += 0.27 * np.tanh(fleck / fleck.std() * 2.6)
        flecks = band(19 * x + 2 * band(8 * y)) * band(17 * y - x)
        if name == "ashlar":
            value = 1 + 0.036 * broad + 0.008 * flecks
            grain_roughness = rough + 0.018 * broad + 0.009 * flecks
        else:
            value = 1 + 0.085 * broad + 0.014 * flecks
            grain_roughness = rough + 0.05 * broad + 0.02 * flecks
        for channel, src in [
            ("Base Color", np.clip(color * value[:, :, None], 0, 1)),
            ("Roughness", np.repeat(np.clip(grain_roughness, 0, 1)[:, :, None], 3, axis=2)),
        ]:
            tex = m.node_tree.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.new(name + " " + channel, size, size, alpha=False)
            tex.image.colorspace_settings.name = "sRGB" if channel == "Base Color" else "Non-Color"
            pix = np.ones((size, size, 4), dtype="float32")
            pix[:, :, :3] = src
            tex.image.pixels.foreach_set(pix.ravel())
            tex.image.pack()
            m.node_tree.links.new(tex.outputs["Color"], p.inputs[channel])
    materials[name] = m


def palette():
    for name, col in {
        "loam": (179, 108, 55),
        "sod": (149, 128, 66),
        "silt": (106, 74, 43),
        "ashlar": (158, 139, 114),
        "honey stone": (179, 153, 124),
        "wet stone": (123, 112, 99),
        "moss": (134, 143, 63),
        "moss light": (159, 161, 73),
        "hazel": (118, 76, 43),
        "peeled hazel": (174, 121, 69),
        "chestnut": (132, 80, 38),
        "oak": (181, 123, 63),
        "cord": (204, 168, 108),
        "sage": (102, 151, 119),
        "jade": (81, 133, 106),
        "lavender": (156, 129, 159),
        "pea": (126, 151, 70),
        "young leaf": (159, 170, 79),
        "leaf shade": (83, 112, 56),
        "flower": (235, 141, 160),
        "rose": (210, 101, 119),
        "pollen": (241, 181, 74),
        "squash": (229, 136, 47),
        "squash gold": (247, 157, 59),
        "pod": (212, 83, 42),
        "cream": (227, 203, 151),
        "oxblood": (145, 59, 46),
        "stream gravel": (121, 132, 109),
        "thicket": (70, 102, 53),
    }.items():
        paint(name, col, texture=name in ("loam", "sod", "ashlar", "oak", "stream gravel"))


def mesh(name, verts, faces, pal, ids=None, smooth=False):
    d = bpy.data.meshes.new(name)
    d.from_pydata([xyz(v) for v in verts], [], faces)
    for material in pal:
        d.materials.append(materials[material])
    if ids is not None:
        d.polygons.foreach_set("material_index", ids)
    bm = bmesh.new()
    bm.from_mesh(d)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(d)
    bm.free()
    d.update()
    uv = d.uv_layers.new(name="Garden metres")
    for f in d.polygons:
        f.use_smooth = smooth
        axis = max(range(3), key=lambda k: abs(f.normal[k]))
        i, j = [(1, 2), (0, 2), (0, 1)][axis]
        for loop in f.loop_indices:
            co = d.vertices[d.loops[loop].vertex_index].co
            uv.data[loop].uv = (co[i] / 0.68, co[j] / 0.68)
    obj = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def skin(name, sections, pal, choose=None, loop=False, smooth=False):
    n = len(sections[0])
    verts = [v for section in sections for v in section]
    faces = []
    ids = []
    for i in range(len(sections) if loop else len(sections) - 1):
        for j in range(n):
            i2, j2 = (i + 1) % len(sections), (j + 1) % n
            faces.append((i * n + j, i * n + j2, i2 * n + j2, i2 * n + j))
            ids.append(choose(i, j) if choose else 0)
    if not loop:
        faces.extend([tuple(reversed(range(n))), tuple(range(len(verts) - n, len(verts)))])
        ids.extend([0, 0])
    return mesh(name, verts, faces, pal, ids, smooth)


def tube(name, points, radii, mat, sides=7, loop=False):
    rows = []
    for i, p in enumerate(points):
        start = points[i - 1] if i or loop else p
        end = points[(i + 1) % len(points)] if loop or i + 1 < len(points) else p
        t = (Vector(end) - Vector(start)).normalized()
        a = t.cross(Vector((0, 1, 0)) if abs(t.y) < 0.86 else Vector((0, 0, 1))).normalized()
        b = t.cross(a)
        rows.append(
            [Vector(p) + radii[i] * (cos(tau * j / sides) * a + sin(tau * j / sides) * b) for j in range(sides)]
        )
    return skin(name, rows, [mat], loop=loop, smooth=True)


def cobble(name, p, d, material="ashlar", roundness=0.20, variation=rng):
    """Octagonal broken corners, pitched shoulder and irregular but level bed."""
    x, y, z = p
    w, h, l = d
    outline = [(-1, -0.68), (-0.65, -1), (0.72, -1), (1, -0.70), (1, 0.59), (0.72, 1), (-0.59, 1), (-1, 0.70)]
    shape = [(a * variation.uniform(0.94, 1.01), b * variation.uniform(0.95, 1.02)) for a, b in outline]
    sections = [
        [
            (x + a * w * 0.5 * s, y + h * level + variation.uniform(-0.025, 0.025) * h, z + b * l * 0.5 * s)
            for a, b in shape
        ]
        for level, s in [(-0.5, 0.94), (-0.36, 1), (0.32, 1), (0.5, 1 - roundness)]
    ]
    if material not in ("ashlar", "honey stone", "wet stone"):
        return skin(name, sections, [material])

    # Dressed limestone loses its sharp arris. Each bevel follows an arc
    # with an extra ring at its shoulder, while the stone's bed stays level.
    def between(first, second, lateral, vertical):
        return [
            (a[0] + lateral * (b[0] - a[0]), a[1] + vertical * (b[1] - a[1]), a[2] + lateral * (b[2] - a[2]))
            for a, b in zip(first, second)
        ]

    lower, foot, shoulder, crown = sections
    rings = [lower, between(lower, foot, 0.73, 0.30), foot, shoulder, between(shoulder, crown, 0.26, 0.72), crown]
    rounded = []
    for ring in rings:
        corners = []
        for index, point in enumerate(ring):
            for neighbour in (ring[index - 1], ring[(index + 1) % len(ring)]):
                corners.append(tuple(0.88 * p + 0.12 * q for p, q in zip(point, neighbour)))
        rounded.append(corners)
    return skin(name, rounded, [material], smooth=True)


def leaf_sheet(name, rows, material):
    blade = skin(name, rows, [material], smooth=True)
    # Smooth within each leaf face. The rim is a crease: averaging normals
    # across it makes an opaque blade shade as if it rolled into its underside.
    for edge in blade.data.edges:
        first, second = edge.vertices
        if first % 4 == second % 4 and first % 4 in (0, 2):
            edge.use_edge_sharp = True
    return blade


def leaf(name, base, az, reach, lift, width, material, arch=0.035, ruffle=0.10, thickness=0.22):
    """Solid folded leaf, narrowed at the stem and tip; serration is in its silhouette."""
    side = Vector((-sin(az), 0, cos(az)))
    fwd = Vector((cos(az), 0, sin(az)))
    up = Vector((0, 1, 0))
    rows = []
    for i in range(9):
        t = i / 8
        mid = Vector(base) + fwd * reach * t + up * (lift * t + arch * sin(pi * t))
        w = width * (0.035 + 0.965 * sin(pi * t) ** 0.77) * (1 + ruffle * sin(7 * pi * t))
        ridge = w * 0.28
        rows.append(
            [
                mid - side * w - up * ridge,
                mid + up * 0.004,
                mid + side * w - up * ridge,
                mid - up * max(0.004, w * thickness),
            ]
        )
    return leaf_sheet(name, rows, material)


def bulb(name, p, r, material, lobes=0):
    rows = []
    for lat in [-1.53, -1.12, -0.70, -0.29, 0.10, 0.48, 0.88, 1.25, 1.53]:
        row = []
        for j in range(36 if lobes else 16):
            a = tau * j / (36 if lobes else 16)
            band = 1 + 0.10 * cos(lobes * a) if lobes else 1 + 0.045 * cos(3 * a + lat)
            row.append(
                (
                    p[0] + r[0] * cos(lat) * cos(a) * band,
                    p[1] + r[1] * sin(lat) * (1 - 0.11 * cos(lat) ** 3),
                    p[2] + r[2] * cos(lat) * sin(a) * band,
                )
            )
        rows.append(row)
    return skin(name, rows, [material], smooth=True)


def asset(slug, title, cell, parts, surface):
    key = "garden-" + slug
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.export_scene.gltf(
        filepath=str(OUT / (key + ".glb")), use_selection=True, export_format="GLB", export_yup=True
    )
    collection = bpy.data.collections.new(title)
    collection.use_fake_user = True
    for o in parts:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        collection.objects.link(o)
    assets[key] = (
        collection,
        surface,
        dict(id=key, name=title, mesh=key + ".glb", volume=key + ".fvx.gz", cellSize=cell, bandCells=2),
    )
    return key


def place(key, p, yaw=0, levels=(1, 2, 3), role="scenery"):
    instances.append(
        dict(asset=key, position=list(p), yaw=yaw, levels=list(levels), surface=assets[key][1], role=role)
    )


def place_ground_cover(key, position, yaw, radius):
    # The third level has a filled spring pond. Omit dry verge plants and
    # stones whose footprints would project into the water or cover its bank.
    x, _, z = position
    levels = []
    for level in GAME["levels"]:
        pond = level["markers"].get("water")
        # In the overflow levels, ground cover is rooted on the uncut soil
        # grade. Leave any partly dug bed or ditch underneath it unobstructed.
        if not pond and abs(x) < 2 and abs(z) < 1 and grade(x) - terrain_height(level, x, z) > 0.04:
            continue
        if (
            pond
            and pond["min"][0] - radius < x < pond["max"][0] + radius
            and pond["min"][2] - radius < z < pond["max"][2] + radius
        ):
            continue
        levels.append(level["number"])
    if levels:
        place(key, position, yaw, levels)


def terrain_height(level, x, z):
    h = 0
    for op in level["terrain"]:
        low, high = op["min"], op["max"]
        if low[0] <= x < high[0] and low[2] <= z < high[2]:
            if op["op"] == "fill":
                h = max(h, high[1])
            elif op["op"] == "clear" and low[1] < h <= high[1] + 1e-8:
                h = low[1]
            elif op["op"] != "clear":
                raise ValueError(op["op"])
    return h


def grade(x):
    return 0.90 if x < -0.8 else 0.55 if x < 0.60 else 0.25 if x < 1.55 else 0.05


def field(name, xs, zs, height, material, opening=None):
    """A single watertight heightfield, optionally with a rectangular opening.
    Adjacent cells share top vertices. Only exposed edges get a side face."""
    points = []
    vertices = {}

    def vertex(ix, iz):
        key = (ix, iz)
        if key not in vertices:
            vertices[key] = len(points)
            points.append((xs[ix], height(xs[ix], zs[iz]), zs[iz]))
        return vertices[key]

    faces, ids, edges = [], [], {}
    for iz, z in enumerate(zs[:-1]):
        for ix, x in enumerate(xs[:-1]):
            mx, mz = (x + xs[ix + 1]) / 2, (z + zs[iz + 1]) / 2
            if opening and abs(mx) < opening[0] and abs(mz) < opening[1]:
                continue
            quad = (vertex(ix, iz), vertex(ix, iz + 1), vertex(ix + 1, iz + 1), vertex(ix + 1, iz))
            faces.append(quad)
            ids.append(material(mx, mz, [points[k][1] for k in quad]))
            for a, b in zip(quad, quad[1:] + quad[:1]):
                if (b, a) in edges:
                    del edges[(b, a)]
                else:
                    edges[(a, b)] = True
    n = len(points)
    points.extend((x, min(-0.094, y - 0.055), z) for x, y, z in list(points))
    floor = [tuple(k + n for k in reversed(face)) for face in faces]
    sides = [(a, b, b + n, a + n) for a, b in edges]
    faces.extend(floor + sides)
    ids.extend([2] * (len(floor) + len(sides)))
    return mesh(name, points, faces, ["loam", "sod", "silt", "ashlar", "stream gravel"], ids)


def soil_marks(x, z, period_x, period_z, seed, density):
    """A field of offset, broken elliptical clods or fragments in garden metres."""
    u = x / period_x + 0.22 * np.sin(3.1 * z + x)
    v = z / period_z + 0.30 * np.sin(4.3 * x - z)
    ix, iz = np.floor(u).astype(int), np.floor(v).astype(int)
    forms = np.random.default_rng(seed).uniform(size=(4096, 5))
    jx, jz, stretch, prominence, occupied = forms[(ix * 67 + iz * 103) % len(forms)].transpose(2, 0, 1)
    dx = u - ix - (0.27 + 0.46 * jx)
    dz = v - iz - (0.27 + 0.46 * jz)
    distance = (dx / (0.13 + 0.12 * stretch)) ** 2 + ((dz + 0.26 * dx) / (0.09 + 0.11 * prominence)) ** 2
    return np.clip((1 - distance) * 1.4, 0, 1) * (0.48 + 0.52 * prominence) * (occupied < density)


def colour_earth(obj, level):
    """One metre-registered soil atlas. Warm paths fade into the deeper, recently
    worked soil of the beds. Pigment belongs to the original terrain triangles."""
    size = 768
    zz, xx = np.mgrid[0:size, 0:size]
    x = (xx + 0.5) * 11 / size - 6
    z = 4 - (zz + 0.5) * 9.5 / size
    rng_texture = np.random.default_rng(879)
    freq = np.fft.fftfreq(size) * size
    raw = np.fft.fft2(rng_texture.normal(size=(size, size)))

    def noise(band):
        a = np.fft.ifft2(raw * np.exp(-(freq[None, :] ** 2 + freq[:, None] ** 2) / band**2)).real
        return np.tanh(a / a.std() * 0.87)

    clumps, broad, grit = noise(10), noise(35), noise(128)
    clods = soil_marks(x, z, 0.28, 0.21, 275, 0.87)
    chips = soil_marks(x + 0.18 * z, z - 0.12 * x, 0.19, 0.12, 8947, 0.57)
    clod_banks = soil_marks(x - 0.013, z + 0.018, 0.28, 0.21, 275, 0.87)
    grass_strokes = soil_marks(0.83 * x + 0.56 * z, -0.56 * x + 0.83 * z, 0.39, 0.145, 416, 0.91)
    earth = np.zeros((size, size, 3)) + [177, 116, 73]
    # Buff clay shows through on the worn path. Lusher ground follows the
    # stone margins, while more broken patches creep between the planted beds.
    path = np.exp(-(((z - (0.38 + 0.17 * np.cos(x * 2.4)) + 0.062 * broad) / 0.32) ** 4))
    earth += path[:, :, None] * [25, 18, 11]
    cultivated = 0.60 * np.exp(-(((x + 1.22) / 0.68) ** 4 + ((z + 0.51) / 0.34) ** 4))
    cultivated = np.maximum(cultivated, 0.89 * np.exp(-(((x - 0.09) / 0.51) ** 4 + ((z + 0.49) / 0.31) ** 4)))
    for bed in level["markers"].get("beds", []):
        midx = (bed["min"][0] + bed["max"][0]) / 2
        midz = (bed["min"][2] + bed["max"][2]) / 2
        bedshape = np.exp(-(((x - midx) / 0.36) ** 4 + ((z - midz) / 0.33) ** 4))
        cultivated = np.maximum(cultivated, np.exp(-(((x - midx) / 0.53) ** 4 + ((z - midz) / 0.48) ** 4)))
        earth += bedshape[:, :, None] * [-29, -23, -12]
    edge = np.minimum.reduce([abs(x - a) for a in (-0.8, 0.60, 1.55)])
    margin = np.exp(-((edge / 0.25) ** 2))
    fringe = np.clip((abs(z + 0.06) - 0.46) * 1.5, 0, 1)
    patch = 0.42 * margin + 0.29 * fringe + 0.28 * clumps + 0.19 * broad + 0.09 * grit
    turf = np.clip((patch - 0.40) * 3.4, 0, 0.85) * (1 - 0.85 * path)
    # The wide strip between the bean canes and the planted shelf is hoed
    # earth. Keep its wavy margins and let turf grow back at the actual roots.
    centre = -1.40 - 0.255 * x + 0.068 * np.sin(4.1 * x + 0.4)
    width = 0.29 + 0.065 * np.cos(3.3 * x - 0.9)
    rear_bed = np.exp(-(((z - centre + 0.035 * broad) / width) ** 4))
    rear_bed *= np.clip((x + 0.70) / 0.25, 0, 1) * np.clip((2.64 - x) / 0.38, 0, 1)
    turf *= 1 - 0.97 * rear_bed
    cultivated = np.maximum(cultivated, 0.82 * rear_bed)
    earth += rear_bed[:, :, None] * [-9, -8, -5]
    for i, (cx, cz) in enumerate(TUSSOCK_CENTRES):
        radius = np.hypot((x - cx) / (0.23 + 0.08 * sin(i * 2.7)), (z - cz) / (0.19 + 0.045 * cos(i)))
        skirt = np.clip((1.13 - radius + 0.21 * broad + 0.10 * grit) * 1.55, 0, 1)
        turf = np.maximum(turf, 0.90 * skirt)
    for i, (cx, cz) in enumerate([(-0.83, -1.11), (-0.33, -1.49), (0.24, -1.83), (0.71, -2.02)]):
        radius = np.hypot((x - cx) / (0.19 + 0.02 * cos(i)), (z - cz) / 0.15)
        turf = np.maximum(turf, 0.67 * np.clip((1.14 - radius + 0.26 * broad) * 1.28, 0, 1))
    grass = np.array([126, 140, 64]) + clumps[:, :, None] * [20, 15, 6]
    grass += (17 * chips - 11 * clods)[:, :, None]
    grass += grass_strokes[:, :, None] * [32, 30, 11]
    earth = earth * (1 - turf[:, :, None]) + grass * turf[:, :, None]
    # A narrow worked border follows the curved garden shelf beyond the game beds.
    shelf_centre = -1.41 + 0.095 * np.sin(3.6 * x - 3.2)
    shelf = np.exp(-(((z - shelf_centre + 0.024 * broad) / 0.12) ** 4))
    shelf *= np.clip((x - 0.85) / 0.44, 0, 1) * np.clip((2.65 - x) / 0.40, 0, 1)
    earth += shelf[:, :, None] * [-28, -24, -15]
    cultivated = np.maximum(cultivated, shelf)
    # Broken hoe marks catch sunlight on the worked earth. The path keeps its
    # smoother, packed finish and its lighter mineral chips.
    worked = cultivated * (1 - 0.78 * turf) * (0.74 + 0.26 * broad)
    groove = (
        0.5 + 0.5 * np.cos(tau * (z + 0.16 * x + 0.041 * np.sin(7 * x + z) + 0.017 * broad) / 0.17)
    ) ** 3 * worked
    earth += groove[:, :, None] * [-31, -24, -16]
    loose = (0.65 + 0.62 * worked - 0.35 * path) * (1 - 0.66 * turf)
    earth += (clods * loose)[:, :, None] * [36, 23, 12]
    earth -= (np.maximum(0, clod_banks - 0.58 * clods) * loose)[:, :, None] * [36, 27, 18]
    earth += chips[:, :, None] * (0.32 + 0.60 * path)[:, :, None] * [33, 29, 20]
    # Feather a dark, slightly glossier rim into every authored channel and bed;
    # its rectangular core continues to follow the exact exposed gameplay soil.
    wet = np.zeros_like(x)
    for operation in level.get("terrain", []):
        if operation["op"] != "clear":
            continue
        lo, hi = operation["min"], operation["max"]
        distance = np.maximum.reduce([lo[0] - x, x - hi[0], lo[2] - z, z - hi[2]])
        wet = np.maximum(wet, np.clip((0.080 + 0.027 * broad - distance) / 0.105, 0, 1))
    damp_soil = np.array([116, 86, 61]) + (3 * broad + 2 * clumps + 14 * clods)[:, :, None]
    earth = earth * (1 - 0.80 * wet[:, :, None]) + damp_soil * 0.80 * wet[:, :, None]
    # Silty gravel stays in the incised stream and blends to earth on its banks.
    stream = (
        np.clip((x - 1.50) / 0.09, 0, 1) * np.clip((2.20 - x) / 0.17, 0, 1) * np.clip((1.50 - abs(z)) / 0.46, 0, 1)
    )
    damp_gravel = np.array([115, 98, 78]) + (clumps * 3 + broad * 3)[:, :, None]
    damp_gravel += chips[:, :, None] * [27, 28, 23]
    earth = earth * (1 - stream[:, :, None]) + damp_gravel * stream[:, :, None]
    rgb = np.clip((earth + (clumps * 2 + broad * 2 + grit * 0.5)[:, :, None]) / 255, 0, 1)
    mat = materials["loam"].copy()
    mat.name = "Earth and path " + str(level["number"])
    nodes = mat.node_tree.nodes
    bs = nodes["Principled BSDF"]

    def image_node(label, values, colour_space):
        node = nodes.new("ShaderNodeTexImage")
        im = bpy.data.images.new(mat.name + " " + label, size, size, alpha=False)
        im.colorspace_settings.name = colour_space
        rgba = np.ones((size, size, 4), dtype="float32")
        rgba[:, :, :3] = values
        im.pixels.foreach_set(rgba.ravel())
        im.pack()
        node.image = im
        return node

    links = mat.node_tree.links
    for input_name in ("Base Color", "Roughness"):
        nodes.remove(bs.inputs[input_name].links[0].from_node)
    links.new(image_node("pigment", rgb, "sRGB").outputs["Color"], bs.inputs["Base Color"])
    rough = np.clip(0.86 + 0.06 * worked + 0.018 * clods - 0.13 * path - 0.32 * wet - 0.21 * stream, 0.46, 0.98)
    links.new(image_node("dampness", rough[:, :, None], "Non-Color").outputs["Color"], bs.inputs["Roughness"])
    # Keep the normal map tied to discrete physical features. Broad colour
    # variation in all three material channels exaggerates ashy shadows.
    relief = 0.0051 * clods * loose + 0.0020 * chips - 0.0042 * groove
    relief += 0.0025 * grass_strokes * turf
    dy, dx = np.gradient(relief, 9.5 / size, 11 / size)
    normal = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    bump = nodes.new("ShaderNodeNormalMap")
    links.new(image_node("granular relief", 0.5 + normal * 0.5, "Non-Color").outputs["Color"], bump.inputs["Color"])
    links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    obj.data.materials[0] = mat
    uv = obj.data.uv_layers.active
    ground_vertices = set()
    for face in obj.data.polygons:
        if face.material_index == 2 and face.normal.z > 0.65:
            face.material_index = 0
        if face.material_index != 0:
            continue
        if face.normal.z > 0.65:
            ground_vertices.update(face.vertices)
        for loop in face.loop_indices:
            co = obj.data.vertices[obj.data.loops[loop].vertex_index].co
            uv.data[loop].uv = ((co.x + 6) / 11, (co.y + 4) / 9.5)
    # The longest relief wavelengths shape the actual closed earth mesh. The
    # full-resolution baked normals retain the finer clods and individual stems.
    surface_relief = np.clip(0.0009 * clumps - 0.0037 * groove + 0.0036 * clods, -0.0044, 0.0044)
    for index in ground_vertices:
        co = obj.data.vertices[index].co
        ix = min(size - 1, max(0, int((co.x + 6) / 11 * size)))
        iz = min(size - 1, max(0, int((co.y + 4) / 9.5 * size)))
        co.z += surface_relief[iz, ix]
    obj.data.update()


def terrace(level):
    def knots(axis, limit):
        edges = {v[axis] for op in level["terrain"] for v in (op["min"], op["max"])}
        return sorted(
            {round(v, 4) for v in np.arange(-limit, limit + 0.01, 0.10) if all(abs(v - e) > 0.025 for e in edges)}
            | {
                round(e + offset, 4)
                for e in edges
                for offset in (-0.021, -0.009, 0.009, 0.021)
                if -limit < e + offset < limit
            }
            | {-limit, limit}
            | {sign * (limit + d) for sign in [-1, 1] for d in [0.065, 0.14, 0.22, 0.28, 0.33, 0.40, 0.47, 0.54]}
        )

    def height(x, z):
        dist = max(abs(x) - 2, abs(z) - 1)
        ripple = 0.006 * sin(7 * x + 2 * z) + 0.003 * sin(17 * z - 3 * x)
        if dist <= 0:
            x, z = min(1.9999, max(-1.9999, x)), min(0.9999, max(-0.9999, z))
            h = terrain_height(level, x, z)
            # The lip and toe both ease over the last centimetre of earth.
            # Centres of the 5 cm gameplay cells retain the authored roof.
            neighbours = [
                terrain_height(level, min(1.9999, max(-1.9999, x + dx)), min(0.9999, max(-0.9999, z + dz)))
                for dx, dz in [(0.015, 0), (-0.015, 0), (0, 0.015), (0, -0.015)]
            ]
            shoulder = -0.011 if min(neighbours) < h - 0.04 else 0.009 if max(neighbours) > h + 0.04 else 0
            return h + ripple + shoulder
        # A fine sampled apron carries the same editable skin across the solver
        # boundary. Its outer rim turns gradually under the distant earth, in dry
        # garden ground, with a full coarse-brick-width overlap.
        bury = min(1, max(0, (dist - 0.31) / 0.20))
        return verge(x, z) + ripple * max(0, 1 - dist / 0.19) - 0.13 * bury * bury

    def color(x, z, h):
        if max(abs(z) - 1, abs(x) - 2) > 0.001:
            return 0
        if max(h) - min(h) > 0.06:
            # Only the transverse retaining walls have stonework. Exposed
            # sides of the incised drainage channels remain damp earth.
            return 3 if min(abs(x - e) for e in (-0.80, 0.60, 1.55)) < 0.014 else 2
        if sum(h) / 4 < grade(x) - 0.045:
            return 2
        return 0

    obj = field("Trowelled earth and recessed water beds", knots(0, 2), knots(2, 1), height, color)
    colour_earth(obj, level)
    parts = [obj, stream_shingle(height)]
    return asset(
        "terraces-" + str(level["number"]), "Irrigation earthworks " + str(level["number"]), 0.026, parts, "organic"
    )


def stream_shingle(height):
    """Small fluvial stones stand proud at the dry toe of the far stream bank."""
    variation = random.Random(491)
    verts, faces, ids = [], [], []
    sides = 12
    shoulder = [(0.82, -0.020), (0.98, -0.002), (1.0, 0.12), (0.93, 0.46), (0.73, 0.78), (0.43, 0.94), (0.12, 1.0)]
    for cz in [-1.17, -0.85, -0.38, 0.09, 0.82, 1.11]:
        for _ in range(6):
            z = cz + variation.uniform(-0.12, 0.12)
            x = 1.99 + variation.uniform(-0.13, 0.11)
            r = variation.uniform(0.031, 0.067)
            ry = r * variation.uniform(0.48, 0.86)
            relief = variation.uniform(0.010, 0.016) if x < 2 else variation.uniform(0.025, 0.041)
            material = variation.choice([0, 0, 1, 2])
            bottom = len(verts)
            angle = variation.uniform(0, tau)
            base = height(x, z)
            # A stone rooted on the elevated dry bank may still overhang the
            # solver bed. Keep its entire footprint under the contact tolerance.
            if x - r < 2 and abs(z) - r < 1:
                base = min(base, grade(x) + 0.016 - relief)
            for footprint, rise in shoulder:
                h = rise if rise < 0 else relief * rise
                for i in range(sides):
                    a = tau * i / sides
                    dx, dz = r * footprint * cos(a), ry * footprint * sin(a)
                    verts.append(
                        (x + dx * cos(angle) - dz * sin(angle), base + h, z + dx * sin(angle) + dz * cos(angle))
                    )
            faces.append(tuple(reversed(range(bottom, bottom + sides))))
            for row in range(len(shoulder) - 1):
                for i in range(sides):
                    a, b = bottom + row * sides + i, bottom + row * sides + (i + 1) % sides
                    faces.append((a, b, b + sides, a + sides))
            faces.append(tuple(range(len(verts) - sides, len(verts))))
            ids.extend([material] * (2 + (len(shoulder) - 1) * sides))
    return mesh(
        "Rounded shingle on stream bank", verts, faces, ["wet stone", "honey stone", "ashlar"], ids, smooth=True
    )


def verge(x, z):
    nearest = max(abs(z) - 1, abs(x) - 2, 0)
    shifted = x + max(0, min(1, nearest - 0.63)) * (0.20 * sin(2.1 * z) + 0.13 * sin(3 * x + z))
    h = grade(shifted) if x < 2 else 0.05 + min(0.28, max(0, x - 2) * 0.82)
    # Beyond the terraces the high verge carries the fence across the background.
    edge = max(0, min(1, (-z - 1.07) / 0.66))
    if x < -2:
        edge = max(edge, min(1, (-x - 2) / 0.6))
    edge = edge * edge * (3 - 2 * edge)
    # A hand-cut flower border gives the high orchard bank a soft, planted
    # shelf. Its influence begins beyond the solver and fades back into the hill.
    shelf_weight = min(1, max(0, (x - 0.82) / 0.42), max(0, (2.74 - x) / 0.49))
    foot = min(1, max(0, (-z - 1.08) / 0.26))
    curve = 0.095 * sin(3.6 * x - 3.2) * foot
    lower = min(1, max(0, (-z - 1.08 + curve) / 0.24))
    upper = min(1, max(0, (-z - 1.51 + curve) / 0.28))
    shelf = 0.37 * lower**2 * (3 - 2 * lower) + 0.63 * upper**2 * (3 - 2 * upper)
    edge += shelf_weight * (shelf - edge)
    h = h * (1 - edge) + (0.93 + 0.018 * cos(3 * x + z)) * edge
    return h + min(1, nearest * 2) * (0.039 * sin(3.6 * x + z) * cos(1.7 * z) + 0.025 * sin(8 * z + 3 * x))


def outside():
    # One outer ring avoids the four long square joins between distant patches.
    # Its inner slope is submerged under the fine apron, entirely beyond the dig area.
    def height(x, z):
        distance = max(abs(z) - 1, abs(x) - 2)
        bury = max(0, min(1, (0.33 - distance) / 0.15))
        return verge(x, z) - 0.15 * bury * bury

    def color(x, z, h):
        if z < -2.4 and sin(4.3 * x + 1.2 * z) + 0.56 * cos(7 * z - x) > 0.85:
            return 1
        return 0

    def axis(low, high, steps, boundaries):
        return sorted(
            {round(v, 4) for v in np.linspace(low, high, steps) if all(abs(v - b) > 0.02 for b in boundaries)}
            | set(boundaries)
        )

    xs = axis(-6, 5, 104, [-2.18, 2.18, -0.814, -0.786, 0.586, 0.614, 1.536, 1.564])
    zs = axis(-5.5, 4, 96, [-1.18, 1.18])
    ground = field("Continuous orchard earth", xs, zs, height, color, opening=(2.18, 1.18))
    colour_earth(ground, {"number": 0, "markers": {}})
    return asset("ground", "Beyond the kitchen garden", 0.067, [ground], "organic")


def moss_margin(level, edge, seed):
    """Closed moss pillows share the dressed-stone field and follow its cuts.
    The front folds down the existing riser. The upper face remains within
    2 cm of the playable soil grade even at its thickest point.
    """
    rr = random.Random(seed)
    parts = []

    def grade_at(z):
        return terrain_height(level, edge - 0.034, min(0.999, max(-0.999, z)))

    # Never bridge a hole, ditch or change of grade with a single blanket.
    limits = sorted(
        {-1.49, 1.49}
        | {
            p[2]
            for op in level["terrain"]
            for p in (op["min"], op["max"])
            if -1.49 < p[2] < 1.49 and op["min"][0] <= edge - 0.034 < op["max"][0]
        }
    )
    spans = []
    for left, right in zip(limits, limits[1:]):
        h = grade_at((left + right) / 2)
        if spans and abs(spans[-1][2] - h) < 0.001:
            spans[-1] = (spans[-1][0], right, h)
        else:
            spans.append((left, right, h))
    for start, end, h in spans:
        if h < grade(edge - 0.034) - 0.035:
            continue
        z = start + 0.008
        while z < end - 0.065:
            length = min(rr.uniform(0.31, 0.78), end - z - 0.002)
            if length < 0.065:
                break
            phase = rr.uniform(0, tau)
            width = rr.uniform(0.16, 0.295)
            lip_positions = [rr.uniform(0.08, 0.92) for _ in range(3)]
            rows = []
            count = max(8, math.ceil(length / 0.022))
            for i in range(count + 1):
                t = i / count
                zz = z + t * length
                # Rounded ends and irregular lobes make a living edge crossing brick joints.
                taper = 0.18 + 0.82 * min(1, (sin(pi * t) / 0.36) ** 0.62)
                w = width * taper * (0.88 + 0.11 * cos(zz * 14 + phase) + 0.09 * sin(zz * 38 - phase))
                # Clip the back to the last point at this flat height, e.g. the wheel pit.
                for distance in np.arange(0.035, w, 0.014):
                    if abs(terrain_height(level, edge - distance, min(0.999, max(-0.999, zz))) - h) > 0.025:
                        w = max(0.032, distance - 0.010)
                        break
                hangs = taper * (
                    0.022
                    + 0.019 * (0.5 + 0.5 * sin(19 * zz + phase))
                    + sum(0.030 * math.exp(-(((t - peak) / 0.060) ** 2)) for peak in lip_positions)
                )
                dome = 0.0135 + 0.0017 * sin(12 * zz + phase)
                # Cross sections travel from the sunk back edge over the crown and down the face.
                rows.append(
                    [
                        (edge - w, h - 0.015, zz),
                        (edge - 0.93 * w, h + 0.005, zz),
                        (edge - 0.72 * w, h + dome * 0.87, zz),
                        (edge - 0.43 * w, h + dome, zz),
                        (edge - 0.14 * w, h + dome * 0.91, zz),
                        (edge + 0.009, h + 0.0095, zz),
                        (edge + 0.017, h - 0.003, zz),
                        (edge + 0.023, h - hangs * 0.49, zz),
                        (edge + 0.021, h - hangs * 0.88, zz),
                        (edge + 0.015, h - hangs, zz),
                        (edge - 0.018, h - hangs + 0.01, zz),
                        (edge - 0.033, h - 0.032, zz),
                    ]
                )

            def patch(i, j):
                if j >= 8:
                    return 2
                if j >= 6:
                    return 0
                return 1 if sin(i * 0.16 + phase) + 0.35 * cos(i * 0.21 - j * 0.46 + phase) > 0.44 else 0

            cushion = skin(
                "Moss over the terrace lip", rows, ["velvet turf", "sunlit turf", "moss shadow"], patch, smooth=True
            )
            cushion.data.set_sharp_from_angle(angle=math.radians(48))
            parts.append(cushion)
            z += length + rr.uniform(0.018, 0.090)
    return parts


def ground_leaf(x, h, z, angle, length):
    rows = []
    side = Vector((-sin(angle), 0, cos(angle)))
    along = Vector((cos(angle), 0, sin(angle)))
    base = Vector((x, h, z))
    up = Vector((0, 1, 0))
    for i in range(9):
        t = i / 8
        width = length * (0.025 + 0.265 * sin(pi * t) ** 0.83) * (1 + 0.13 * cos(5 * pi * t))
        mid = base + along * t * length + up * (0.012 + 0.006 * sin(pi * t) - 0.004 * t)
        rows.append(
            [mid - width * side - up * 0.011, mid + up * 0.002, mid + width * side - up * 0.011, mid - up * 0.030]
        )
    return skin(
        "Windfallen copper beech leaf", rows, ["fallen copper", "fallen gold"], lambda i, j: 1 if j == 1 else 0
    )


def wall_level(level):
    parts = []
    for edge in (-0.80, 0.60, 1.55):
        # Break the stone courses at both sides of every actual step, including
        # the 15 cm sluice. A block chosen by midpoint alone could span the slot.
        boundaries = sorted(
            {1.58}
            | {
                v[2]
                for op in level["terrain"]
                for v in (op["min"], op["max"])
                if any(op["min"][0] <= edge + d < op["max"][0] for d in (-0.025, 0.025))
            }
        )
        for course in range(2):
            z = -1.58
            while z < 1.58 - 1e-6:
                available = next(bound for bound in boundaries if bound > z + 0.000001) - z
                length = min(available, rng.uniform(0.145, 0.28))
                if available - length < 0.065:
                    length = available
                mid = z + length / 2
                # At the old ditch or at the millpond the masonry follows the cut.
                top = terrain_height(level, edge - 0.025, min(0.999, max(-0.999, mid)))
                foot = terrain_height(level, edge + 0.025, min(0.999, max(-0.999, mid)))
                if foot < top:
                    tier = (top - foot) / 2
                    base = foot + tier * course
                    parts.append(
                        cobble(
                            "Split tufa facing",
                            (edge - 0.033, base + tier * 0.50, mid),
                            (0.099, tier * 0.965, length * 0.987),
                            rng.choice(["ashlar", "honey stone", "wet stone"]),
                        )
                    )
                z += length
        parts.extend(moss_margin(level, edge, 3421 + round((edge + 2) * 100)))
    # Fallen leaves rest on the soil. Their folded backs sink into the same
    # editable field used for the earth, so a local dig removes them together.
    for x, z, az, size in [
        (-1.14, 0.37, -0.63, 0.094),
        (-0.99, 0.52, 0.81, 0.079),
        (-0.37, 0.36, 0.26, 0.085),
        (0.22, -0.33, 0.61, 0.091),
        (0.39, 0.33, 2.6, 0.082),
        (0.85, -0.84, -0.42, 0.089),
        (1.17, 0.64, -1.04, 0.082),
    ]:
        h = terrain_height(level, x, z)
        if abs(h - grade(x)) < 0.01:
            parts.append(ground_leaf(x, h, z, az, size))
    if level["number"] < 3:
        # Both spring basins have rounded dressed-stone corners and an opening to the overflow ditch.
        for axis in [0, 1]:
            for side in [-1, 1]:
                for j in range(4):
                    offset = (j - 1.5) * 0.113
                    x = -1.60 + (side * 0.202 if axis == 0 else offset)
                    z = offset if axis == 0 else side * 0.202
                    if terrain_height(level, x, z) < 0.98:
                        continue
                    dims = (0.097, 0.103, 0.109) if axis == 0 else (0.109, 0.103, 0.097)
                    parts.append(
                        cobble("Spring coping", (x, 0.954, z), dims, rng.choice(["ashlar", "honey stone"]))
                    )
    return asset("masonry-" + str(level["number"]), "Garden masonry " + str(level["number"]), 0.018, parts, "stone")


def plants():
    parts = []
    for layer, (count, rise, spread, width) in enumerate(
        [(9, 0.087, 0.194, 0.077), (7, 0.161, 0.125, 0.080), (5, 0.184, 0.072, 0.069)]
    ):
        for j in range(count):
            a = tau * j / count + layer * 1.56
            side = Vector((-sin(a), 0, cos(a)))
            outward = Vector((cos(a), 0, sin(a)))
            up = Vector((0, 1, 0))
            rows = []
            for k in range(11):
                t = k / 10
                w = width * (0.025 + 0.975 * sin(pi * t**1.60) ** 0.52) * (1 + 0.065 * cos(8 * pi * t + j * 0.6))
                r = spread * (sin(t * pi * 0.56) ** 1.35) - layer * 0.015 * t**3
                mid = outward * r + up * (0.013 + rise * (1 - cos(t * pi * 0.58)) / 0.99)
                curl = up * (0.22 * w + 0.15 * w * t)
                # Give the steep heart leaves thickness perpendicular to their blades.
                # A vertical-only underside vanishes as the leaf turns upright.
                angle = t * pi * 0.56
                dr = spread * 1.35 * max(sin(angle), 1e-6) ** 0.35 * cos(angle) * pi * 0.56 - layer * 0.045 * t**2
                dh = rise * sin(t * pi * 0.58) * pi * 0.58 / 0.99
                back = (outward * dh - up * dr).normalized() * (0.009 + 0.005 * t)
                mid -= back * 0.37
                rows.append(
                    [
                        mid - side * w + curl,
                        mid + up * 0.002,
                        mid + side * w + curl,
                        mid + side * (0.92 * w) + curl + back * 0.82,
                        mid + back * 1.24,
                        mid - side * (0.92 * w) + curl + back * 0.82,
                    ]
                )
            wrapper = skin("Ruffled cabbage wrapper leaf", rows, [["jade", "sage", "lavender"][layer]], smooth=True)
            for edge in wrapper.data.edges:
                first, second = edge.vertices
                if first % 6 == second % 6 and first % 6 in (0, 2, 3, 5):
                    edge.use_edge_sharp = True
            parts.append(wrapper)
    parts.append(bulb("Cabbage heart", (0, 0.103, 0), (0.046, 0.049, 0.043), "lavender"))
    cabbage = asset("cabbage", "January King cabbage", 0.0065, parts, "foliage")
    parts = []
    for p, r, finish in [
        ((-0.063, 0.091, 0.045), 0.111, "squash"),
        ((0.081, 0.073, -0.071), 0.084, "squash gold"),
    ]:
        parts.append(bulb("Ribbed winter squash", p, (r, r * 0.87, r * 0.94), finish, 9))
        x, y, z = p
        parts.append(
            tube(
                "Cork stem",
                [(x, y + r * 0.80, z), (x + 0.005, y + r * 0.99, z), (x + 0.018, y + r * 1.06, z - 0.003)],
                [0.012, 0.008, 0.005],
                "hazel",
            )
        )
    for j in range(8):
        a = j * tau / 8 + 0.2
        parts.append(
            leaf(
                "Trailing squash vine",
                (0.027, 0.031, 0.025),
                a,
                rng.uniform(0.12, 0.19),
                rng.uniform(0.038, 0.076),
                0.047,
                "pea",
                arch=0.029,
                ruffle=0.16,
            )
        )
    pumpkin = asset("squash", "Winter squash and trailing vine", 0.0075, parts, "foliage")
    parts = []
    grass_variation = random.Random(5483)
    for j in range(20):
        a = tau * (j * 0.61803 % 1)
        blade = leaf(
            "Folded grass blade",
            (0.032 * cos(a), 0, 0.028 * sin(a)),
            a + 0.14 * sin(a - 0.35),
            rng.uniform(0.085, 0.154),
            rng.uniform(0.080, 0.19),
            rng.uniform(0.021, 0.032),
            rng.choice(["pea", "young leaf", "moss"]),
            arch=0.046 + 0.014 * cos(a),
            thickness=0.85,
        )
        # The shaded fold, pale central rib and occasional straw tip remain
        # part of the closed blade, including when the player cuts a tussock.
        blade.data.materials.append(materials["grass rib"])
        blade.data.materials.append(materials["grass straw"])
        for polygon in blade.data.polygons:
            if polygon.index < 32:
                segment, side = divmod(polygon.index, 4)
                if segment >= 6 and j % 5 == 1:
                    polygon.material_index = 2
                elif segment >= 2 and side == 0 and j % 3 != 0:
                    polygon.material_index = 1
        parts.append(blade)
    # Two unequal fans break the radial outline and leave pockets of visible
    # earth between the larger arching blades.
    for cx, cz, count, heading in [(0.097, 0.023, 7, 0.55), (-0.068, -0.045, 5, 2.87)]:
        for j in range(count):
            a = heading + grass_variation.uniform(-1.28, 1.28)
            parts.append(
                leaf(
                    "Fine meadow blade",
                    (cx, -0.004, cz),
                    a,
                    grass_variation.uniform(0.048, 0.097),
                    grass_variation.uniform(0.047, 0.113),
                    grass_variation.uniform(0.011, 0.016),
                    "grass straw" if j == 2 else "grass rib" if j % 3 == 0 else "pea",
                    arch=0.026,
                    thickness=0.85,
                )
            )
    grass = asset("tuft", "Yorkshire fog grass tussock", 0.006, parts, "foliage")
    parts = []
    for j in range(5):
        a = tau * j / 5
        base = (0.17 * cos(a), 0, 0.17 * sin(a))
        end = (-0.034 * cos(a), 0.78, -0.034 * sin(a))
        parts.append(
            tube(
                "Hazel bean cane",
                [base, (0.086 * cos(a), 0.29, 0.085 * sin(a)), end],
                [0.014, 0.012, 0.008],
                rng.choice(["hazel", "peeled hazel"]),
            )
        )
        for k in range(6):
            t = 0.09 + 0.115 * k
            x, z = (0.17 - 0.2 * t) * cos(a), (0.17 - 0.2 * t) * sin(a)
            parts.append(
                leaf(
                    "Runner-bean heart leaf",
                    (x, t * 0.79, z),
                    a + 0.55 * (-1) ** k,
                    0.138 * (1 - 0.44 * t),
                    -0.057,
                    0.073 * (1 - 0.42 * t),
                    "pea" if k % 2 else "young leaf",
                    arch=0.018,
                    thickness=0.84,
                )
            )
            if k in (2, 3, 4) and j % 2 == 0:
                parts.append(
                    bulb(
                        "Scarlet runner flowers",
                        (x + 0.014, t * 0.79 - 0.032, z + 0.012),
                        (0.014, 0.032, 0.014),
                        "pod",
                    )
                )
    for j in range(3):
        pts = [(0.033 * cos(tau * k / 14), 0.62 + j * 0.014, 0.033 * sin(tau * k / 14)) for k in range(14)]
        parts.append(tube("Twine lashing", pts, [0.006] * 14, "cord", loop=True))
    trellis = asset("runner-beans", "Tied hazel bean pyramid", 0.009, parts, "foliage")
    parts = []
    for stem in range(3):
        a = 1.1 + 2.1 * stem
        h = 0.72 + 0.17 * (stem % 2)
        parts.append(
            tube(
                "Hollyhock stalk",
                [
                    (0.04 * cos(a), 0, 0.04 * sin(a)),
                    (0.065 * cos(a), h * 0.55, 0.065 * sin(a)),
                    (0.10 * cos(a), h, 0.10 * sin(a)),
                ],
                [0.012, 0.009, 0.005],
                "pea",
            )
        )
        for j in range(5):
            t = 0.12 + 0.115 * j
            parts.append(
                leaf(
                    "Hollyhock leaf",
                    (0.055 * cos(a), t * h, 0.055 * sin(a)),
                    a + j * 2.1,
                    0.125 * (1 - t),
                    -0.044,
                    0.054 * (1 - t * 0.66),
                    "pea",
                    arch=0.04,
                    thickness=0.78,
                )
            )
        for j in range(5):
            theta = a + j * 2.19
            p = Vector((0.085 * cos(a), h * (0.46 + 0.10 * j), 0.085 * sin(a))) + 0.027 * Vector(
                (cos(theta), 0, sin(theta))
            )
            radius = 0.052 * (1 - 0.08 * j)
            forward = Vector((cos(theta), 0.35, sin(theta))).normalized()
            side = forward.cross(Vector((0, 1, 0))).normalized()
            up = side.cross(forward).normalized()
            for k in range(5):
                ang = tau * k / 5
                radial = cos(ang) * side + sin(ang) * up
                tangent = -sin(ang) * side + cos(ang) * up
                rows = []
                for t in (0.025, 0.26, 0.53, 0.81, 0.995):
                    c = p + radius * 1.6 * t * radial + forward * radius * (0.40 * t * t - 0.29)
                    w = radius * 0.75 * (0.06 + 0.94 * sin(pi * t**1.36) ** 0.50)
                    rows.append(
                        [
                            c - tangent * w + forward * w * 0.23,
                            c + forward * 0.002,
                            c + tangent * w + forward * w * 0.23,
                            c - forward * max(0.006, w * 0.59),
                        ]
                    )
                parts.append(skin("Hollyhock silk petal", rows, ["rose" if stem % 2 else "flower"], smooth=True))
            parts.append(bulb("Golden anthers", p + forward * 0.019, (0.012, 0.012, 0.012), "pollen"))
    flower = asset("hollyhock", "Double rose hollyhocks", 0.010, parts, "foliage")
    return cabbage, pumpkin, grass, trellis, flower


def hedge():
    parts = []
    for j in range(5):
        x = j * 0.25 - 0.5
        parts.append(
            tube(
                "Stake, split at the top",
                [(x, -0.05, 0), (x + 0.012, 0.28, 0), (x + 0.018, 0.54, 0.007)],
                [0.030, 0.025, 0.022],
                "peeled hazel",
            )
        )
    for i in range(8):
        points = []
        for k in range(25):
            x = k / 24 - 0.5
            z = 0.029 * cos(k * pi / 6 + i * pi)
            points.append((x, 0.057 + i * 0.057 + 0.009 * sin(6 * x + 1.7 * i), z))
        parts.append(
            tube(
                "Woven willow rod",
                points,
                [0.017 - 0.003 * k / 24 for k in range(25)],
                "hazel" if i % 3 else "peeled hazel",
            )
        )
    fence = asset("wattle", "Interwoven willow hurdles", 0.013, parts, "wood")
    parts = []
    sections = []
    for height, radius in [(-0.55, 0.40), (-0.06, 0.60), (0.10, 0.65), (0.21, 0.56), (0.30, 0.37), (0.37, 0.075)]:
        sections.append(
            [
                (
                    radius * cos(a) * (1 + 0.09 * cos(5 * a) + 0.07 * sin(7 * a + 0.9)),
                    height + 0.026 * sin(5 * a + height * 8) + 0.013 * cos(9 * a),
                    radius * 0.92 * sin(a) * (1 + 0.10 * cos(5 * a) + 0.065 * sin(7 * a + 0.9)),
                )
                for a in [tau * k / 24 for k in range(24)]
            ]
        )
    parts.append(
        skin(
            "Privet main foliage",
            sections,
            ["thicket", "leaf shade"],
            lambda i, j: 1 if i > 3 and j % 3 else 0,
            smooth=True,
        )
    )
    for j in range(180):
        a = j * 2.399963
        r = 0.65 * ((j + 0.5) / 180) ** 0.5
        y = 0.14 + 0.32 * (1 - r / 0.74) ** 0.53 + rng.uniform(-0.012, 0.036)
        az = a + rng.uniform(-1, 1)
        reach = rng.uniform(0.15, 0.25)
        lift = rng.uniform(-0.13, 0.035)
        width = rng.uniform(0.075, 0.096)
        variation = rng.choice([-0.14, 0.0, 0.14])
        if j % 3 == 1:
            continue
        x, z = r * cos(a), r * sin(a)
        canopy = sin(5.2 * x + 0.8) + 0.62 * cos(7.5 * z) + variation
        parts.append(
            leaf(
                "Shingled privet leaves",
                (x, y, z),
                az,
                reach,
                lift,
                width,
                "hedge sage" if canopy > 0.72 else "hedge leaf",
                arch=0.025,
                thickness=0.94,
                ruffle=0.042,
            )
        )
    return fence, asset("hedge", "Mixed garden hedge", 0.035, parts, "foliage")


def wheel(marker):
    parts = []
    half_width = marker["width"] / 2
    side_center = half_width - 0.018
    radial_scale = marker["radius"] / 0.22
    for z in [-side_center, side_center]:
        sections = []
        for i in range(32):
            a = tau * i / 32
            sections.append(
                [
                    (r * cos(a), r * sin(a), z + offset)
                    for r, offset in [
                        (0.214, -0.013),
                        (0.218, -0.009),
                        (0.218, 0.009),
                        (0.212, 0.013),
                        (0.169, 0.013),
                        (0.166, 0.008),
                        (0.166, -0.008),
                        (0.171, -0.013),
                    ]
                ]
            )
        parts.append(
            skin(
                "Eight-sided rim in sections",
                sections,
                ["oak", "chestnut"],
                lambda i, j: 1 if i // 4 % 3 == 2 else 0,
                loop=True,
            )
        )
        for j in range(8):
            a = tau * j / 8
            parts.append(
                tube(
                    "Tapered oak spoke",
                    [(0.025 * cos(a), 0.025 * sin(a), z), (0.178 * cos(a), 0.178 * sin(a), z)],
                    [0.018, 0.012],
                    "chestnut",
                    8,
                )
            )
            parts.append(
                bulb(
                    "End grain peg",
                    (0.194 * cos(a), 0.194 * sin(a), z + (0.013 if z > 0 else -0.013)),
                    (0.008, 0.008, 0.004),
                    "cord",
                )
            )
    for j in range(10):
        a = j * tau / 10 + 0.02
        pts = []
        for z in [-half_width + 0.002, half_width - 0.002]:
            pts.append(
                [
                    (r * cos(a + da), r * sin(a + da), z)
                    for r, da in [(0.163, -0.073), (0.216, -0.060), (0.216, 0.060), (0.163, 0.073)]
                ]
            )
        parts.append(skin("Paddle board", pts, ["oak"]))
    parts.append(tube("Wheel nave", [(0, 0, -half_width), (0, 0, half_width)], [0.041, 0.041], "chestnut", 12))
    # The wheel axis is game Z, i.e. Blender Y. Bake its radial dimensions
    # into vertices so the sampled body needs only the marker transform.
    for part in parts:
        for v in part.data.vertices:
            v.co.x *= radial_scale
            v.co.z *= radial_scale
    return asset("waterwheel", "Oak toy waterwheel", 0.0055, parts, "wood")


# Half-beams and sheer heights at the six carved hull stations. The same
# exterior displaces the offline reference water and defines the game mesh.
BOAT_STATIONS = [
    (-0.16, 0.007, 0.045),
    (-0.125, 0.054, 0.043),
    (-0.066, 0.083, 0.040),
    (0.03, 0.091, 0.038),
    (0.117, 0.074, 0.040),
    (0.158, 0.056, 0.043),
]


def boat():
    rows = []
    for x, w, h in BOAT_STATIONS:
        rows.append(
            [
                (x, h, -w),
                (x, -0.011, -w * 0.82),
                (x, -0.05, -w * 0.32),
                (x, -0.05, w * 0.32),
                (x, -0.011, w * 0.82),
                (x, h, w),
                (x, h + 0.003, w - 0.005),
                (x, 0.004, w * 0.72),
                (x, -0.027, 0),
                (x, 0.004, -w * 0.72),
                (x, h + 0.003, -w + 0.005),
            ]
        )
    parts = [
        skin(
            "Carvel hull", rows, ["oxblood", "oak", "cream"], lambda i, j: 2 if j in (5, 10) else 1 if j > 5 else 0
        )
    ]
    for x, w in [(-0.068, 0.12), (0.056, 0.143)]:
        parts.append(cobble("Teak thwart", (x, 0.023, 0), (0.025, 0.012, w), "oak", 0.08))
    return asset("boat", "Painted garden skiff", 0.004, parts, "wood")


def apple_bough():
    parts = []
    branches = [
        (
            [
                (-0.95, 0.22, -0.08),
                (-0.64, 0.39, 0.01),
                (-0.22, 0.63, -0.06),
                (0.17, 0.83, 0.03),
                (0.56, 0.95, 0.11),
            ],
            [0.108, 0.092, 0.061, 0.036, 0.014],
        )
    ]
    for i in range(6):
        t = i / 6
        root = (-0.63 + t * 0.97, 0.40 + t * 0.49, -0.02 + t * 0.085)
        tip = (root[0] + 0.19, root[1] + (0.22 if i % 2 else 0.11), root[2] + (0.23 if i % 2 else -0.22))
        branches.append(([root, tip], [0.033, 0.012]))
    for points, radii in branches:
        parts.append(tube("Old apple wood", points, radii, "hazel", 10))
        if len(points) == 2:
            end = points[-1]
            for j in range(7):
                a = tau * j / 7 + rng.uniform(-0.2, 0.2)
                p = (end[0] - 0.055 * cos(a), end[1] - 0.023, end[2] - 0.055 * sin(a))
                parts.append(
                    leaf(
                        "Apple leaf",
                        p,
                        a,
                        rng.uniform(0.14, 0.21),
                        rng.uniform(-0.15, -0.035),
                        0.068,
                        rng.choice(["pea", "young leaf", "leaf shade"]),
                        arch=0.022,
                        thickness=0.48,
                    )
                )
    return asset("apple-bough", "Overhanging apple branch", 0.014, parts, "wood")


def border_plants():
    parts = []
    for i in range(19):
        a = i * 2.399963
        size = 0.7 + 0.4 * rng.random()
        parts.append(
            leaf(
                "Heart-shaped hosta foliage",
                (0.06 * cos(a), 0.015, 0.06 * sin(a)),
                a,
                size * 0.165,
                size * (0.139 if i % 3 else 0.083),
                size * 0.054,
                rng.choice(["leaf shade", "pea", "young leaf"]),
                arch=0.042,
                thickness=0.70,
            )
        )
    for j in range(3):
        x, z = (j - 1) * 0.074, 0.046 * sin(j)
        parts.append(
            tube(
                "Nodding campion stalk",
                [(x, 0, z), (x + 0.02, 0.18, z), (x + 0.04, 0.22, z), (x + 0.052, 0.20, z)],
                [0.006, 0.006, 0.005, 0.004],
                "pea",
            )
        )
        for k in range(5):
            a = tau * k / 5
            parts.append(
                bulb(
                    "Cream campion petals",
                    (x + 0.052 + 0.012 * cos(a), 0.192, z + 0.012 * sin(a)),
                    (0.014, 0.019, 0.012),
                    "cream",
                )
            )
    return asset("flower-border", "Hosta and nodding campion", 0.009, parts, "foliage")


def rock_garden():
    # Rounded moss cushions grow in bands down the shaded edge of each stone.
    parts = []
    rr = random.Random(191)
    for x, z, s in [(-0.087, 0.04, 0.81), (0.05, -0.015, 1.16)]:
        w, h, d = 0.24 * s, 0.10 * s, 0.17 * s
        outline = [
            (-0.95, -0.48),
            (-0.64, -0.94),
            (0.35, -1),
            (0.87, -0.73),
            (0.98, 0.09),
            (0.77, 0.83),
            (0.16, 0.996),
            (-0.60, 0.79),
            (-0.99, 0.42),
        ]
        sections = [
            [
                (x + rx * w * 0.5 * r, he * h + 0.005 * cos(k * 2.2), z + rz * d * 0.5 * r)
                for k, (rx, rz) in enumerate(outline)
            ]
            for r, he in [(0.85, -0.22), (0.98, 0.09), (1, 0.53), (0.82, 0.88), (0.36, 1)]
        ]
        parts.append(
            skin(
                "Weathered bank stone",
                sections,
                ["wet stone", "ashlar"],
                lambda i, j: 0 if i <= 1 or j in (0, 8) else 1,
            )
        )
        outline = [
            (cos(a) * (0.058 + 0.005 * cos(3 * a) + 0.003 * sin(8 * a)), sin(a) * (0.054 + 0.009 * sin(4 * a)))
            for a in [tau * k / 22 for k in range(22)]
        ]
        moss = [
            [
                (x + rx * s * r - 0.024, he * h - 0.006 * sin(k * 0.89), z + rz * s * r + 0.018)
                for k, (rx, rz) in enumerate(outline)
            ]
            for r, he in [(0.97, 0.77), (1, 0.91), (0.83, 1.02), (0.19, 1.07)]
        ]
        parts.append(skin("Velvet moss cap", moss, ["moss"], smooth=True))
    return asset("rockery", "Mossy garden rockery", 0.010, parts, "stone")


def assemble():
    palette()
    paint("velvet turf", (142, 153, 65), rough=0.97)
    paint("sunlit turf", (154, 162, 70), rough=0.97)
    paint("moss shadow", (126, 138, 64), rough=0.97)
    paint("hedge leaf", (99, 126, 63), rough=0.91)
    paint("hedge sage", (119, 141, 72), rough=0.91)
    paint("fallen copper", (195, 104, 43), rough=0.81)
    paint("fallen gold", (209, 125, 51), rough=0.84)
    paint("grass rib", (159, 169, 88), rough=0.82)
    paint("grass straw", (183, 164, 103), rough=0.87)
    grassland = outside()
    place(grassland, (0, 0, 0))
    cabbage, pumpkin, grass, trellis, flower = plants()
    fence, hedge_mass = hedge()
    wheel_level = next(level for level in GAME["levels"] if "wheel" in level["markers"])
    wheel_marker = wheel_level["markers"]["wheel"]
    wheel_key, boat_key = wheel(wheel_marker), boat()
    branch = apple_bough()
    place(branch, (-2.31, 0.70, 0.51), 0.60)
    place(branch, (-1.20, 1.04, 0.98), 0.92)
    border = border_plants()
    for x, z in [
        (-1.87, 0.77),
        (-1.96, 0.52),
        (-1.29, -0.27),
        (-1.81, -0.69),
        (-0.68, -0.96),
        (0.49, -0.91),
        (-0.06, 1.55),
        (0.07, 1.48),
        (0.13, 1.58),
        (1.54, -1.01),
        (1.49, 0.89),
    ]:
        place_ground_cover(border, (x, grade(x) - 0.02, z), rng.random() * tau, 0.25)
    # Hurdles bend round the uphill edge. The diagonal return aligns the
    # fence and the dark hedge in the upper band of the play camera.
    run = [
        (-3.20, 0.8, 0.9),
        (-2.65, 0.04, 0.89),
        (-2.20, -0.78, 0.92),
        (-1.46, -1.30, 0.32),
        (-0.53, -1.68, 0.47),
        (0.36, -2.17, 0.52),
        (1.16, -2.74, 0.66),
        (1.97, -3.34, 0.64),
        (2.78, -3.94, 0.64),
    ]
    for x, z, yaw in run:
        place(fence, (x, verge(x, z) - 0.025, z), yaw)
        for n in range(2):
            xx = x - 0.85 * sin(yaw) + 0.45 * (n - 0.5) * cos(yaw)
            zz = z - 0.85 * cos(yaw) - 0.45 * (n - 0.5) * sin(yaw)
            yaw_hedge = rng.uniform(-pi, pi)
            if n or -2.3 < x < 1.1:
                place(hedge_mass, (xx, verge(xx, zz) + 0.34, zz), yaw_hedge)
    for x, z in [(-0.83, -1.11), (-0.33, -1.49), (0.24, -1.83)]:
        place(trellis, (x, verge(x, z) - 0.01, z), rng.random() * tau)
    for x, z in [(0.71, -2.02), (0.98, -2.26), (1.21, -2.45), (-2.49, -0.70)]:
        place(flower, (x, verge(x, z) - 0.01, z), rng.random() * tau)
    # Asymmetrical plant communities leave the central digging and turning space open.
    for x, z in TUSSOCK_CENTRES:
        place_ground_cover(grass, (x, grade(x) - 0.005, z), rng.random() * tau, 0.15)
    stands = []
    axle = Vector(wheel_marker["p"])
    width = wheel_marker["width"]
    posts = [part for part in wheel_level["parts"] if part["name"] == "wheel post"]
    blocks = [part for part in wheel_level["parts"] if part["name"] == "axle block"]
    if len(posts) != 2 or len(blocks) != 2:
        raise ValueError("The garden wheel requires its two authored posts and axle blocks")
    for post in posts:
        x, y, z = Vector(post["p"]) - axle
        rad, half_height, _ = post["d"]
        stands.append(
            tube(
                "Oak wheel standard",
                [(x, y - half_height, z), (x - 0.002, y, z), (x, y + half_height, z)],
                [rad, rad * 0.91, rad * 0.92],
                "chestnut",
                9,
            )
        )
    bearing_variation = random.Random(629)
    for block in blocks:
        local = Vector(block["p"]) - axle
        stands.append(
            cobble("Pegged oak bearing", local, tuple(2 * v for v in block["d"]), "oak", 0.12, bearing_variation)
        )
        sign = 1 if local.z > 0 else -1
        stands.append(
            tube(
                "Oak axle journal",
                [(0, 0, sign * width / 2), (0, 0, local.z + sign * 0.023)],
                [0.016, 0.015],
                "chestnut",
                12,
            )
        )
    standards = asset("bearings", "Wheel standards and bearings", 0.006, stands, "wood")
    jetty = []
    for i in range(6):
        jetty.append(cobble("Worn jetty board", (0, 0.018, i * 0.084 - 0.21), (0.145, 0.024, 0.082), "oak", 0.09))
    for x, z in [(-0.056, -0.213), (-0.056, 0.21)]:
        jetty.append(tube("Mooring cleat", [(x, -0.026, z), (x, 0.054, z)], [0.014, 0.012], "chestnut"))
    dock = asset("landing", "Skiff landing", 0.006, jetty, "wood")
    flag = asset(
        "flag",
        "Ochre linen guide flag",
        0.005,
        [
            tube("Pointed cane stake", [(0, -0.009, 0), (0.006, 0.19, 0)], [0.007, 0.005], "peeled hazel"),
            skin(
                "Folded flag",
                [
                    [(0.005, 0.120, -0.004), (0.008, 0.184, -0.004), (0.008, 0.184, 0.004), (0.005, 0.120, 0.004)],
                    [(0.045, 0.128, 0.002), (0.044, 0.175, 0.002), (0.044, 0.175, 0.010), (0.045, 0.128, 0.010)],
                    [(0.090, 0.146, -0.006), (0.089, 0.152, -0.006), (0.089, 0.152, 0.001), (0.090, 0.146, 0.001)],
                ],
                ["cream"],
            ),
        ],
        "wood",
    )
    rock = rock_garden()
    # Follow the bank surface outside the drainage channel. Put the planted
    # margin in the back third of the image, leaving the wheel side unobstructed.
    rr = random.Random(631)
    for i in range(23):
        x = 0.24 + i * 0.085 + rr.uniform(-0.06, 0.06)
        z = -1.18 - (x - 0.23) * 0.28 + rr.uniform(-0.12, 0.12)
        key = border if i in (2, 11, 18, 21) else grass
        place(key, (x, verge(x, z) - 0.035, z), rr.uniform(-pi, pi))
    for x, z in [
        (-1.91, -0.47),
        (-1.29, -0.73),
        (-0.14, -0.92),
        (0.25, -0.98),
        (1.40, -0.88),
        (1.45, 0.59),
        (0.25, 1.04),
    ]:
        place_ground_cover(rock, (x, verge(x, z) - 0.045, z), rr.uniform(-pi, pi), 0.21)
    # Underplant the distant side so the edge of the terrain stays below vegetation.
    for i in range(12):
        x = -2.82 + i * 0.49
        z = -3.66 - 0.54 * x
        yaw_hedge = rr.uniform(-pi, pi)
        if i % 3 != 1:
            place(hedge_mass, (x, verge(x, z) + 0.48, z), yaw_hedge)
    # The near corners are on the outer orchard bank, beyond the dig domain.
    # Leaf fans and stones continue the planting around the player camera.
    for key, x, z, yaw, bury in [
        (grass, -0.08, 1.76, 0.7, 0.005),
        (border, 0.30, 1.92, 2.6, 0.015),
        (grass, 0.54, 1.74, 1.5, 0.009),
        (rock, 2.18, -1.08, 0.8, 0.026),
        (grass, 2.14, -1.10, 2.1, 0.009),
        (grass, 2.33, -1.19, 0.3, 0.011),
        (border, 2.46, -1.37, 0.8, 0.016),
    ]:
        place(key, (x, verge(x, z) - bury, z), yaw)
    for key, x, side, yaw, bury in [
        (rock, 1.13, 0.08, 1.2, 0.05),
        (grass, 1.33, 0.045, 2.2, 0.014),
        (border, 1.50, -0.04, 0.4, 0.021),
        (rock, 1.68, 0.09, 0.5, 0.046),
        (grass, 1.88, -0.04, 1.5, 0.011),
        (grass, 2.00, 0.045, 0.2, 0.014),
        (border, 2.24, -0.02, 2.3, 0.015),
    ]:
        z = -1.41 + 0.095 * sin(3.6 * x - 3.2) + side
        place(key, (x, verge(x, z) - bury, z), yaw)
    for level in GAME["levels"]:
        n = level["number"]
        m = level["markers"]
        earth, walls = terrace(level), wall_level(level)
        place(earth, (0, 0, 0), levels=[n], role="collisionSkin")
        place(walls, (0, 0, 0), levels=[n], role="collisionSkin")
        if n == 1:
            # The game supplies seedling centres; the mature meshes have wider
            # leaves. Place two heads across the middle of each planted strip.
            sprouts = [part["p"] for part in level["parts"] if part["name"] == "cabbage ellipsoid"]
            for north in (False, True):
                strip = [point for point in sprouts if (point[2] > 0) == north]
                z = (min(point[2] for point in strip) + max(point[2] for point in strip)) / 2
                for x in (min(point[0] for point in strip), max(point[0] for point in strip)):
                    place(cabbage, (x, terrain_height(level, x, z) - 0.006, z), rng.random() * tau, [n])
        for b in m.get("beds", []) if n != 1 else []:
            x = (b["min"][0] + b["max"][0]) / 2
            z = (b["min"][2] + b["max"][2]) / 2
            # Plant the crop at the far lip of its irrigation basin. The roots sit
            # on earth at grade, with the open sensor bed and water approach visible.
            h = grade(x)
            x = b["max"][0] + 0.044
            spacing = (b["max"][2] - b["min"][2]) * 0.40
            for offset in [-spacing, spacing]:
                place(
                    pumpkin if b["label"].startswith("Pumpkin") else cabbage,
                    (x, h - 0.006, z + offset),
                    rng.random() * tau,
                    [n],
                )
        if "wheel" in m:
            p = m["wheel"]["p"]
            place(standards, p, levels=[n])
            place(wheel_key, p, levels=[n], role="movingReference")
        if "boat" in m:
            place(boat_key, m["boat"]["p"], levels=[n], role="movingReference")
            boards = [p["p"] for p in level["parts"] if p["name"] == "jetty plank"]
            place(dock, (boards[0][0], boards[0][1] - 0.013, sum(p[2] for p in boards) / len(boards)), levels=[n])
        for part in level["parts"]:
            if part["name"] == "guide stake":
                x, y, z = part["p"]
                place(flag, (x, terrain_height(level, x, z), z), -0.22, [n])


def initial_pond(scene, box, boat_position):
    """Offline still at the initial solver water level. Runtime water belongs to the game."""
    lo, hi = box["min"], box["max"]
    verts = [(x, y, z) for y in (lo[1], hi[1]) for z in (lo[2], hi[2]) for x in (lo[0], hi[0])]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    data = bpy.data.meshes.new("Initial pond solver bounds")
    data.from_pydata([xyz(p) for p in verts], [], faces)
    water = bpy.data.materials.new("Spring pond water • Blender reference")
    water.use_nodes = True
    shader = water.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.09, 0.42, 0.32, 1)
    shader.inputs["Transmission Weight"].default_value = 0.86
    shader.inputs["Roughness"].default_value = 0.04
    shader.inputs["IOR"].default_value = 1.333
    data.materials.append(water)
    pond = bpy.data.objects.new("Initial pond • Blender reference", data)
    scene.collection.objects.link(pond)
    # Keep the skiff dry inside. The moving runtime body displaces solver
    # water independently; this cutter exists only in the initial Blender still.
    rows = [
        [
            (x, h, -w),
            (x, -0.011, -w * 0.82),
            (x, -0.05, -w * 0.32),
            (x, -0.05, w * 0.32),
            (x, -0.011, w * 0.82),
            (x, h, w),
        ]
        for x, w, h in BOAT_STATIONS
    ]
    cutter = skin("Initial skiff displacement • Blender reference", rows, ["oak"])
    for collection in list(cutter.users_collection):
        collection.objects.unlink(cutter)
    scene.collection.objects.link(cutter)
    cutter.location = xyz(boat_position)
    cutter.display_type = "WIRE"
    cutter.hide_render = True
    modifier = pond.modifiers.new("Skiff displacement", "BOOLEAN")
    modifier.operation = "DIFFERENCE"
    modifier.solver = "EXACT"
    modifier.object = cutter


def reference(level):
    sc = bpy.context.scene if level == 1 else bpy.data.scenes.new("Garden " + str(level))
    sc.name = "Garden " + str(level)
    markers = next(item["markers"] for item in GAME["levels"] if item["number"] == level)
    if "water" in markers:
        initial_pond(sc, markers["water"], markers["boat"]["p"])
    for inst in instances:
        if level not in inst["levels"]:
            continue
        obj = bpy.data.objects.new(inst["asset"], None)
        obj.instance_type = "COLLECTION"
        obj.instance_collection = assets[inst["asset"]][0]
        obj.location = xyz(inst["position"])
        obj.rotation_euler.z = inst["yaw"]
        obj.empty_display_size = 0.015
        sc.collection.objects.link(obj)
    sc.view_settings.view_transform = "ACES 1.3"
    sc.view_settings.exposure = math.log2(EXPOSURE)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 10
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 4
    sc.render.resolution_x, sc.render.resolution_y = 1024, 576
    sc.render.resolution_percentage = 100
    sun = bpy.data.lights.new("Afternoon garden sun", "SUN")
    sun.energy = SUN_ENERGY
    sun.angle = 0.18
    sun.color = SUN_COLOR
    so = bpy.data.objects.new(sun.name, sun)
    sc.collection.objects.link(so)
    so.rotation_euler = (-xyz(SUN)).to_track_quat("-Z", "Y").to_euler()
    sc.world = bpy.data.worlds.new("Kloofendal garden sky")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.64, 0.69, 0.80, 1)
    bg.inputs[1].default_value = 0.62
    hdri = SCRATCH.parents[1] / "hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr"
    if hdri.is_file():
        env = sc.world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri), check_existing=True)
        env.image.pack()
        sc.world.node_tree.links.new(env.outputs["Color"], bg.inputs[0])
    camera = bpy.data.cameras.new("Game camera")
    ob = bpy.data.objects.new(camera.name, camera)
    sc.collection.objects.link(ob)
    sc.camera = ob
    a, e, d = CAMERA["azimuth_rad"], CAMERA["elevation_rad"], CAMERA["distance_m"]
    target = xyz([CAMERA["target_m"][k] for k in "xyz"])
    ob.location = target + xyz([d * cos(e) * sin(a), d * sin(e), d * cos(e) * cos(a)])
    ob.rotation_euler = (target - ob.location).to_track_quat("-Z", "Y").to_euler()
    camera.sensor_fit = "VERTICAL"
    camera.lens = camera.sensor_height / (2 * CAMERA["tanHalfFov"])


def main():
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if "--bake-only" not in args:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.preferences.filepaths.save_version = 0
        SCRATCH.mkdir(parents=True, exist_ok=True)
        assemble()
        (OUT / "manifest.json").write_text(
            json.dumps(
                dict(
                    collection=dict(id="canal-digger", label="Canal Digger"), assets=[v[2] for v in assets.values()]
                ),
                indent=2,
            )
            + "\n"
        )
        placement_file = LAYOUT.with_suffix(".json.tmp")
        placement_file.write_text(
            json.dumps(
                dict(
                    camera=CAMERA,
                    sun=SUN,
                    sunColor=SUN_COLOR,
                    sunEnergy=SUN_ENERGY,
                    exposure=EXPOSURE,
                    instances=instances,
                ),
                indent=2,
            )
            + "\n"
        )
        placement_file.replace(LAYOUT)
        for level in GAME["levels"]:
            reference(level["number"])
        bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE), compress=True)
        for n in (2, 1, 3):
            sc = bpy.data.scenes["Garden " + str(n)]
            sc.render.filepath = str(SCRATCH / f"level-{n}-blender.png")
            bpy.ops.render.render(write_still=True, scene=sc.name)
    if "--preview-only" not in args:
        subprocess.run(
            [
                bpy.app.binary_path,
                "--background",
                "--threads",
                "2",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).with_name("bake_mesh_volume.py")),
                "--",
                "--collection",
                "canal-digger",
                "--asset",
                "all",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
