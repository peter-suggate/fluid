"""Canal Digger: reproducible Blender source for the terraced farm hillside, its props and the three levels.

Run from the repository root:
  "/Applications/Blender 5.2 LTS.app/Contents/MacOS/Blender" --background --python-exit-code 1 \
      --python tools/blender/canal_digger.py -- [--samples 24] [--no-render]

Everything is authored in application coordinates (metres, Y up) and converted to Blender's Z-up frame only for the
.blend, the GLB and the preview. The script writes:
  lib/games/canal-digger/canal-digger.generated.json  the levels: voxel terrain operations (terraces, pits, berms,
      ditches: the hillside the player digs is voxels, not a mesh), the props as analytic parts (box, ellipsoid,
      Y-aligned cylinder, cone) that the scene places as editable scenery nodes, and the gameplay markers;
  public/assets/canal-digger/farm-props.glb           the props of level 2, for the asset catalog;
  assets/canal-digger/canal-digger.blend              the editable source, one collection per level;
  public/assets/canal-digger/preview.png              a Cycles preview of level 2 (unless --no-render).
Lengths snap to the 5 cm play lattice where they meet voxels.
"""
import bpy, json, math, os, sys, random
from mathutils import Vector, Matrix, Quaternion

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
SAMPLES = int(ARGS[ARGS.index('--samples') + 1]) if '--samples' in ARGS else 24
RENDER = '--no-render' not in ARGS
H = 0.025  # the grid the levels snap to: the fluid's finest cell (lib/games/canal-digger/scene.ts CANAL_CELL_M)
TURF = 0.05  # the kelp (turf) layer over each terrace's sandstone
EXTENTS = (4.0, 1.4, 2.0)  # x, y, z interior (metres); x in [-2, 2], z in [-1, 1]

# Linear colours; warm and slightly desaturated so the voxel grass and clay read as a cosy diorama.
COLORS = {
    'teak': (0.20, 0.08, 0.035), 'oak': (0.42, 0.22, 0.09), 'plank': (0.55, 0.33, 0.15), 'stone': (0.42, 0.40, 0.36),
    'mossy': (0.30, 0.33, 0.24), 'slate': (0.16, 0.15, 0.15), 'thatch': (0.62, 0.43, 0.15), 'plaster': (0.80, 0.70, 0.55),
    'leaf': (0.07, 0.20, 0.05), 'leaf2': (0.12, 0.28, 0.06), 'pine': (0.03, 0.12, 0.05), 'cabbage': (0.22, 0.45, 0.12),
    'wheat': (0.82, 0.55, 0.16), 'pumpkin': (0.85, 0.30, 0.04), 'flag': (0.75, 0.12, 0.05), 'pebble': (0.50, 0.48, 0.44),
}
SURFACE = {'teak': 'wood', 'oak': 'wood', 'plank': 'wood', 'thatch': 'organic', 'plaster': 'plaster', 'stone': 'stone', 'mossy': 'stone',
           'slate': 'stone', 'pebble': 'stone', 'leaf': 'foliage', 'leaf2': 'foliage', 'pine': 'foliage', 'cabbage': 'foliage',
           'wheat': 'organic', 'pumpkin': 'organic', 'flag': 'organic'}


class Level:
    def __init__(self, number):
        self.number, self.terrain, self.parts, self.markers = number, [], [], {}

    # ---- voxel terrain (metres; snapped to the lattice) ------------------------------------------------------
    def fill(self, lo, hi, material='sandstone'):
        self.terrain.append({'op': 'fill', 'min': [snap(v) for v in lo], 'max': [snap(v) for v in hi], 'material': material})

    def clear(self, lo, hi):
        self.terrain.append({'op': 'clear', 'min': [snap(v) for v in lo], 'max': [snap(v) for v in hi]})

    def ground(self, x0, x1, top, z0=-1.0, z1=1.0):
        """A terrace: clay to a grass layer one cell thick."""
        self.fill((x0, 0, z0), (x1, top - TURF, z1), 'sandstone')
        self.fill((x0, top - TURF, z0), (x1, top, z1), 'kelp')

    # ---- props -------------------------------------------------------------------------------------------------
    def part(self, kind, p, d, color, q=(1, 0, 0, 0), name=None):
        self.parts.append({'name': name or f'{color} {kind}', 'kind': kind, 'p': [round(v, 4) for v in p], 'd': [round(v, 4) for v in d],
                           'q': [round(v, 6) for v in q], 'color': list(COLORS[color]), 'surface': SURFACE[color]})

    def box(self, p, d, c, q=(1, 0, 0, 0), name=None): self.part('box', p, d, c, q, name)
    def ell(self, p, d, c, name=None): self.part('ellipsoid', p, d, c, name=name)
    def cyl(self, p, r, half, c, name=None): self.part('cylinder', p, (r, half, r), c, name=name)
    def cone(self, p, base, half, top, c, name=None): self.part('cone', p, (base, half, top), c, name=name)


def snap(v):
    return round(round(v / H) * H, 4)


def yaw(a):
    return (math.cos(a / 2), 0, math.sin(a / 2), 0)


# Terrace grades (top of grass) and their x spans; the stream runs along z at the low end.
TOP, MID, LOW, STREAM = 0.90, 0.55, 0.25, 0.05
X_TOP, X_MID, X_LOW, X_STREAM = (-2.0, -0.8), (-0.8, 0.6), (0.6, 1.55), (1.55, 2.0)


def hillside(L, rnd):
    L.ground(*X_TOP, TOP)
    L.ground(*X_MID, MID)
    L.ground(*X_LOW, LOW)
    L.fill((X_STREAM[0], 0, -1), (X_STREAM[1], STREAM, 1), 'terrain')
    # Pebbles in the stream bed and a mossy dry-stone face under each terrace edge (kept clear of the channels).
    for i in range(22):
        x, z = rnd.uniform(1.6, 1.95), rnd.uniform(-0.95, 0.95)
        L.ell((x, STREAM + 0.01, z), (rnd.uniform(.03, .06), .025, rnd.uniform(.03, .05)), 'pebble')
    L.markers['stream'] = {'min': [X_STREAM[0], STREAM, -1.0], 'max': [X_STREAM[1], 0.45, 1.0]}


def face_stones(L, x, top, bottom, rnd, skip):
    z = -0.95
    while z < 0.95:
        w = rnd.uniform(.07, .11)
        if not any(a <= z <= b for a, b in skip):
            for y in (bottom + .08, (bottom + top) / 2, top - .08):
                if y < top - .03:
                    L.ell((x + .015, y + rnd.uniform(-.02, .02), z), (.035, rnd.uniform(.045, .07), w), rnd.choice(('stone', 'mossy')))
        z += 2 * w + .01


def fence(L, x0, x1, y, z):
    n = max(2, int((x1 - x0) / .3) + 1)
    for i in range(n):
        x = x0 + (x1 - x0) * i / (n - 1)
        L.cyl((x, y + .09, z), .018, .09, 'oak')
    for h in (.07, .14):
        L.box(((x0 + x1) / 2, y + h, z), ((x1 - x0) / 2, .01, .008), 'oak')


def tree(L, x, z, y, s=1.0, kind='round'):
    L.cyl((x, y + .14 * s, z), .03 * s, .14 * s, 'teak')
    if kind == 'pine':
        for k, (r, hh) in enumerate(((.17, .13), (.13, .11), (.08, .09))):
            L.cone((x, y + (.32 + k * .13) * s, z), r * s, hh * s, .005, 'pine')
    else:
        L.ell((x, y + .38 * s, z), (.17 * s, .15 * s, .17 * s), 'leaf')
        L.ell((x + .07 * s, y + .45 * s, z - .05 * s), (.11 * s, .1 * s, .11 * s), 'leaf2')


def cottage(L, x, z, y):
    L.box((x, y + .11, z), (.16, .11, .12), 'plaster', name='cottage walls')
    L.box((x, y + .25, z - .065), (.18, .012, .085), 'thatch', q=(math.cos(-.35), math.sin(-.35), 0, 0), name='thatch roof south')
    L.box((x, y + .25, z + .065), (.18, .012, .085), 'thatch', q=(math.cos(.35), math.sin(.35), 0, 0), name='thatch roof north')
    L.box((x + .161, y + .07, z), (.004, .07, .035), 'teak', name='cottage door')
    L.box((x - .02, y + .13, z + .121), (.035, .03, .004), 'slate', name='cottage window')
    L.cyl((x - .1, y + .3, z + .05), .02, .05, 'stone', name='chimney')


def spring(L, cx, cz, half=0.15, depth=0.25, radius=0.05):
    """A stone-lined spring: a pit in the top terrace, its clay berm one hand high, stones on the berm, the source
    welling up from the pit floor."""
    L.clear((cx - half, TOP - depth, cz - half), (cx + half, TOP, cz + half))
    b = half + .1
    for lo, hi in (((cx - b, TOP, cz - b), (cx - half, TOP + .1, cz + b)), ((cx + half, TOP, cz - b), (cx + b, TOP + .1, cz + b)),
                   ((cx - half, TOP, cz - b), (cx + half, TOP + .1, cz - half)), ((cx - half, TOP, cz + half), (cx + half, TOP + .1, cz + b))):
        L.fill(lo, hi, 'sandstone')
    for k in range(14):
        a = 2 * math.pi * k / 14
        r = half + .085
        L.ell((cx + r * math.cos(a), TOP + .115, cz + r * math.sin(a)), (.045, .03, .045), 'mossy' if k % 3 else 'stone', name='spring stone')
    L.markers['spring'] = {'center': [cx, TOP - depth + .08, cz], 'radius': radius, 'velocity': [0, .5, 0]}


def crops(L, x0, x1, z0, z1, y, kind, rnd):
    x = x0
    while x <= x1 + 1e-6:
        z = z0
        while z <= z1 + 1e-6:
            if kind == 'cabbage':
                L.ell((x, y + .035, z), (.045, .035, .045), 'cabbage')
            elif kind == 'wheat':
                L.cone((x, y + .07, z), .02, .07, .006, 'wheat')
            else:
                L.ell((x, y + .03, z), (.045, .03, .045), 'pumpkin')
            z += .14
        x += .14


def level_one(rnd):
    L = Level(1)
    hillside(L, rnd)
    spring(L, -1.6, 0.0)
    # The spring's overflow: a gap in the berm's north side and an old ditch the long way round into the stream (as in
    # level 2). Without it the pit brims over the berm, floods the flat terrace and pours over the edge into the bed,
    # which then fills with no digging at all (40 s of a 75 s round). Undug, the water now goes to the stream.
    L.clear((-1.7, TOP - .1, .15), (-1.5, TOP + .1, .8))
    L.clear((-1.7, TOP - .1, .7), (X_TOP[1], TOP, .9))
    L.clear((X_MID[0], MID - .1, .7), (X_MID[1], MID, .9))
    L.clear((X_LOW[0], LOW - .1, .7), (X_STREAM[0], LOW, .9))
    # One bed just under the terrace edge: dig from the spring to the edge between the stakes.
    L.clear((-0.7, MID - .2, -.25), (-0.2, MID, .25))
    L.markers['beds'] = [{'id': 'bed', 'label': 'Cabbage bed', 'min': [-0.7, MID - .2, -.25], 'max': [-0.2, MID + .05, .25], 'target_m3': .03}]
    for z in (-.2, .2):
        for x in (-1.3, -1.1, -.9):
            L.cyl((x, TOP + .06, z), .012, .06, 'oak', name='guide stake')
            L.box((x, TOP + .11, z), (.025, .015, .003), 'flag', name='guide flag')
    crops(L, -0.65, -0.25, .4, .6, MID, 'cabbage', rnd)
    crops(L, -0.65, -0.25, -.85, -.4, MID, 'cabbage', rnd)
    crops(L, .75, 1.4, -.8, .6, LOW, 'wheat', rnd)
    face_stones(L, X_TOP[1], TOP, MID, rnd, [(-.3, .3), (.7, .9)])
    face_stones(L, X_MID[1], MID, LOW, rnd, [])
    common_props(L, rnd, (-1.6, .75), (-1.2, -.88))
    L.markers['digArea'] = {'minX': -1.95, 'maxX': 1.5, 'minZ': -.95, 'maxZ': .95, 'bedrockY': .1}
    return L


def level_two(rnd):
    L = Level(2)
    hillside(L, rnd)
    spring(L, -1.6, 0.0, radius=.08)  # a stronger source: the wheel takes a share of every bed's water
    # The old ditch: a gap in the berm's north side and a channel that runs the long way round into the stream.
    L.clear((-1.7, TOP - .1, .15), (-1.5, TOP + .1, .8))
    L.clear((-1.7, TOP - .1, .7), (X_TOP[1], TOP, .9))
    L.clear((X_MID[0], MID - .1, .7), (X_MID[1], MID, .9))
    L.clear((X_LOW[0], LOW - .1, .7), (X_STREAM[0], LOW, .9))
    # An undershot wheel: water led over the drop gathers in a pool at its foot and runs out along a race under the
    # wheel. The race is a 30 cm slot whose floor (0.425) sits 1.5 cm under the paddle tips (0.44), as a real
    # undershot wheel's race fits its paddles. The whole current then passes through them, at about the speed the
    # tailrace sill lets it leave. A deeper race (it was 20 cm, floor 0.35) ponds behind the sill the player digs at
    # about 0.44. Its current crosses as a slow layer over still water, and part of it slips under the tips. At 2.5 cm
    # cells that gap is resolved, and the wheel stalled at the buoyant rest of its dipped paddles (lane G,
    # 2026-12-08). The race stops short; the player digs on from its end. The current, not falling water, drives it:
    # the brick fluid couples to a body only through wet cells, so a sheet falling past paddles thinner than half a
    # cell pushes nothing, while the race keeps them wet.
    L.markers['wheel'] = {'p': [-0.2, 0.66, 0.0], 'radius': .22, 'width': .28}
    L.clear((-0.8, MID - .2, -.2), (-0.3, MID, .2))
    L.clear((-0.3, MID - .125, -.15), (0.05, MID, .15))
    for z in (-.2, .2):
        L.cyl((-0.2, MID + .055, z), .025, .055, 'teak', name='wheel post')
        L.box((-0.2, 0.66, z), (.04, .02, .03), 'oak', name='axle block')
    L.markers['beds'] = [
        {'id': 'bed-a', 'label': 'Cabbage bed', 'min': [.75, LOW - .15, -.7], 'max': [1.2, LOW + .05, -.25], 'target_m3': .02},
        {'id': 'bed-b', 'label': 'Pumpkin patch', 'min': [.75, LOW - .15, .15], 'max': [1.2, LOW + .05, .55], 'target_m3': .02},
    ]
    for b in L.markers['beds']:
        L.clear((b['min'][0], b['min'][1], b['min'][2]), (b['max'][0], LOW, b['max'][2]))
    crops(L, 1.3, 1.45, -.8, .6, LOW, 'cabbage', rnd)
    crops(L, .0, .5, -.85, -.35, MID, 'wheat', rnd)
    crops(L, .0, .5, .25, .55, MID, 'pumpkin', rnd)
    face_stones(L, X_TOP[1], TOP, MID, rnd, [(-.3, .3), (.65, .95)])
    face_stones(L, X_MID[1], MID, LOW, rnd, [(.65, .95)])
    common_props(L, rnd, (-1.05, -.72), (-1.45, -.88))
    L.markers['digArea'] = {'minX': -1.95, 'maxX': 1.5, 'minZ': -.95, 'maxZ': .95, 'bedrockY': .1}
    return L


def level_three(rnd):
    L = Level(3)
    hillside(L, rnd)
    # A wider spring pond with the boat in it, and a dock pond at the terrace edge whose notch lets the water, not
    # the boat, over the drop.
    spring(L, -1.6, -0.6, half=.25, depth=.2, radius=.08)  # a current strong enough to carry the boat: about 10 L/s holds the canal 11 cm deep over the 0.75 sluice sill
    # The pond starts full to 6 cm below the rim and the boat starts afloat on it (centre = surface - draft + half
    # its height, draft 4.2 cm for the 420 kg/m3 hull): a boat resting flush on a dry floor when the water arrives
    # feels pressure on its top face only and stays pinned.
    L.markers['water'] = {'min': [-1.85, TOP - .2, -.85], 'max': [-1.35, TOP - .06, -.35]}
    L.markers['boat'] = {'p': [-1.55, TOP - .06 - .042 + .05, -0.45]}
    L.clear((-1.15, TOP - .15, .35), (-0.85, TOP, .85))
    # The dock's sluice: a slot down to the dock floor, 15 cm wide (narrower than the boat's beam), so the dock
    # drains as fast as the canal fills it; a shallow notch backed the water up over the terrace.
    L.clear((-0.85, TOP - .15, .5), (X_TOP[1], TOP, .65))
    L.markers['dock'] = {'min': [-1.15, TOP - .1, .35], 'max': [-0.85, TOP + .1, .85]}
    for k in range(6):
        z = .38 + k * .09
        L.box((-1.22, TOP + .03, z), (.07, .008, .04), 'plank', name='jetty plank')
    for z in (.36, .84):
        L.cyl((-1.28, TOP + .04, z), .015, .04, 'teak', name='jetty post')
    L.clear((X_MID[0], MID - .15, .2), (-0.2, MID, .95))  # a millpond below catches what the dock lets over
    crops(L, .0, .5, -.85, .85, MID, 'cabbage', rnd)
    crops(L, .75, 1.4, -.8, .8, LOW, 'wheat', rnd)
    face_stones(L, X_TOP[1], TOP, MID, rnd, [(.5, .7)])
    face_stones(L, X_MID[1], MID, LOW, rnd, [])
    common_props(L, rnd, (-1.6, .75), (-1.0, -.88))
    L.markers['digArea'] = {'minX': -1.95, 'maxX': -0.85, 'minZ': -.95, 'maxZ': .95, 'bedrockY': .5}
    return L


def common_props(L, rnd, cottage_at, round_tree_at):
    cottage(L, cottage_at[0], cottage_at[1], TOP)
    tree(L, -1.9, .4, TOP, 1.1, 'pine')
    tree(L, round_tree_at[0], round_tree_at[1], TOP, .9, 'round')
    tree(L, .45, -.9, MID, .8, 'round')
    tree(L, 1.45, .9, LOW, 1.0, 'pine')
    fence(L, -1.95, -0.85, TOP, -.97)
    fence(L, -0.75, 0.55, MID, -.97)
    fence(L, 0.65, 1.5, LOW, -.97)


def main():
    rnd = random.Random(7)
    levels = [level_one(rnd), level_two(rnd), level_three(rnd)]
    out = {'generator': 'tools/blender/canal_digger.py', 'cell_m': H, 'extents_m': list(EXTENTS),
           'grades': {'top': TOP, 'mid': MID, 'low': LOW, 'stream': STREAM},
           'levels': [{'number': L.number, 'terrain': L.terrain, 'parts': L.parts, 'markers': L.markers} for L in levels]}
    path = os.path.join(ROOT, 'lib/games/canal-digger/canal-digger.generated.json')
    with open(path, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
        f.write('\n')
    print('wrote', path, [len(L.parts) for L in levels], 'parts', [len(L.terrain) for L in levels], 'terrain ops')
    build_blend(levels)


# ---- Blender scene: Z-up conversion of the same parts ---------------------------------------------------------
C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
MATERIALS = {}


def material(color):
    key = tuple(round(c, 4) for c in color)
    if key not in MATERIALS:
        m = bpy.data.materials.new('farm %.2f %.2f %.2f' % key)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value = (*key, 1)
        bsdf.inputs['Roughness'].default_value = .75
        m.diffuse_color = (*key, 1)
        MATERIALS[key] = m
    return MATERIALS[key]


def add_part(p, collection):
    kind, d = p['kind'], p['d']
    if kind == 'box':
        bpy.ops.mesh.primitive_cube_add(size=2)
        scale = d
    elif kind == 'ellipsoid':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=10, radius=1)
        scale = d
    elif kind == 'cylinder':
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1, depth=2)
        for v in bpy.context.object.data.vertices: v.co = Vector((v.co.x, v.co.z, -v.co.y))
        scale = d
    else:
        bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=d[0], radius2=d[2], depth=2 * d[1])
        for v in bpy.context.object.data.vertices: v.co = Vector((v.co.x, v.co.z, -v.co.y))
        scale = (1, 1, 1)
    o = bpy.context.object
    o.name = p['name']
    for v in o.data.vertices: v.co = C @ Vector((v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2]))
    q = Quaternion(p['q'])
    o.rotation_mode = 'QUATERNION'
    o.rotation_quaternion = (C @ q.to_matrix() @ C.transposed()).to_quaternion()
    o.location = C @ Vector(p['p'])
    if kind != 'box':
        for poly in o.data.polygons: poly.use_smooth = True
    o.data.materials.append(material(p['color']))
    for old in list(o.users_collection): old.objects.unlink(o)
    collection.objects.link(o)
    return o


def add_terrain(L, collection):
    """Preview-only blocks of the voxel terrain: fills as boxes; clears are booleaned away so the .blend shows the
    pits and ditches the levels start with. The game's hillside is the JSON's voxel operations, not this mesh."""
    solids = []
    for op in L.terrain:
        lo, hi = Vector(op['min']), Vector(op['max'])
        centre, half = (lo + hi) / 2, (hi - lo) / 2
        bpy.ops.mesh.primitive_cube_add(size=2)
        o = bpy.context.object
        for v in o.data.vertices: v.co = C @ Vector((v.co.x * half.x, v.co.y * half.y, v.co.z * half.z))
        o.location = C @ centre
        if op['op'] == 'fill':
            o.name = 'terrain ' + op['material']
            o.data.materials.append(material({'sandstone': (0.62, 0.27, 0.105), 'kelp': (0.12, 0.22, 0.085), 'terrain': (.45, .44, .42)}[op['material']]))
            for old in list(o.users_collection): old.objects.unlink(o)
            collection.objects.link(o)
            solids.append(o)
        else:
            for s in solids:
                mod = s.modifiers.new('cut', 'BOOLEAN'); mod.operation = 'DIFFERENCE'; mod.object = o; mod.solver = 'EXACT'
            o.hide_render = True; o.hide_viewport = True; o.name = 'cut'
            for old in list(o.users_collection): old.objects.unlink(o)
            collection.objects.link(o)


def build_blend(levels):
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1 backups beside the source
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    props2 = []
    for L in levels:
        col = bpy.data.collections.new(f'Level {L.number}')
        bpy.context.scene.collection.children.link(col)
        objs = [add_part(p, col) for p in L.parts]
        add_terrain(L, col)
        if L.number == 2: props2 = objs
        col.hide_render = L.number != 2
        bpy.context.view_layer.layer_collection.children[col.name].hide_viewport = L.number != 2
    os.makedirs(os.path.join(ROOT, 'public/assets/canal-digger'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'assets/canal-digger'), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in props2: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, 'public/assets/canal-digger/farm-props.glb'), use_selection=True, export_format='GLB')
    # Preview camera, warm sun and sky.
    bpy.ops.object.camera_add(location=(1.2, -6.2, 3.6))
    cam = bpy.context.object
    cam.rotation_euler = (Vector((-0.2, 0, 0.5)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = 40
    bpy.context.scene.camera = cam
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 5))
    sun = bpy.context.object
    sun.data.energy = 4.0; sun.data.color = (1, .9, .75); sun.rotation_euler = (math.radians(40), math.radians(20), math.radians(-35))
    world = bpy.context.scene.world or bpy.data.worlds.new('World')
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (.55, .68, .85, 1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = .8
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'assets/canal-digger/canal-digger.blend'))
    if RENDER:
        s = bpy.context.scene
        s.render.engine = 'CYCLES'; s.cycles.samples = SAMPLES; s.cycles.device = 'CPU'
        s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1280, 760, 100
        s.render.image_settings.file_format = 'PNG'
        s.render.filepath = os.path.join(ROOT, 'public/assets/canal-digger/preview.png')
        bpy.ops.render.render(write_still=True)


main()
