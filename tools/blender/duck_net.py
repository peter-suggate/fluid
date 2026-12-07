"""Duck Net: reproducible Blender source for the sunny creek, its props, the rubber ducks and the three levels.

Run from the repository root (Cycles renders on the CPU):
  "/Applications/Blender 5.2 LTS.app/Contents/MacOS/Blender" --background --python-exit-code 1 \
      --python tools/blender/duck_net.py -- [--samples 24] [--no-render]

Everything is authored in application coordinates (metres, Y up) and converted to Blender's Z-up frame only for the
.blend, the GLBs and the preview. The script writes:
  lib/games/duck-net/duck-net.generated.json     the levels: voxel terrain fills (the creek bed, its banks, the weir
      lip, the plunge pool's floor and boulders: everything the water and the bodies touch is voxels), the props as
      analytic parts (box, ellipsoid, Y-aligned cylinder, cone) that the scene places as editable scenery nodes, the
      liquid at t = 0, the spring and the gameplay markers (ducks, basket, falls, the net's reach);
  lib/core/imported-assets/rubber-duck.generated.json   the rubber duck as ellipsoid parts in its body box (the
      renderer draws them analytically for the duck bodies; the body itself stays a Box3D box);
  public/assets/duck-net/creek-props.glb, rubber-duck.glb   the props of level 2 and the duck, for the asset catalog;
  assets/duck-net/duck-net.blend                 the editable source, one collection per level;
  public/assets/duck-net/preview.png             a Cycles (CPU) preview of level 2 (unless --no-render).
Terrain only fills (never clears), on the 4 cm lattice, so the cloth's scene contact sees every solid as a box fill.
"""
import bpy, json, math, os, sys, random
from mathutils import Vector, Matrix, Quaternion

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
SAMPLES = int(ARGS[ARGS.index('--samples') + 1]) if '--samples' in ARGS else 24
RENDER = '--no-render' not in ARGS
H = 0.04
EXTENTS = (3.2, 1.12, 1.44)  # x in [-1.6, 1.6], z in [-0.72, 0.72]
X0, X1, Z0, Z1 = -1.6, 1.6, -0.72, 0.72

# Grades (metres): the creek bed, the weir's crest, the creek's water, the banks' grass, the plunge pool's water.
BED, WEIR, WATER, BANK, POOL = 0.48, 0.56, 0.60, 0.72, 0.16
CREEK_Z = 0.28           # the creek runs along +x between z = -0.28 and 0.28
FALLS_X = 0.72           # the weir's downstream face: the drop to the plunge pool
SPRING_R = 0.2           # the spring's disc in the bed at the creek's head

COLORS = {
    'teak': (0.20, 0.08, 0.035), 'oak': (0.42, 0.22, 0.09), 'plank': (0.55, 0.33, 0.15), 'rope': (0.55, 0.45, 0.28),
    'stone': (0.42, 0.40, 0.36), 'mossy': (0.22, 0.30, 0.14), 'moss': (0.12, 0.26, 0.05), 'slate': (0.16, 0.15, 0.15),
    'pebble': (0.50, 0.48, 0.44), 'leaf': (0.07, 0.20, 0.05), 'leaf2': (0.12, 0.28, 0.06), 'pine': (0.03, 0.12, 0.05),
    'reed': (0.20, 0.30, 0.08), 'cattail': (0.25, 0.12, 0.04), 'wicker': (0.60, 0.40, 0.17), 'flag': (0.80, 0.55, 0.05),
    'petal': (0.85, 0.80, 0.70), 'petal2': (0.80, 0.25, 0.30), 'sunflower': (0.90, 0.62, 0.04),
}
SURFACE = {'teak': 'wood', 'oak': 'wood', 'plank': 'wood', 'rope': 'organic', 'stone': 'stone', 'mossy': 'stone', 'moss': 'foliage',
           'slate': 'stone', 'pebble': 'stone', 'leaf': 'foliage', 'leaf2': 'foliage', 'pine': 'foliage', 'reed': 'foliage',
           'cattail': 'organic', 'wicker': 'organic', 'flag': 'organic', 'petal': 'organic', 'petal2': 'organic', 'sunflower': 'organic'}

# The rubber duck, in its body box (duck.duck's defaults: 9 x 7 x 7.5 cm, facing +x), as ellipsoids (centre, half
# axes, colour). Glossy vinyl: low roughness. The rock duck is the same shape in stone.
DUCK_HALF = (0.045, 0.035, 0.0375)
DUCK_YELLOW, DUCK_WING, DUCK_BEAK, DUCK_EYE = (0.95, 0.62, 0.02), (0.92, 0.50, 0.01), (0.95, 0.22, 0.01), (0.01, 0.01, 0.012)
DUCK_PARTS = [
    ('body', (-0.004, -0.012, 0.0), (0.040, 0.022, 0.033), (1, 0, 0, 0), DUCK_YELLOW),
    ('tail', (-0.032, 0.000, 0.0), (0.011, 0.012, 0.016), (math.cos(0.35), 0, 0, math.sin(0.35)), DUCK_YELLOW),
    ('breast', (0.016, -0.008, 0.0), (0.022, 0.020, 0.026), (1, 0, 0, 0), DUCK_YELLOW),
    ('head', (0.020, 0.015, 0.0), (0.019, 0.018, 0.018), (1, 0, 0, 0), DUCK_YELLOW),
    ('beak', (0.036, 0.011, 0.0), (0.008, 0.004, 0.009), (1, 0, 0, 0), DUCK_BEAK),
    ('eye left', (0.031, 0.022, -0.0095), (0.0035, 0.0045, 0.003), (1, 0, 0, 0), DUCK_EYE),
    ('eye right', (0.031, 0.022, 0.0095), (0.0035, 0.0045, 0.003), (1, 0, 0, 0), DUCK_EYE),
    ('wing left', (-0.008, -0.004, -0.029), (0.022, 0.011, 0.007), (math.cos(-0.1), 0, 0, math.sin(-0.1)), DUCK_WING),
    ('wing right', (-0.008, -0.004, 0.029), (0.022, 0.011, 0.007), (math.cos(-0.1), 0, 0, math.sin(-0.1)), DUCK_WING),
]
DUCK_ROUGHNESS = 0.18


class Level:
    def __init__(self, number):
        self.number, self.terrain, self.parts, self.markers, self.liquid = number, [], [], {}, []

    def fill(self, lo, hi, material='terrain'):
        self.terrain.append({'op': 'fill', 'min': [snap(v) for v in lo], 'max': [snap(v) for v in hi], 'material': material})

    def water(self, lo, hi):
        self.liquid.append({'min': [snap(v) for v in lo], 'max': [snap(v) for v in hi]})

    def part(self, kind, p, d, color, q=(1, 0, 0, 0), name=None):
        self.parts.append({'name': name or f'{color} {kind}', 'kind': kind, 'p': [round(v, 4) for v in p], 'd': [round(v, 4) for v in d],
                           'q': [round(v, 6) for v in q], 'color': list(COLORS[color]), 'surface': SURFACE[color]})

    def box(self, p, d, c, q=(1, 0, 0, 0), name=None): self.part('box', p, d, c, q, name)
    def ell(self, p, d, c, q=(1, 0, 0, 0), name=None): self.part('ellipsoid', p, d, c, q, name)
    def cyl(self, p, r, half, c, name=None): self.part('cylinder', p, (r, half, r), c, name=name)
    def cone(self, p, base, half, top, c, name=None): self.part('cone', p, (base, half, top), c, name=name)


def snap(v):
    return round(round(v / H) * H, 4)


def yaw(a):
    return (math.cos(a / 2), 0, math.sin(a / 2), 0)


def creek(L, boulders=()):
    """The bedrock floor, the creek's bed and grassy banks, the weir lip and the plunge pool; the creek and the pool
    full at t = 0. `boulders`: (x, z, half-x, half-z, top) rocks in the creek the ducks must get past."""
    L.fill((X0, 0, Z0), (X1, H, Z1), 'terrain')
    L.fill((X0, H, -CREEK_Z), (FALLS_X, BED, CREEK_Z), 'terrain')
    for z0, z1 in ((Z0, -CREEK_Z), (CREEK_Z, Z1)):
        L.fill((X0, H, z0), (FALLS_X, BANK - H, z1), 'sandstone')
        L.fill((X0, BANK - H, z0), (FALLS_X, BANK, z1), 'kelp')
    L.fill((FALLS_X - 2 * H, BED, -CREEK_Z), (FALLS_X, WEIR, CREEK_Z), 'terrain')
    for x, z, hx, hz, top in boulders:
        L.fill((x - hx, BED, z - hz), (x + hx, top, z + hz), 'terrain')
        boulder(L, (x, (BED + top) / 2, z), (hx, (top - BED) / 2, hz))
    L.water((X0, BED, -CREEK_Z), (FALLS_X - 2 * H, WATER, CREEK_Z))
    L.water((FALLS_X, H, Z0), (X1, POOL, Z1))
    L.markers['creek'] = {'bed': BED, 'water': WATER, 'bank': BANK, 'pool': POOL, 'falls_x': FALLS_X, 'halfWidth': CREEK_Z}
    L.markers['falls'] = {'min': [FALLS_X + H, H, Z0], 'max': [X1, POOL + 0.24, Z1]}


def boulder(L, centre, half):
    """A rounded, moss-capped stone over a voxel block (the block is what the water and the ducks meet; the stone is its
    look, a little larger so the block's corners stay inside it)."""
    x, y, z = centre
    L.ell((x, y, z), (1.45 * half[0], 1.25 * half[1], 1.45 * half[2]), 'mossy', name='boulder')
    L.ell((x + 0.2 * half[0], y + 1.05 * half[1], z - 0.15 * half[2]), (1.1 * half[0], 0.35 * half[1], 1.0 * half[2]), 'moss', name='moss')


def mossy_rock(L, x, y, z, s, rnd):
    """A rounded stone with a cap of moss, sunk a little into the grass."""
    a = rnd.uniform(0, math.pi)
    L.ell((x, y + 0.35 * s, z), (1.2 * s, 0.75 * s, 0.95 * s), rnd.choice(('stone', 'mossy', 'slate')), yaw(a), name='mossy rock')
    L.ell((x + 0.1 * s, y + 0.8 * s, z - 0.05 * s), (0.8 * s, 0.28 * s, 0.65 * s), 'moss', yaw(a), name='moss')


def banks(L, rnd):
    # Mossy rocks along both banks (above the waterline: they are scenery, the banks' voxels are what holds the water).
    for side in (-1, 1):
        x = X0 + 0.1
        while x < FALLS_X - 0.05:
            z = side * rnd.uniform(CREEK_Z + 0.05, CREEK_Z + 0.12)
            if not (-1.5 < x < -1.25):  # the footbridge's landings
                mossy_rock(L, x, BANK, z, rnd.uniform(0.025, 0.045), rnd)
            x += rnd.uniform(0.18, 0.32)
    # Big stones framing the falls, on the banks at the lip.
    for z in (-CREEK_Z - 0.09, CREEK_Z + 0.09):
        mossy_rock(L, FALLS_X - 0.06, BANK, z, 0.07, rnd)
        mossy_rock(L, FALLS_X - 0.18, BANK, z + (0.06 if z > 0 else -0.06), 0.045, rnd)
    # Pebbles on the grass and reeds along the water.
    for i in range(26):
        side = rnd.choice((-1, 1))
        L.ell((rnd.uniform(X0 + 0.05, FALLS_X - 0.1), BANK + 0.006, side * rnd.uniform(CREEK_Z + 0.15, Z1 - 0.05)),
              (rnd.uniform(.012, .025), .008, rnd.uniform(.01, .02)), 'pebble', name='pebble')
    for i in range(30):
        side, x = rnd.choice((-1, 1)), rnd.uniform(X0 + 0.3, FALLS_X - 0.25)
        z, h = side * rnd.uniform(CREEK_Z + 0.015, CREEK_Z + 0.05), rnd.uniform(0.06, 0.13)
        L.cyl((x, BANK + h / 2, z), 0.004, h / 2, 'reed', name='reed')
        if rnd.random() < 0.35:
            L.cyl((x, BANK + h + 0.02, z), 0.007, 0.018, 'cattail', name='cattail')
    # Wild flowers.
    for i in range(36):
        side = rnd.choice((-1, 1))
        x, z = rnd.uniform(X0 + 0.1, FALLS_X - 0.1), side * rnd.uniform(CREEK_Z + 0.16, Z1 - 0.05)
        L.cyl((x, BANK + 0.02, z), 0.0025, 0.02, 'leaf2', name='stem')
        L.ell((x, BANK + 0.042, z), (0.012, 0.005, 0.012), rnd.choice(('petal', 'petal2', 'sunflower')), name='flower')


def pool_rim(L, rnd):
    """The plunge pool's surroundings: a wet slate face under the lip and boulders around the pool's edge (on the
    floor, standing out of the water: voxel fills, so the ducks and the water meet them), dressed with moss."""
    for i, (x, z) in enumerate(((1.0, -0.6), (1.35, -0.58), (1.5, -0.2), (1.48, 0.35), (1.2, 0.6), (0.9, 0.58))):
        hx, hz, top = 0.06, 0.06, POOL + 0.16 + 0.04 * (i % 2)
        L.fill((x - hx, H, z - hz), (x + hx, top, z + hz), 'terrain')
        boulder(L, (x, (H + top) / 2, z), (hx, (top - H) / 2, hz))


def footbridge(L, x):
    """A little plank bridge across the creek upstream, past the net's reach."""
    deck = BANK + 0.08
    for k in range(13):
        z = -0.42 + k * 0.07
        arch = 0.05 * math.cos(z / 0.42 * math.pi / 2)
        L.box((x, deck + arch, z), (0.09, 0.008, 0.032), 'plank', name='bridge plank')
    for side in (-1, 1):
        L.box((x + side * 0.085, deck - 0.02, 0), (0.012, 0.018, 0.44), 'teak', name='bridge stringer')
        for z in (-0.42, -0.14, 0.14, 0.42):
            L.cyl((x + side * 0.09, deck + 0.06 + 0.05 * math.cos(z / 0.42 * math.pi / 2), z), 0.008, 0.07, 'oak', name='bridge post')
        L.box((x + side * 0.09, deck + 0.13, 0), (0.008, 0.008, 0.44), 'oak', name='bridge rail')
    for z in (-0.44, 0.44):
        L.cyl((x, BANK + 0.04, z), 0.11, 0.04, 'stone', name='bridge landing')


def basket(L, p):
    """A wicker basket on the bank: the duck sensor is inside it."""
    x, y, z = p
    r, h = 0.13, 0.11
    for k in range(18):
        a = 2 * math.pi * k / 18
        L.box((x + r * math.cos(a), y + h / 2, z + r * math.sin(a)), (0.006, h / 2, 0.025), 'wicker', yaw(-a), name='basket stave')
    for yy in (0.02, h - 0.01):
        for k in range(18):
            a = 2 * math.pi * (k + 0.5) / 18
            L.box((x + (r + 0.004) * math.cos(a), y + yy, z + (r + 0.004) * math.sin(a)), (0.004, 0.008, 0.024), 'oak', yaw(-a), name='basket band')
    L.cyl((x, y + 0.004, z), r, 0.004, 'wicker', name='basket floor')
    L.cyl((x - 0.12, y + 0.17, z + 0.05), 0.006, 0.17, 'teak', name='flag pole')
    L.box((x - 0.12, y + 0.3, z + 0.1), (0.003, 0.03, 0.045), 'flag', name='flag')


def tree(L, x, z, y, s=1.0, kind='round'):
    L.cyl((x, y + .14 * s, z), .03 * s, .14 * s, 'teak', name='trunk')
    if kind == 'pine':
        for k, (r, hh) in enumerate(((.17, .13), (.13, .11), (.08, .09))):
            L.cone((x, y + (.32 + k * .13) * s, z), r * s, hh * s, .005, 'pine', name='pine')
    else:
        L.ell((x, y + .38 * s, z), (.17 * s, .15 * s, .17 * s), 'leaf', name='canopy')
        L.ell((x + .07 * s, y + .45 * s, z - .05 * s), (.11 * s, .1 * s, .11 * s), 'leaf2', name='canopy')


def scenery(L, rnd, basket_at):
    banks(L, rnd)
    pool_rim(L, rnd)
    footbridge(L, -1.38)
    basket(L, basket_at)
    tree(L, -1.45, -0.6, BANK, 1.1, 'pine')
    tree(L, -0.7, 0.62, BANK, 0.9, 'round')
    tree(L, 0.35, -0.6, BANK, 1.0, 'round')
    tree(L, 1.45, 0.62, H, 1.2, 'pine')


# Where the rubber ducks wait for their release: a row on the -z bank by the creek's head, out of the net's reach,
# upstream first (scene.ts tosses each into the spring at its time).
QUEUE_Z, QUEUE_DX, QUEUE_Y = -(CREEK_Z + 0.09), 0.13, BANK + 0.05


def ducks(L, rnd, count, rocks, x0, x1):
    """`count` ducks, upstream first; `rocks` of them (every other from the back) are rock ducks. The rock ducks lie in
    the creek from the start, spread from x0 to x1 (they sink to the bed); the rubber ducks wait on the bank."""
    out, rock_at, queued = [], {1 + 2 * k for k in range(rocks)}, 0
    for i in range(count):
        z, yaw = round(rnd.uniform(-0.14, 0.14), 3), round(rnd.uniform(-0.6, 0.6), 3)
        if i in rock_at:
            x = x0 + (x1 - x0) * i / max(1, count - 1)
            out.append({'id': f'rock-{len([d for d in out if d["id"].startswith("rock")]) + 1}', 'p': [round(x, 3), WATER + 0.03, z], 'yaw': yaw})
        else:
            out.append({'id': f'duck-{i + 1}', 'p': [round(X0 + 0.06 + QUEUE_DX * queued, 3), QUEUE_Y, QUEUE_Z], 'yaw': 0.0})
            queued += 1
    L.markers['ducks'] = out


def level(number, rnd):
    L = Level(number)
    boulders = {1: (), 2: ((-0.35, -0.12, 0.06, 0.06, WATER + 0.06),), 3: ((-0.55, 0.12, 0.06, 0.06, WATER + 0.06), (0.05, -0.14, 0.06, 0.06, WATER + 0.06))}[number]
    creek(L, boulders)
    basket_at = (-0.3, BANK, 0.5)
    scenery(L, rnd, basket_at)
    # The basket's sensor: inside the staves, from the grass up past the rim.
    L.markers['basket'] = {'min': [basket_at[0] - 0.11, BANK, basket_at[2] - 0.11], 'max': [basket_at[0] + 0.11, BANK + 0.22, basket_at[2] + 0.11]}
    # The spring: it wells up through the bed at the creek's head, under the bridge (a disc, its flux the level's in
    # scene.ts). Not a jet: a jet under the weir's crest drives a recirculation that carries ducks back upstream.
    L.markers['spring'] = {'center': [X0 + SPRING_R, BED + 0.04, 0.0], 'radius': SPRING_R}
    # Where the net can go: over the creek between the bridge and the falls, and over the basket. It is carried high
    # enough that its catch (about 0.11 below the poles) clears the bank's edge and the basket's rim (BANK + 0.12): at
    # BANK + 0.2 the catch scraped the bank and rolled back into the creek, and a tip could not lift it over the rim
    # (2026-12-08 hunt rounds). Not higher: a tip's raised pole (tipLift, scene.ts) must keep the netting inside the
    # container (H), whose lattice is the cloth's solid field.
    L.markers['net'] = {'minX': -0.95, 'maxX': FALLS_X - 0.25, 'minZ': -0.08, 'maxZ': basket_at[2], 'home': [-0.6, 0.0], 'waterY': WATER, 'dipY': WATER, 'carryY': BANK + 0.28}
    count, rocks = {1: (5, 0), 2: (7, 2), 3: (9, 3)}[number]
    ducks(L, rnd, count, rocks, X0 + 0.3, -0.45)
    return L


def main():
    rnd = random.Random(11)
    levels = [level(n, rnd) for n in (1, 2, 3)]
    out = {'generator': 'tools/blender/duck_net.py', 'cell_m': H, 'extents_m': list(EXTENTS),
           'levels': [{'number': L.number, 'terrain': L.terrain, 'liquid': L.liquid, 'parts': L.parts, 'markers': L.markers} for L in levels]}
    path = os.path.join(ROOT, 'lib/games/duck-net/duck-net.generated.json')
    with open(path, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
        f.write('\n')
    duck = {'generator': 'tools/blender/duck_net.py', 'extent': list(DUCK_HALF), 'roughness': DUCK_ROUGHNESS,
            'stone': list(COLORS['stone']),
            'parts': [{'name': n, 'p': list(p), 'd': list(d), 'q': [round(c, 6) for c in q], 'color': list(c)} for n, p, d, q, c in DUCK_PARTS]}
    for part in duck['parts']:
        # The rotated ellipsoid's bounds: reach along axis i is |row i of R diag(d)|.
        R = Quaternion(part['q']).to_matrix()
        for i in range(3):
            reach = math.sqrt(sum((R[i][j] * part['d'][j]) ** 2 for j in range(3)))
            assert abs(part['p'][i]) + reach <= DUCK_HALF[i] + 1e-9, (part['name'], i)
    with open(os.path.join(ROOT, 'lib/core/imported-assets/rubber-duck.generated.json'), 'w') as f:
        json.dump(duck, f, separators=(',', ':'))
        f.write('\n')
    print('wrote', path, [len(L.parts) for L in levels], 'parts', [len(L.terrain) for L in levels], 'terrain ops')
    build_blend(levels)


# ---- Blender scene: Z-up conversion of the same parts ---------------------------------------------------------
C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
MATERIALS = {}


def material(color, roughness=.75, name='creek'):
    key = (tuple(round(c, 4) for c in color), roughness)
    if key not in MATERIALS:
        m = bpy.data.materials.new('%s %.2f %.2f %.2f' % ((name,) + key[0]))
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value = (*key[0], 1)
        bsdf.inputs['Roughness'].default_value = roughness
        m.diffuse_color = (*key[0], 1)
        MATERIALS[key] = m
    return MATERIALS[key]


def link(o, collection):
    for old in list(o.users_collection): old.objects.unlink(o)
    collection.objects.link(o)


def add_part(p, collection, roughness=.75):
    kind, d = p['kind'], p['d']
    if kind == 'box':
        bpy.ops.mesh.primitive_cube_add(size=2)
        scale = d
    elif kind == 'ellipsoid':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1)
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
    o.rotation_mode = 'QUATERNION'
    o.rotation_quaternion = (C @ Quaternion(p['q']).to_matrix() @ C.transposed()).to_quaternion()
    o.location = C @ Vector(p['p'])
    if kind != 'box':
        for poly in o.data.polygons: poly.use_smooth = True
    o.data.materials.append(material(p['color'], roughness))
    link(o, collection)
    return o


def add_boxes(boxes, collection, color, name, alpha=None):
    """Preview-only blocks: the voxel terrain's fills, or the t = 0 water."""
    for lo, hi in boxes:
        lo, hi = Vector(lo), Vector(hi)
        centre, half = (lo + hi) / 2, (hi - lo) / 2
        bpy.ops.mesh.primitive_cube_add(size=2)
        o = bpy.context.object
        for v in o.data.vertices: v.co = C @ Vector((v.co.x * half.x, v.co.y * half.y, v.co.z * half.z))
        o.location = C @ centre
        o.name = name
        if alpha is None:
            o.data.materials.append(material(color))
        else:
            m = bpy.data.materials.new('creek water')
            m.use_nodes = True
            b = m.node_tree.nodes.get('Principled BSDF')
            b.inputs['Base Color'].default_value = (*color, 1)
            b.inputs['Roughness'].default_value = 0.03
            b.inputs['Transmission Weight'].default_value = 1.0
            b.inputs['IOR'].default_value = 1.333
            o.data.materials.append(m)
        link(o, collection)


TERRAIN_COLORS = {'sandstone': (0.42, 0.25, 0.12), 'kelp': (0.12, 0.26, 0.07), 'terrain': (.36, .35, .33)}


def build_duck(collection, colors=None, location=(0, 0, 0), yaw_rad=0.0, name='rubber duck'):
    objs = []
    for n, p, d, q, c in DUCK_PARTS:
        part = {'name': f'{name} {n}', 'kind': 'ellipsoid', 'p': list(p), 'd': list(d), 'q': list(q), 'color': c if colors is None else colors(n, c)}
        o = add_part(part, collection, DUCK_ROUGHNESS)
        objs.append(o)
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    duck = bpy.context.object
    duck.name = name
    duck.rotation_mode = 'QUATERNION'
    duck.rotation_quaternion = (C @ Quaternion((math.cos(yaw_rad / 2), 0, math.sin(yaw_rad / 2), 0)).to_matrix() @ C.transposed()).to_quaternion() @ duck.rotation_quaternion
    duck.location = C @ Vector(location)
    return duck


def build_blend(levels):
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    os.makedirs(os.path.join(ROOT, 'public/assets/duck-net'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'assets/duck-net'), exist_ok=True)
    # The duck alone first, for its GLB.
    duck_col = bpy.data.collections.new('Rubber duck')
    bpy.context.scene.collection.children.link(duck_col)
    duck = build_duck(duck_col, location=(0, -1, 0))
    bpy.ops.object.select_all(action='DESELECT'); duck.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, 'public/assets/duck-net/rubber-duck.glb'), use_selection=True, export_format='GLB')
    duck_col.hide_render = True
    bpy.context.view_layer.layer_collection.children[duck_col.name].hide_viewport = True
    props2 = []
    for L in levels:
        col = bpy.data.collections.new(f'Level {L.number}')
        bpy.context.scene.collection.children.link(col)
        objs = [add_part(p, col) for p in L.parts]
        for material_name in TERRAIN_COLORS:
            add_boxes([(op['min'], op['max']) for op in L.terrain if op['material'] == material_name], col, TERRAIN_COLORS[material_name], 'terrain ' + material_name)
        add_boxes([(w['min'], w['max']) for w in L.liquid], col, (0.75, 0.88, 0.85), 'water at t = 0', alpha=True)
        for d in L.markers['ducks']:
            stone = d['id'].startswith('rock')
            build_duck(col, (lambda n, c: COLORS['stone'] if n.startswith(('body', 'head', 'tail', 'breast', 'wing')) else c) if stone else None,
                       (d['p'][0], WATER + (0.02 if not stone else -0.03), d['p'][2]), d['yaw'], name=d['id'])
        if L.number == 2: props2 = objs
        col.hide_render = L.number != 2
        bpy.context.view_layer.layer_collection.children[col.name].hide_viewport = L.number != 2
    bpy.ops.object.select_all(action='DESELECT')
    for o in props2: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, 'public/assets/duck-net/creek-props.glb'), use_selection=True, export_format='GLB')
    # Preview camera from downstream-left, a warm high sun and a blue sky.
    bpy.ops.object.camera_add(location=(2.6, -3.4, 2.5))
    cam = bpy.context.object
    cam.rotation_euler = (Vector((-0.2, 0, 0.45)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = 32
    bpy.context.scene.camera = cam
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 5))
    sun = bpy.context.object
    sun.data.energy = 4.5; sun.data.color = (1, .93, .8); sun.data.angle = math.radians(2)
    sun.rotation_euler = (math.radians(35), math.radians(15), math.radians(-40))
    world = bpy.context.scene.world or bpy.data.worlds.new('World')
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (.52, .70, .95, 1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = .9
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'assets/duck-net/duck-net.blend'))
    if RENDER:
        s = bpy.context.scene
        s.render.engine = 'CYCLES'; s.cycles.samples = SAMPLES; s.cycles.device = 'CPU'
        s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1280, 760, 100
        s.render.image_settings.file_format = 'PNG'
        s.render.filepath = os.path.join(ROOT, 'public/assets/duck-net/preview.png')
        bpy.ops.render.render(write_still=True)


main()
