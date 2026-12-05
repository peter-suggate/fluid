"""Dam Keeper: reproducible Blender source for the stone dam, its reservoir and the village valley below.

Run from the repository root:
  "/Applications/Blender 5.2 LTS.app/Contents/MacOS/Blender" --background --python-exit-code 1 \
      --python tools/blender/dam_keeper.py -- [--samples 24] [--no-render]

Application coordinates (metres, Y up), converted to Blender's Z-up frame only for the .blend, the GLB and the
preview. The script writes:
  lib/games/dam-keeper/dam-keeper.generated.json  the level: voxel terrain operations (the reservoir bed, the stone
      dam the leaks open in, the meadow, the village terrace and the hills: everything the water and Bub touch is
      voxels), the props as analytic parts (box, ellipsoid, Y-aligned cylinder, cone) placed as editable scenery
      nodes, and the gameplay markers (reservoir water, river inlet, dam, leak band, village, Bub, sandbags);
  public/assets/dam-keeper/valley-props.glb       the props, for the asset catalog;
  assets/dam-keeper/dam-keeper.blend              the editable source;
  public/assets/dam-keeper/preview.png            a Cycles preview, on the CPU device (unless --no-render).
Lengths snap to the 5 cm play lattice where they meet voxels.
"""
import bpy, json, math, os, sys, random
from mathutils import Vector, Matrix, Quaternion

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
SAMPLES = int(ARGS[ARGS.index('--samples') + 1]) if '--samples' in ARGS else 24
RENDER = '--no-render' not in ARGS
H = 0.05
EXTENTS = (4.0, 1.4, 2.0)  # x in [-2, 2], z in [-1, 1]

COLORS = {
    'teak': (0.20, 0.08, 0.035), 'oak': (0.42, 0.22, 0.09), 'plank': (0.55, 0.33, 0.15), 'stone': (0.42, 0.40, 0.36),
    'mossy': (0.30, 0.33, 0.24), 'slate': (0.16, 0.15, 0.15), 'thatch': (0.62, 0.43, 0.15), 'plaster': (0.80, 0.70, 0.55),
    'redroof': (0.45, 0.12, 0.06), 'leaf': (0.07, 0.20, 0.05), 'pine': (0.03, 0.12, 0.05), 'reed': (0.30, 0.36, 0.10),
    'burlap': (0.48, 0.36, 0.20), 'flag': (0.75, 0.12, 0.05), 'pebble': (0.50, 0.48, 0.44), 'iron': (0.10, 0.10, 0.11),
}
SURFACE = {'teak': 'wood', 'oak': 'wood', 'plank': 'wood', 'thatch': 'organic', 'plaster': 'plaster', 'stone': 'stone',
           'mossy': 'stone', 'slate': 'stone', 'pebble': 'stone', 'redroof': 'plaster', 'leaf': 'foliage', 'pine': 'foliage',
           'reed': 'foliage', 'burlap': 'organic', 'flag': 'organic', 'iron': 'stone'}

# Grades (tops) and spans along x. The reservoir lies upstream (-x) of the dam; the meadow and the village below it.
BED, WATER, CREST, MEADOW, VILLAGE, HILL = 0.15, 0.80, 1.00, 0.30, 0.40, 0.65
X_RES, X_DAM, X_MEADOW, X_VILLAGE = (-2.0, -0.6), (-0.6, -0.35), (-0.35, 1.0), (1.0, 2.0)
Z_HILL = 0.8  # the valley's hills run along both depth walls downstream of the dam


class Level:
    def __init__(self):
        self.terrain, self.parts, self.markers = [], [], {}

    def fill(self, lo, hi, material='sandstone'):
        self.terrain.append({'op': 'fill', 'min': [snap(v) for v in lo], 'max': [snap(v) for v in hi], 'material': material})

    def clear(self, lo, hi):
        self.terrain.append({'op': 'clear', 'min': [snap(v) for v in lo], 'max': [snap(v) for v in hi]})

    def ground(self, x0, x1, top, z0=-1.0, z1=1.0):
        self.fill((x0, 0, z0), (x1, top - H, z1), 'sandstone')
        self.fill((x0, top - H, z0), (x1, top, z1), 'kelp')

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


def pine(L, x, z, y, s=1.0):
    L.cyl((x, y + .1 * s, z), .025 * s, .1 * s, 'teak', name='pine trunk')
    for k, (r, hh) in enumerate(((.16, .12), (.12, .1), (.07, .08))):
        L.cone((x, y + (.26 + k * .12) * s, z), r * s, hh * s, .005, 'pine', name='pine boughs')


def cottage(L, x, z, y, roof='thatch', turn=0.0):
    q = yaw(turn)
    L.box((x, y + .1, z), (.13, .1, .1), 'plaster', q=q, name='cottage walls')
    # Two roof planes, pitched about the cottage's long axis (rotated with it).
    for side in (-1, 1):
        pitch = (math.cos(side * .35), math.sin(side * .35), 0, 0)
        qq = Quaternion(q) @ Quaternion(pitch)
        off = Quaternion(q) @ Vector((0, 0, side * .055))
        L.box((x + off.x, y + .23, z + off.z), (.15, .012, .075), roof, q=tuple(qq), name='cottage roof')
    door = Quaternion(q) @ Vector((.131, 0, 0))
    L.box((x + door.x, y + .06, z + door.z), (.004, .06, .03), 'teak', q=q, name='cottage door')
    chim = Quaternion(q) @ Vector((-.08, 0, .04))
    L.cyl((x + chim.x, y + .27, z + chim.z), .018, .045, 'stone', name='chimney')


def dam(L, rnd):
    """The dam: dressed stone voxels across the whole valley, the crest a walkway; a stone coping on each face and
    buttresses on the downstream face between the leak band's columns."""
    L.fill((X_DAM[0], 0, -1), (X_DAM[1], CREST, 1), 'terrain')
    for z in (-.85, -.45, .45, .85):
        L.fill((X_DAM[1], 0, z - .05), (X_DAM[1] + .1, MEADOW + .2, z + .05), 'terrain')
    # Moss and weathered blocks along both faces above the water line (scenery: render detail the editor addresses).
    z = -.95
    while z < .95:
        w = rnd.uniform(.06, .1)
        L.ell((X_DAM[1] + .012, CREST - .05, z), (.02, .035, w), rnd.choice(('stone', 'mossy')), name='coping stone')
        L.ell((X_DAM[0] - .012, CREST - .05, z), (.02, .035, w), rnd.choice(('stone', 'mossy')), name='coping stone')
        z += 2 * w + .01
    L.markers['dam'] = {'min': [X_DAM[0], 0, -1.0], 'max': [X_DAM[1], CREST, 1.0]}
    # Leaks open through the dam, two cells square, between the meadow and the water line, clear of the buttresses.
    L.markers['leaks'] = {'xMin': X_DAM[0], 'xMax': X_DAM[1], 'yMin': MEADOW + .05, 'yMax': WATER - .15, 'zMin': -.75, 'zMax': .75,
                          'size': 2 * H, 'avoidZ': [[z - .1, z + .1] for z in (-.85, -.45, .45, .85)]}


def valley(L, rnd):
    L.ground(*X_RES, BED)
    L.ground(*X_MEADOW, MEADOW)
    L.ground(*X_VILLAGE, VILLAGE)
    # The hills along both depth walls downstream, and a duck pond on the meadow that takes the first leaks.
    for z0, z1 in ((-1.0, -Z_HILL), (Z_HILL, 1.0)):
        L.ground(X_DAM[1], X_VILLAGE[1], HILL, z0, z1)
    L.clear((0.15, MEADOW - .15, -.7), (0.65, MEADOW, -.25))
    # The river inlet: a stone culvert in the upstream wall, its water falling into the reservoir.
    L.fill((-2.0, WATER + .05, -.2), (-1.85, CREST + .1, .2), 'terrain')
    L.clear((-2.0, WATER + .1, -.1), (-1.85, WATER + .2, .1))
    L.markers['inlet'] = {'center': [-1.9, WATER + .15, 0.0], 'radius': .05, 'velocity': [.9, -.2, 0]}
    L.markers['water'] = {'min': [X_RES[0], BED, -1.0], 'max': [X_RES[1], WATER, 1.0]}
    L.markers['village'] = {'min': [X_VILLAGE[0] + .05, VILLAGE, -Z_HILL + .05], 'max': [X_VILLAGE[1] - .05, VILLAGE + .1, Z_HILL - .05]}
    # Reeds round the pond, pebbles on the reservoir shore.
    for k in range(18):
        a = 2 * math.pi * k / 18
        L.cyl((.4 + .3 * math.cos(a), MEADOW + .05, -.475 + .26 * math.sin(a)), .006, .05, 'reed', name='reed')
    for _ in range(14):
        L.ell((rnd.uniform(-1.95, -.7), BED + .01, rnd.choice((-1, 1)) * rnd.uniform(.85, .97)), (.04, .02, .035), 'pebble', name='pebble')


def village(L, rnd):
    for x, z, roof, turn in ((1.25, -.55, 'thatch', 0), (1.25, .5, 'redroof', 0), (1.6, -.15, 'thatch', math.pi / 2),
                             (1.75, .45, 'redroof', 0), (1.75, -.6, 'thatch', 0)):
        cottage(L, x, z, VILLAGE, roof, turn)
    # A well and a flag on the green, so the flood line reads.
    L.cyl((1.45, VILLAGE + .04, .15), .05, .04, 'stone', name='well')
    L.box((1.45, VILLAGE + .13, .15), (.06, .006, .06), 'thatch', name='well roof')
    L.cyl((1.1, VILLAGE + .15, 0), .008, .15, 'oak', name='flag pole')
    L.box((1.14, VILLAGE + .26, 0), (.04, .025, .003), 'flag', name='flag')


def bub_yard(L):
    """Bub's shed on the meadow with the sandbag pile beside it."""
    x, z = .55, .55
    L.box((x, MEADOW + .1, z), (.12, .1, .1), 'plank', name='shed walls')
    L.box((x, MEADOW + .21, z), (.14, .012, .12), 'slate', q=(math.cos(.08), math.sin(.08), 0, 0), name='shed roof')
    L.markers['bub'] = {'p': [.05, MEADOW + .17, .3]}
    # Two cells (10 cm) between neighbouring bags: the brick pressure couples at most two dynamic bodies to one cell
    # (pmgBodyJ latches FAIL.UNSUPPORTED on a third), so a pile with sub-cell gaps fails once the flood reaches it.
    bags = []
    for i in range(3):
        for j in range(2):
            bags.append([.25 + i * .24, MEADOW + .045, .12 + j * .21])
    L.markers['sandbags'] = {'p': bags, 'size': [.14, .08, .11]}


def scenery(L, rnd):
    for x, z, s in ((-0.1, -.9, 1.0), (.4, .92, .9), (.85, -.9, 1.1), (1.3, .92, 1.0), (1.9, -.9, .9), (1.9, .9, 1.1), (-.2, .9, .8)):
        pine(L, x, z, HILL, s)
    # The gatehouse over the inlet: the waves come from its sluice.
    L.box((-1.92, CREST + .2, 0), (.08, .1, .16), 'stone', name='gatehouse')
    L.box((-1.92, CREST + .32, 0), (.1, .012, .18), 'slate', name='gatehouse roof')
    L.box((-1.83, WATER + .27, 0), (.01, .07, .13), 'iron', name='sluice')
    # A rail along the crest's downstream edge is left out: the crest is Bub's walkway.


def main():
    rnd = random.Random(11)
    L = Level()
    valley(L, rnd)
    dam(L, rnd)
    village(L, rnd)
    bub_yard(L)
    scenery(L, rnd)
    out = {'generator': 'tools/blender/dam_keeper.py', 'cell_m': H, 'extents_m': list(EXTENTS),
           'grades': {'bed': BED, 'water': WATER, 'crest': CREST, 'meadow': MEADOW, 'village': VILLAGE, 'hill': HILL},
           'terrain': L.terrain, 'parts': L.parts, 'markers': L.markers}
    path = os.path.join(ROOT, 'lib/games/dam-keeper/dam-keeper.generated.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, separators=(',', ':'))
        f.write('\n')
    print('wrote', path, len(L.parts), 'parts', len(L.terrain), 'terrain ops')
    build_blend(L)


# ---- Blender scene: Z-up conversion of the same parts ---------------------------------------------------------
C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
MATERIALS = {}


def material(color):
    key = tuple(round(c, 4) for c in color)
    if key not in MATERIALS:
        m = bpy.data.materials.new('valley %.2f %.2f %.2f' % key)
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
        bpy.ops.mesh.primitive_cube_add(size=2); scale = d
    elif kind == 'ellipsoid':
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=10, radius=1); scale = d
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
    o.data.materials.append(material(p['color']))
    for old in list(o.users_collection): old.objects.unlink(o)
    collection.objects.link(o)
    return o


def add_terrain(L, collection):
    """Preview-only blocks of the voxel terrain (the game's valley is the JSON's voxel operations, not this mesh)."""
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


def add_water(L, collection):
    lo, hi = Vector(L.markers['water']['min']), Vector(L.markers['water']['max'])
    bpy.ops.mesh.primitive_cube_add(size=2)
    o = bpy.context.object
    half = (hi - lo) / 2
    for v in o.data.vertices: v.co = C @ Vector((v.co.x * half.x, v.co.y * half.y, v.co.z * half.z))
    o.location = C @ ((lo + hi) / 2)
    o.name = 'reservoir water (preview)'
    m = bpy.data.materials.new('water preview'); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (.2, .45, .5, 1); b.inputs['Roughness'].default_value = .05
    b.inputs['Transmission Weight'].default_value = .9; b.inputs['IOR'].default_value = 1.333
    o.data.materials.append(m)
    for old in list(o.users_collection): old.objects.unlink(o)
    collection.objects.link(o)


def build_blend(L):
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1 backups beside the source
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete(use_global=False)
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    col = bpy.data.collections.new('Dam Keeper')
    bpy.context.scene.collection.children.link(col)
    props = [add_part(p, col) for p in L.parts]
    add_terrain(L, col)
    add_water(L, col)
    os.makedirs(os.path.join(ROOT, 'public/assets/dam-keeper'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'assets/dam-keeper'), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in props: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, 'public/assets/dam-keeper/valley-props.glb'), use_selection=True, export_format='GLB')
    bpy.ops.object.camera_add(location=(2.6, -5.4, 3.4))
    cam = bpy.context.object
    cam.rotation_euler = (Vector((-0.2, 0, 0.45)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.lens = 36
    bpy.context.scene.camera = cam
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 5))
    sun = bpy.context.object
    sun.data.energy = 4.0; sun.data.color = (1, .9, .75); sun.rotation_euler = (math.radians(40), math.radians(20), math.radians(-35))
    world = bpy.context.scene.world or bpy.data.worlds.new('World')
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (.55, .68, .85, 1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = .8
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, 'assets/dam-keeper/dam-keeper.blend'))
    if RENDER:
        s = bpy.context.scene
        s.render.engine = 'CYCLES'; s.cycles.samples = SAMPLES; s.cycles.device = 'CPU'
        s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = 1280, 760, 100
        s.render.image_settings.file_format = 'PNG'
        s.render.filepath = os.path.join(ROOT, 'public/assets/dam-keeper/preview.png')
        bpy.ops.render.render(write_still=True)


main()
