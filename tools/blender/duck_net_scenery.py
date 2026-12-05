"""Woodland duck race. Run Blender in background with --python-exit-code 1.
Default builds editable sources, GLBs, FVX, placement metadata and three CPU
Cycles references. Use -- --reference-only to rebuild the stills independently.
All modelling coordinates below are metres in the gameplay frame (Y up).
"""
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from math import cos, sin, tau

ROOT = Path(__file__).resolve().parents[2]
EXPORT = ROOT / 'public/assets/duck-net'
SOURCE = ROOT / 'assets/duck-net/woodland-brook.blend'
METADATA = ROOT / 'lib/core/imported-assets/metadata/duck-net-woodland.json'
SCRATCH = Path.home() / 'code/me/fluid-scratch/games/scenes/duck-net'
GAME = json.loads((ROOT / 'lib/games/duck-net/duck-net.generated.json').read_text())
LEVELS = GAME['levels']
CREEK = LEVELS[0]['markers']['creek']
CELL = GAME['cell_m']
HX, _, HZ = (n / 2 for n in GAME['extents_m'])
SUN = [-.54, .74, -.40]
rng = random.Random(5169)
assets = {}
bake_inputs = {}
instances = []
materials = {}


def blender(p):
    return Vector((p[0], -p[2], p[1]))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def periodic_noise(seed, size=256):
    """Band-limited tileable noise, with identical values across tile borders."""
    noise = np.random.default_rng(seed).normal(size=(size, size))
    freq = np.fft.fftfreq(size) * size
    spectrum = np.fft.fft2(noise)
    def octave(band):
        field = np.fft.ifft2(spectrum * np.exp(-(freq[:, None]**2 + freq**2) / band**2)).real
        return field / field.std()
    return octave(4), octave(23), octave(78)


def image(name, pixels, color):
    n = pixels.shape[0]
    im = bpy.data.images.new(name, n, n, alpha=False)
    im.colorspace_settings.name = 'sRGB' if color else 'Non-Color'
    rgba = np.ones((n, n, 4), dtype='float32')
    rgba[:, :, :3] = np.clip(pixels, 0, 1)
    im.pixels.foreach_set(rgba.ravel())
    im.pack()
    return im


def material(name, dark, light, rough, relief, seed, grain=False):
    """Separate albedo, roughness and tangent normals, all exported by glTF."""
    large, medium, grit = periodic_noise(seed)
    if grain:
        yy, xx = np.indices(large.shape)
        medium = .35 * medium + .9 * np.sin(tau * yy / 11 + large * 2 + np.sin(tau * xx / 256))
    pattern = np.clip(.52 + large * .18 + medium * .13 + grit * .075, 0, 1)
    tint = np.array(dark) + (np.array(light) - dark) * pattern[:, :, None]
    bump = (medium * .45 + grit * .22 + large) * relief
    nx = np.roll(bump, 1, axis=1) - np.roll(bump, -1, axis=1)
    ny = np.roll(bump, 1, axis=0) - np.roll(bump, -1, axis=0)
    normal = np.stack([nx, ny, np.ones_like(nx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value = rough
    for label, pixels, socket in [('Pigment', tint, 'Base Color'),
                                  ('Surface', np.clip(rough + .09 * large + .045 * grit, .05, 1)[:, :, None], 'Roughness'),
                                  ('Relief', normal * .5 + .5, 'Normal')]:
        tex = tree.nodes.new('ShaderNodeTexImage')
        tex.image = image(name + ' ' + label, pixels, socket == 'Base Color')
        output = tex.outputs['Color']
        if socket == 'Normal':
            convert = tree.nodes.new('ShaderNodeNormalMap')
            tree.links.new(output, convert.inputs['Color'])
            output = convert.outputs['Normal']
        tree.links.new(output, bs.inputs[socket])
    materials[name] = mat


def mesh(name, vertices, faces, palette, indices=None, smooth=True, texel=.24):
    data = bpy.data.meshes.new(name)
    data.from_pydata([blender(p) for p in vertices], [], faces)
    data.update()
    for m in palette:
        data.materials.append(materials[m])
    if indices is not None:
        data.polygons.foreach_set('material_index', indices)
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(data)
    bm.free()
    data.update()
    uv = data.uv_layers.new(name='Metres')
    for f in data.polygons:
        f.use_smooth = smooth
        axis = max(range(3), key=lambda a: abs(f.normal[a]))
        a, b = [(1, 2), (0, 2), (0, 1)][axis]
        for loop in f.loop_indices:
            v = data.vertices[data.loops[loop].vertex_index].co
            uv.data[loop].uv = (v[a] / texel, v[b] / texel)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def rings(name, sections, palette, mat_at=lambda i, j: 0, cyclic=False, texel=.16):
    count, steps = len(sections), len(sections[0])
    faces, ids = [], []
    for i in range(count if cyclic else count - 1):
        for j in range(steps):
            k, n = (i + 1) % count, (j + 1) % steps
            faces.append((i*steps+j, i*steps+n, k*steps+n, k*steps+j))
            ids.append(mat_at(i, j))
    if not cyclic:
        faces += [tuple(reversed(range(steps))), tuple(range((count-1)*steps, count*steps))]
        ids += [0, 0]
    return mesh(name, [p for row in sections for p in row], faces, palette, ids, texel=texel)


def tube(name, path, radii, mat, cyclic=False, sides=10):
    sections = []
    for i, p in enumerate(path):
        previous = path[i-1] if i or cyclic else p
        after = path[(i+1) % len(path)] if i+1 < len(path) or cyclic else p
        axis = (Vector(after)-Vector(previous)).normalized()
        u = axis.cross(Vector((0, 1, 0)) if abs(axis.y) < .94 else Vector((0, 0, 1))).normalized()
        v = axis.cross(u)
        sections.append([Vector(p)+float(radii[i])*(u*cos(tau*j/sides)+v*sin(tau*j/sides)) for j in range(sides)])
    return rings(name, sections, [mat], cyclic=cyclic, texel=.08)


def asset(slug, label, cell, objects, surface):
    key = 'brook-' + slug
    bpy.ops.object.select_all(action='DESELECT')
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    path = EXPORT / (key + '.glb')
    bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True,
                              export_format='GLB', export_yup=True, export_extras=False)
    bake_inputs[key] = [hashlib.sha256(path.read_bytes()).hexdigest(), cell]
    collection = bpy.data.collections.new(label)
    for obj in objects:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        collection.objects.link(obj)
    # Asset collections survive save/load independently of level visibility.
    collection.use_fake_user = True
    assets[key] = (collection, surface, dict(id=key, name=label, mesh=key+'.glb', volume=key+'.fvx.gz',
                                             cellSize=cell, bandCells=2))
    return key


def place(key, position=(0, 0, 0), yaw=0, levels=(1, 2, 3)):
    instances.append(dict(asset=key, position=list(position), yaw=yaw, levels=list(levels),
                          surface=assets[key][1]))


def boulder_fill(op):
    # The common foundation, bank strips and weir span an axis of the creek.
    return all(op['max'][axis] - op['min'][axis] < 2*CREEK['halfWidth']-.001 for axis in [0, 2])


base_fills = [op for op in LEVELS[0]['terrain'] if not boulder_fill(op)]
for level in LEVELS:
    if [op for op in level['terrain'] if not boulder_fill(op)] != base_fills:
        raise ValueError('The creek foundation changed between levels; author a separate bed')
    if any(op['op'] != 'fill' for op in level['terrain']):
        raise ValueError('Unknown creek terrain operation')


def duck(stone):
    palette = ['Banded schist','River gravel','Wet jet'] if stone else ['Butter yellow','Tangerine','Wet jet']
    def lobe(name, profile, mat, lift=0):
        rows = []
        for x,h,zr,yr in profile:
            rows.append([(x,h+yr*sin(tau*j/32),zr*cos(tau*j/32)+lift) for j in range(32)])
        return rings(name,rows,[mat],texel=.036)
    body = lobe('Upturned tail and full breast',[
        (-.044,.001,.001,.001),(-.041,-.001,.009,.006),(-.035,-.009,.019,.012),
        (-.025,-.011,.030,.019),(-.013,-.012,.035,.021),(.003,-.013,.034,.021),
        (.018,-.013,.028,.019),(.030,-.011,.018,.015),(.034,-.008,.007,.009)],palette[0])
    head = lobe('Cheeks and domed crown',[(.001,.012,.003,.005),(.005,.014,.012,.014),
        (.013,.015,.018,.019),(.021,.016,.019,.018),(.028,.015,.016,.015),
        (.033,.013,.009,.01),(.034,.012,.004,.006)],palette[0])
    bill = lobe('Spoon bill',[(.025,.008,.008,.004),(.032,.008,.013,.005),
        (.040,.008,.012,.004),(.045,.009,.005,.002)],palette[1])
    objects = [body,head,bill]
    for sign in [-1,1]:
        objects.append(lobe('Wing relief',[(-.033,-.005,.001,.001),(-.026,-.006,.004,.005),
            (-.016,-.010,.006,.008),(-.005,-.013,.005,.01),(.007,-.014,.002,.004)],palette[0],sign*.031))
        objects.append(lobe('Inset eye',[(.020,.020,.001,.001),(.023,.020,.0026,.003),
            (.026,.020,.001,.001)],palette[2],sign*.0167))
    return asset('stone-duck' if stone else 'rubber-duck','Carved stone duck' if stone else 'Bathing duck',
                 .0014,objects,'stone' if stone else 'organic')


def pole():
    objects = []
    sections = []
    for x,r in [(-.3,.009),(-.298,.015),(-.29,.017),(-.21,.017),(-.16,.014),
                (.12,.013),(.285,.014),(.298,.012),(.30,.008)]:
        sections.append([(x, r*cos(tau*j/20), r*sin(tau*j/20)) for j in range(20)])
    objects.append(rings('Worn ash pole',sections,['Honey willow'],texel=.10))
    for start in [-.278,.247]:
        path = [(start+.039*i/160,.0151*cos(tau*i/16),.0151*sin(tau*i/16)) for i in range(161)]
        objects.append(tube('Waxed linen whipping',path,[.0023]*len(path),'Bark willow',sides=6))
    return asset('net-pole','Ash net pole with linen whipping',.0027,objects,'wood')


# Composition landmarks are fractions of the approved 16:9 frame. Converting
# them to world coordinates at authoring time preserves their depth and volume
# when the player orbits the creek.
LAYOUT_CAMERA = dict(azimuth_rad=.61, elevation_rad=.72, distance_m=3.24, tanHalfFov=.226,
              target_m=dict(x=.055, y=.71, z=.065))


CAMERA = dict(azimuth_rad=.41, elevation_rad=.62, distance_m=3.70, tanHalfFov=.187,
              target_m=dict(x=.09,y=.78,z=-.078))


def landmark(u, v, height, camera=LAYOUT_CAMERA):
    a, e, d = camera['azimuth_rad'], camera['elevation_rad'], camera['distance_m']
    back = Vector((sin(a)*cos(e),sin(e),cos(a)*cos(e)))
    right = Vector((cos(a),0,-sin(a)))
    up = back.cross(right)
    eye = Vector(tuple(camera['target_m'][k] for k in 'xyz')) + back*d
    f = camera['tanHalfFov']
    ray = right*((u-.5)*2*f*16/9) - up*((v-.5)*2*f) - back
    return eye+ray*((height-eye.y)/ray.y)


def ease(x):
    u = min(1,max(0,x))
    return u*u*(3-2*u)


def dry_height(x,z):
    bank = CREEK['bank']
    outer = max(0, abs(z)-HZ, abs(x)-HX)
    hill = .04*sin(2*x+z)+.047*cos(2*z-x)+.018*sin(4*x+3*z)
    if x > CREEK['falls_x']:
        # Wet pebble beach along the plunge pool; the far hillside rises far
        # beyond the pool. The shore touches the initial liquid at its edge.
        lake = .04+.17*ease(outer/.15)+.49*ease((outer-.13)/.93)
        forest = bank + hill*ease(outer/.58)
        rounded_corner = ease((abs(z)-HZ)/.31)*ease((1.33-x)/.6)
        return (lake+hill*ease(outer/.55))*(1-rounded_corner)+forest*rounded_corner
    return bank + hill*ease(outer/.58)


def creek_height(x,z):
    lip = CREEK['falls_x']
    w = CREEK['halfWidth']
    edge = .009*sin(9*x)+.005*sin(23*x+1.4)
    across = abs(z)-w-edge
    cut = ease((across+.009)/.019)
    bed = CREEK['bed']+.08*ease((x-(lip-2*CELL)+.006)/.013)
    detail = .003*cos(9*x-5*z)+.002*sin(28*x+11*z)
    upper = bed*(1-cut) + dry_height(min(x,lip),z)*cut
    waterfall = ease((x-lip+.009)/.019)
    if x>lip+.011:
        return dry_height(x,z)+detail
    return upper*(1-waterfall) + (dry_height(lip+.022,z)+detail)*waterfall + detail*(1-waterfall)


def ground():
    # One manifold surface. Shared vertices cross every joint between soil,
    # stone, waterbed and surrounding terrain, including the plunge pool.
    xs = sorted({round(float(x),5) for x in [*np.arange(-3.5,3.62,.082),
               *[CREEK['falls_x']+d for d in [-.105,-.086,-.076,-.023,-.009,0,.009,.023]],
               -HX,HX,HX+.07,HX+.15]})
    zs = sorted({round(float(z),5) for z in [*np.arange(-3.3,3.21,.082),
               *[sg*(CREEK['halfWidth']+d) for sg in [-1,1] for d in [-.037,-.016,0,.016,.036]],
               -HZ,HZ,-HZ-.08,HZ+.08]})
    nx,nz=len(xs),len(zs)
    verts=[(x,creek_height(x,z),z) for z in zs for x in xs]
    faces=[];ids=[]
    for j in range(nz-1):
        for i in range(nx-1):
            k=j*nx+i
            face=(k,k+nx,k+nx+1,k+1)
            heights=[verts[h][1] for h in face]
            h=sum(heights)/4
            m=0 if h<.57 else 1 if min(heights)<.678 else 2
            if (xs[i]>.73 and h>.162) or (abs(zs[j])>HZ+.085 and h>.55): m=2
            faces.append(face);ids.append(m)
    rim=[*range(nx),*[j*nx+nx-1 for j in range(1,nz)],*range(nx*nz-2,nx*(nz-1)-1,-1),
         *[j*nx for j in range(nz-2,0,-1)]]
    start=len(verts)
    verts += [(verts[k][0],-.07,verts[k][2]) for k in rim]
    for j,k in enumerate(rim):
        n=(j+1)%len(rim)
        faces.append((k,rim[n],start+n,start+j));ids.append(1)
    faces.append(tuple(reversed(range(start,len(verts)))));ids.append(1)
    return mesh('Continuous eroded streambed and garden earth',verts,faces,
                ['River gravel','Banded schist','Ochre earth'],ids,texel=.53)


def slab(name,p,rx,rz,h,a,colour,roundness=.70):
    # Hand-split slate slabs have a sheared waist and a chamfered upper edge.
    n=rng.choice([8,9,10])
    angles=[tau*(j+rng.uniform(-.17,.17))/n for j in range(n)]
    uneven=[rng.uniform(.88,1.09) for _ in angles]
    dz=[rng.uniform(-.075,.075)*h for _ in angles]
    rows=[]
    for y,scale,shear in [(-.60,.72,-.09),(-.42,1,-.06),(.12,1,.025),(.39,.93,.08),(.51,.72,.10)]:
        row=[]
        for j,b in enumerate(angles):
            xx=rx*(scale*uneven[j]*math.copysign(abs(cos(b))**roundness,cos(b))+shear)
            zz=rz*scale*uneven[j]*math.copysign(abs(sin(b))**roundness,sin(b))
            row.append((p[0]+xx*cos(a)-zz*sin(a),p[1]+h*y+dz[j],p[2]+xx*sin(a)+zz*cos(a)))
        rows.append(row)
    obj=rings(name,rows,[colour],texel=.56)
    for f in obj.data.polygons:f.use_smooth=False
    return obj


def cushion(p,rx,rz,h,seed):
    # A single scalloped silhouette, grouped into broad lobes of velvet moss.
    ph=seed*.781
    rows=[]
    for y,sc in [(-.45,.62),(-.30,.95),(.02,1),(.35,.85),(.55,.56),(.64,.16)]:
        ring=[]
        for j in range(36):
            a=tau*j/36
            lobes=1+.083*sin(5*a+ph)+.046*sin(9*a-ph)
            ring.append((p[0]+rx*sc*lobes*cos(a),p[1]+h*(y+.108*sc*sin(5*a+ph)+.07*sc*cos(3*a)),
                         p[2]+rz*sc*lobes*sin(a)))
        rows.append(ring)
    return rings('Pincushion moss',rows,['Moss and leaf mould'],texel=.38)


def blade(p,a,length,height,width,mat,hook=.18):
    # Folded leaf blades curl away from the plant heart. Four vertices per
    # section give the leaf a solid underside and midrib at every scale.
    direction=Vector((cos(a),0,sin(a)));side=Vector((-sin(a),0,cos(a)))
    rows=[]
    for t in np.linspace(0,1,10):
        root=Vector(p)+direction*(length*t**1.25)+Vector((0,height*(1.98*t-(.72+hook)*t*t),0))
        radius=width*(.035+.965*sin(math.pi*(.08+.92*t))**.72)
        rows.append([root+side*radius,root+Vector((0,.003+.45*radius,0)),
                     root-side*radius,root-Vector((0,.002+.30*radius,0))])
    return rings('Folded lanceolate leaf',rows,[mat],texel=.17)


def tuft(p,scale,phase=0,bloom=False):
    fronds=[]
    for i in range(13):
        a=phase+2.39996*i+rng.uniform(-.19,.19)
        outer=i<8
        le=scale*rng.uniform(.72,1.1)*(.52 if not outer else 1)
        fronds.append(blade(p,a,le,scale*(1.02 if outer else 1.41),
                            scale*rng.uniform(.145,.205),'Sedge tips' if i%3 else 'Fern green',.23 if outer else -.01))
    if bloom:
        for dx,dz in [(-.027,-.017),(.064,.009),(.028,.035)]:
            q=Vector(p)+Vector((dx,.24+dx*.5,dz))
            fronds.append(tube('Arching flower stalk',[p,Vector(p)+Vector((dx*.6,.11,dz*.7)),q],
                              [.005,.0048,.004],'Fern green',sides=7))
            cup=[]
            for height,radius in [(0,.006),(-.009,.016),(-.023,.020),(-.036,.018),(-.042,.012)]:
                cup.append([q+Vector((radius*cos(a),height+.005*cos(5*a),radius*sin(a)))
                            for a in (tau*j/20 for j in range(20))])
            fronds.append(rings('Lobed ivory flower bell',cup,['Ramson ivory']))
    return fronds


def bracken(p,scale,phase):
    parts=[]
    for j in range(5):
        a=phase+j*2.4
        le=scale*rng.uniform(.74,1.18)
        d=Vector((cos(a),0,sin(a)))
        path=[]
        for i in range(13):
            t=i/12
            b=Vector(p)+d*(t*le)+Vector((0,le*(1.95*t-1.54*t*t),0))
            path.append(b)
            if 1<i<12:
                for side in (-1,1):
                    parts.append(blade(b,a+side*(1.0-.32*t),le*.31*(1-t*.83),
                                       le*.10*(1-t),le*.054*(1-.73*t),'Fern green' if j%2 else 'Sedge tips'))
        parts.append(tube('Bracken rachis',path,[.0045*(1-i/16) for i in range(13)],'Sedge tips',sides=6))
    return parts


def branch(name,path,widths,palette='Bark willow'):
    # Parallel-transport an oval, fluted section along each crotch and root.
    pts=[Vector(p) for p in path];samples=[];radii=[]
    for i in range(len(pts)-1):
        p0,p1,p2,p3=pts[max(0,i-1)],pts[i],pts[i+1],pts[min(i+2,len(pts)-1)]
        for t in np.arange(0,1,.20):
            samples.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
            radii.append(widths[i]*(1-t)+widths[i+1]*t)
    samples.append(pts[-1]);radii.append(widths[-1]);rows=[];side=Vector((.9,0,.3))
    for i,p in enumerate(samples):
        along=(samples[min(len(samples)-1,i+1)]-samples[max(0,i-1)]).normalized()
        side=(side-along*along.dot(side)).normalized();up=along.cross(side)
        rows.append([p+(side*cos(a)*1.10+up*sin(a))*(radii[i]*(1+.065*sin(5*a+.027*i)))
                     for a in [tau*j/16 for j in range(16)]])
    return rings(name,rows,[palette],texel=.74)


def alder():
    base=landmark(.751,.165,.73)
    def pt(x,y,z):
        xx = base.x+x*1.5
        zz = min(-CREEK['halfWidth']-.025,base.z+z*1.24)
        return Vector((xx,creek_height(xx,zz)+y,zz))
    parts=[branch('Twin alder trunk',[pt(.03,-.08,.0),pt(.025,.20,0),pt(.09,.5,-.055),
                                     pt(.15,.89,-.09),pt(.08,1.28,-.12)],
                  [.22,.226,.189,.145,.106])]
    for move,rad in [([(-.14,.15,.03),(-.31,.16,.09),(-.46,.095,.29),(-.63,-.01,.40)],.127),
                     ([(-.085,.18,.12),(-.23,.19,.29),(-.26,.105,.50),(-.44,-.025,.63)],.125),
                     ([(.065,.17,.14),(.015,.155,.35),(-.049,.142,.55),(.045,-.02,.78)],.130),
                     ([(.10,.12,.12),(.19,.06,.22),(.235,.038,.33),(.263,-.02,.44)],.088),
                     ([(.12,.12,-.08),(.29,.06,-.13),(.41,.02,-.09),(.51,-.03,-.12)],.085)]:
        coords=[pt(.06,.44,-.02),*[pt(*v) for v in move]]
        parts.append(branch('Swept exposed alder root',coords,[rad*1.10,rad*.84,rad*.62,rad*.37,rad*.11]))
        p=coords[2]
        tip=p+Vector((-.135,0,.18));tip.z=min(tip.z,-CREEK['halfWidth']-.035)
        tip.y=creek_height(tip.x,tip.z)-.036
        parts.append(branch('Fork of root',[p,p.lerp(tip,.48)+Vector((0,.018,0)),tip],
                            [rad*.48,rad*.31,.009]))
    # A young tree grows continuous buttresses at the root collar. Fuse the
    # sculpt and relax the crotches before exporting its watertight surface.
    bpy.ops.object.select_all(action='DESELECT')
    for obj in parts:obj.select_set(True)
    trunk=parts[0];bpy.context.view_layer.objects.active=trunk
    bpy.ops.object.join()
    trunk.data.remesh_voxel_size=.010
    bpy.ops.object.voxel_remesh()
    relax=trunk.modifiers.new('Soften root junctions','SMOOTH');relax.factor=.67;relax.iterations=4
    bpy.ops.object.modifier_apply(modifier=relax.name)
    reduce=trunk.modifiers.new('Preserve the sculpted contour','DECIMATE');reduce.ratio=.45
    bpy.ops.object.modifier_apply(modifier=reduce.name)
    trunk.data.materials.clear();trunk.data.materials.append(materials['Bark willow'])
    uv=trunk.data.uv_layers.active or trunk.data.uv_layers.new(name='Bark in metres')
    for face in trunk.data.polygons:
        face.use_smooth=True
        axis=max(range(3),key=lambda a:abs(face.normal[a]))
        a,b=[(1,2),(0,2),(0,1)][axis]
        for k in face.loop_indices:
            q=trunk.data.vertices[trunk.data.loops[k].vertex_index].co
            uv.data[k].uv=(q[a]/.72,q[b]/.72)
    return [trunk]


def canopy():
    # Screen-space guide points set the bough's arc, with real spatial depth
    # for the leaves to overlap and cast patterned shadows onto the bank.
    pts=[landmark(u,v,h) for u,v,h in [(-.07,.53,1.05),(-.009,.34,1.12),(.062,.201,1.18),
                                       (.14,.112,1.21),(.177,-.025,1.28)]]
    parts=[branch('Upstream framing bough',pts,[.069,.064,.047,.032,.017])]
    for u,v in [(.00,.04),(.055,-.011),(.125,.028),(.20,-.018),(.24,-.025),(.9,-.022),(.99,.017)]:
        tip=landmark(u,v,1.24+rng.uniform(-.05,.06))
        for j in range(7):
            a=rng.random()*tau
            b=tip+Vector((.083*cos(a),rng.uniform(-.018,.024),.056*sin(a)))
            parts.append(blade(b,a,.093+rng.random()*.047,-.06,.048,'Fern green' if j%3 else 'Sedge tips'))
    # The same upstream tree shades the collecting bank. This crown sits
    # above the play frame and casts leaf-sized patches of direct light.
    twig=[(-1.60,1.70,-.34),(-1.40,1.70,-.24),(-1.20,1.72,-.12),(-.98,1.72,-.06)]
    parts.append(branch('Overhead limb',twig,[.039,.033,.027,.012]))
    for n in range(9):
        t=n/8;p=Vector(twig[0]).lerp(Vector(twig[-1]),t)
        end=p+Vector((rng.uniform(-.08,.08),.04,rng.uniform(-.21,.19)))
        parts.append(branch('Leaf spur',[p,end],[.011,.005]))
        for j in range(7):
            a=tau*j/7+rng.uniform(-.24,.24)
            parts.append(blade(end,a,rng.uniform(.08,.14),-.052,rng.uniform(.029,.047),'Fern green' if j%3 else 'Sedge tips'))
    return parts


def collecting_basket(diameter,height,slug):
    r=diameter*.5;parts=[]
    def outline(t):return r*(.64+.30*t+.06*sin(math.pi*t))
    # A basket is hollow. Each ribbon crosses in front of alternating stakes
    # and returns behind them on the next course.
    for i in range(8):
        t=(i+.5)/8
        rows=[]
        for j in range(180):
            a=tau*j/180;k=outline(t)+r*.028*cos(10*a+i*math.pi)
            rows.append([((k+r*.024*cos(b))*cos(a),height*(.044+.45*t+.034*sin(b)),
                          (k+r*.024*cos(b))*sin(a)) for b in [tau*l/8 for l in range(8)]])
        parts.append(rings('Wide willow weaver',rows,['Warm willow' if i%3==1 else 'Honey willow'],cyclic=True))
    for j in range(20):
        a=tau*j/20
        rows=[]
        for t in np.linspace(0,1,33):
            k=outline(t)-.036*r*cos(math.pi*(8*t-.5)+j*math.pi)
            rows.append([((k+.024*r*cos(b))*cos(a)-.076*r*sin(b)*sin(a),height*(.034+.46*t),
                          (k+.024*r*cos(b))*sin(a)+.076*r*sin(b)*cos(a)) for b in [tau*l/8 for l in range(8)]])
        parts.append(rings('Upright willow splint',rows,['Honey willow']))
    for phase in [0,math.pi]:
        path=[]
        for j in range(210):
            a=tau*j/210;twist=phase+26*a;k=outline(1)+.031*r*cos(twist)
            path.append((k*cos(a),height*.508+.031*r*sin(twist),k*sin(a)))
        parts.append(tube('Braided lip',path,[.038*r]*len(path),'Honey willow',True,8))
    # An arched bow lies in the vertical X/Y plane, broadside to the camera.
    path=[];a=-.64
    for t in np.linspace(0,math.pi,75):
        x=.89*r*cos(t)
        path.append((x*cos(a)-.10*r*sin(t)*sin(a),height*(.48+.51*sin(t)**.78),
                     x*sin(a)-.52*r*sin(t)*cos(a)))
    parts.append(tube('High sprung willow bow',path,[.068*r]*len(path),'Honey willow'))
    for j in range(10):
        t=math.pi*(j+.55)/10
        p=Vector(path[round(t/math.pi*74)])
        along=(Vector(path[min(74,round(t/math.pi*74)+1)])-p).normalized()
        side=along.cross(Vector((0,0,1))).normalized();up=along.cross(side)
        knot=[p+(side*cos(v)+up*sin(v))*.066*r for v in np.arange(0,tau,tau/12)]
        parts.append(tube('Binding on bow',knot,[r*.013]*len(knot),'Warm willow',True,6))
    parts.append(rings('Woven basket sole',[[(.665*r*cos(tau*j/48),y,.665*r*sin(tau*j/48))
                                             for j in range(48)] for y in [0,.054*height]],['Warm willow']))
    return asset(slug,'Willow gathering basket '+slug,diameter/78,parts,'wood')


def build():
    palette=[
        ('River gravel',(.22,.50,.45),(.31,.56,.49),.64,.035,3),
        ('Banded schist',(.295,.34,.39),(.47,.50,.54),.70,.045,4),
        ('Blue slate',(.29,.35,.41),(.45,.48,.55),.67,.046,18),
        ('Silver slate',(.40,.43,.46),(.53,.54,.56),.63,.038,19),
        ('Moss and leaf mould',(.41,.49,.09),(.64,.67,.15),.86,.075,5),
        ('Ochre earth',(.59,.355,.195),(.72,.46,.26),.84,.035,27),
        ('Warm willow',(.58,.34,.15),(.73,.46,.23),.55,.04,31),
        ('Copper leaf',(.69,.305,.08),(.91,.53,.18),.71,.045,28),
        ('Honey willow',(.62,.36,.15),(.82,.54,.24),.56,.04,7,True),
        ('Bark willow',(.43,.235,.12),(.67,.40,.20),.76,.033,8,True),
        ('Fern green',(.24,.395,.10),(.43,.56,.17),.70,.04,9),
        ('Sedge tips',(.47,.565,.13),(.68,.72,.24),.67,.045,10),
        ('Ramson ivory',(.82,.80,.66),(.98,.94,.81),.53,.04,11),
        ('Butter yellow',(.95,.71,.055),(1,.86,.13),.32,.025,12),
        ('Tangerine',(.81,.22,.025),(.97,.42,.07),.36,.025,13),
        ('Wet jet',(.037,.039,.030),(.095,.095,.075),.21,.03,14)]
    for args in palette:material(*args)
    place(asset('creek','Alder beck, soil and jade gravel',.030,[ground()],'stone'))
    for level in LEVELS:
        objects=[]
        for op in level['terrain']:
            if boulder_fill(op):
                lo,hi=np.array(op['min']),np.array(op['max']);p=(lo+hi)/2
                h=hi[1]-lo[1]
                objects.append(slab('Stream-worn boulder',p,(hi[0]-lo[0])*.49,(hi[2]-lo[2])*.49,h,0,'Blue slate',.32))
        place(asset('stones-'+str(level['number']),'Bedrock for level '+str(level['number']),.008,objects,'stone'),
              levels=[level['number']])

    # The far bank steps down through visible rock and moss; stone courses
    # differ in size and angle at every joint along the 56 cm channel.
    for bank in [-1,1]:
        stones=[];plants=[];x=-1.72
        while x<CREEK['falls_x']-.09:
            length=min(rng.uniform(.13,.25),CREEK['falls_x']-x)
            z=bank*(CREEK['halfWidth']+.061+.007*sin(11*x))
            p=(x+length/2,.668+rng.uniform(-.008,.007),z)
            stones.append(slab('Jointed waterside ledge',p,length*.54,.065,.12,rng.uniform(-.035,.035),
                               rng.choice(['Banded schist','Silver slate','Blue slate']),.46))
            x+=length
        # Wear at the weir and a sequence of overlapping velvet cushions.
        layout=([(-1.54,.45,.20,.12),(-1.20,.46,.23,.15),(-1.01,.43,.11,.12),(-.67,.47,.15,.09),
                 (.24,.45,.22,.145),(.49,.40,.19,.14),(.67,.46,.13,.14)] if bank<0 else
                [(-1.46,.42,.18,.13),(-1.29,.44,.17,.115),(.19,.42,.17,.10),(.49,.47,.125,.10),
                 (.63,.62,.12,.10),(.13,1.05,.19,.12),(-.67,.96,.21,.16)])
        for n,(x,z,rx,rz) in enumerate(layout):
            z*=bank;y=creek_height(x,z)
            stones.append(slab('Mossy slate outcrop',(x,y+.015,z),rx,rz,.124,rng.uniform(-.22,.22),'Blue slate',.55))
            plants.append(cushion((x-.019,y+.076,z),rx*.97,rz*.98,.10,n+4))
            if n%2==0:
                plants.append(cushion((x+rx*.65,y+.048,z+bank*.045),rx*.59,rz*.82,.085,n+22))
        place(asset('south-rock' if bank>0 else 'north-rock','Near-bank stone' if bank>0 else 'Far-bank stone',
                    .012,stones,'stone'))
        place(asset('south-moss' if bank>0 else 'north-moss','Near-bank moss' if bank>0 else 'Far-bank moss',
                    .012,plants,'foliage'))

    for side,coords in [('near',[(.47,.925,.17,'bell'),(-.012,.88,.20,'grass'),(.86,1.12,.20,'fern')]),
                        ('far',[(.365,.223,.183,'grass'),(.849,.427,.178,'grass'),(.925,.26,.245,'fern'),
                                (.155,.123,.177,'fern'),(.54,.075,.16,'fern')])]:
        parts=[]
        for u,v,size,kind in coords:
            q=landmark(u,v,.72,CAMERA)
            if side=='far':
                q.z=min(-.38,q.z)
                if kind=='grass': q.x=min(CREEK['falls_x']-.07,q.x)
                if u>.89: q.z=min(q.z,-1.56)
            if side=='near':q.z=max(.36,q.z)
            q.y=creek_height(q.x,q.z)-.010
            parts.extend(bracken(q,size,rng.random()*tau) if kind=='fern' else tuft(q,size,rng.random()*tau,kind=='bell'))
        place(asset(side+'-herbs',side.title()+' bank sedges and bracken',.0045,parts,'foliage'))

    place(asset('alder-roots','The divided alder',.012,alder(),'wood'))
    place(asset('canopy-bough','Overhanging alder leaves',.009,canopy(),'foliage'))
    woodland=[]
    for i,(x,z,rx,rz) in enumerate([(-1.46,-.86,.34,.18),(-1.02,-1.09,.29,.19),(-.70,-.86,.19,.14),
            (-.31,-1.28,.28,.18),(.10,-1.56,.33,.16),(.38,-1.54,.17,.20),(.71,-1.32,.22,.15),
            (.82,-1.06,.23,.16),(.98,-1.23,.19,.15),(-1.75,.57,.21,.12),(-1.03,1.02,.24,.19)]):
        y=creek_height(x,z)
        woodland.append(cushion((x,y+.026,z),rx,rz,.088,i+61))
        woodland.append(cushion((x+rx*.71,y+.016,z+.055),rx*.62,rz*.8,.077,i+19))
    place(asset('woodland-moss','Alder grove moss floor',.014,woodland,'foliage'))
    litter=[]
    for u,v in [(.04,.94),(.41,.91),(.311,.74),(.092,.66),(.58,.948),(.52,.097),(.594,.045),(.84,.268),
                (.91,.36),(.305,.119),(.669,.143),(.462,.093),(.095,.18),(.651,1.00),(.702,.033),
                (.61,.034),(.64,.08),(.59,.12),(.46,.045),(.88,.12),(.93,.16),(.325,.065)]:
        q=landmark(u,v,.72,CAMERA)
        if abs(q.z)<.33 or (q.x>.72 and abs(q.z)<HZ):continue
        q.y=creek_height(q.x,q.z)+.012
        a=rng.random()*tau
        litter.append(blade(q,a,.075,.012,.025,'Copper leaf',.65))
        litter.append(tube('Leaf petiole',[q,q+Vector((-.014*cos(a),.006,-.014*sin(a)))],[.0028,.0018],'Warm willow',sides=6))
    place(asset('copper-leaves','Scattered copper alder leaves',.0045,litter,'organic'))
    basket=collecting_basket(.42,.34,'race-basket')
    collecting_basket(.50,.40,'collecting-basket')
    for lvl in LEVELS:
        b=lvl['markers']['basket'];c=(np.array(b['min'])+b['max'])/2
        place(basket,[c[0]-.025,b['min'][1]-.002,c[2]+.063],levels=[lvl['number']])
    duck(False);duck(True);pole()
    write_json(EXPORT/'manifest.json',dict(collection=dict(id='duck-net',label='Duck Net'),
                                           assets=[v[2] for v in assets.values()]))
    write_json(METADATA,dict(camera=CAMERA, sun=SUN, instances=instances))
    for index in range(1,4):
        scene = bpy.context.scene if index==1 else bpy.data.scenes.new('Brook level '+str(index))
        scene.name = 'Brook level '+str(index)
        for inst in instances:
            if index in inst['levels']:
                instance(scene,inst['asset'],inst['position'],inst['yaw'])
        # Source-only t=0 reference: the app owns all water and moving bodies.
        reference(scene, LEVELS[index-1])
    bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE),compress=True)


def instance(scene,key,position,yaw):
    obj = bpy.data.objects.new(key,None)
    obj.instance_type = 'COLLECTION'
    obj.instance_collection = assets[key][0]
    obj.location = blender(position)
    obj.rotation_euler.z = yaw
    obj.empty_display_size = .025
    scene.collection.objects.link(obj)


def reference(scene, level):
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 10
    scene.cycles.use_denoising = True
    scene.render.resolution_x,scene.render.resolution_y = 960,540
    scene.render.resolution_percentage = 100
    lights = bpy.data.lights.new('Late sun','SUN')
    lights.energy,lights.angle,lights.color = 3.6,.074,(1,.845,.65)
    sun = bpy.data.objects.new('Late sun',lights)
    scene.collection.objects.link(sun)
    sun.rotation_euler = (-blender(SUN)).to_track_quat('-Z','Y').to_euler()
    scene.world = bpy.data.worlds.new('Kloofendal daylight')
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    sky = tree.nodes.new('ShaderNodeTexEnvironment')
    # Use the full-resolution source of the runtime sky for the CPU reference.
    hdri = SCRATCH.parents[1] / 'hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr'
    if hdri.is_file():
        sky.image = bpy.data.images.load(str(hdri),check_existing=True)
        sky.image.pack()
        tree.links.new(sky.outputs[0],tree.nodes['Background'].inputs[0])
    else:
        tree.nodes['Background'].inputs[0].default_value = (.52,.62,.73,1)
    tree.nodes['Background'].inputs[1].default_value = .62
    camera = bpy.data.cameras.new('Play camera')
    cam = bpy.data.objects.new('Play camera',camera)
    scene.collection.objects.link(cam)
    scene.camera = cam
    target = blender([CAMERA['target_m'][k] for k in 'xyz'])
    az,el,d = CAMERA['azimuth_rad'],CAMERA['elevation_rad'],CAMERA['distance_m']
    cam.location = target + blender([d*cos(el)*sin(az),d*sin(el),d*cos(el)*cos(az)])
    cam.rotation_euler = (target-cam.location).to_track_quat('-Z','Y').to_euler()
    camera.sensor_fit = 'VERTICAL'
    camera.lens = camera.sensor_height/(2*CAMERA['tanHalfFov'])
    for d in level['markers']['ducks']:
        instance(scene,'brook-stone-duck' if d['id'].startswith('rock') else 'brook-rubber-duck',d['p'],d['yaw'])
    water = bpy.data.materials.new('Initial brook water')
    water.use_nodes = True
    shader = water.node_tree.nodes['Principled BSDF']
    shader.inputs['Base Color'].default_value = (.36,.83,.80,1)
    shader.inputs['Transmission Weight'].default_value = 1
    shader.inputs['IOR'].default_value = 1.333
    shader.inputs['Roughness'].default_value = .075
    for box in level['liquid']:
        lo,hi = np.array(box['min']),np.array(box['max'])
        bpy.ops.mesh.primitive_cube_add(size=1)
        lo[1] -= CELL
        obj = bpy.context.object
        obj.name = 'Initial water volume (reference)'
        obj.location = blender((lo+hi)/2)
        obj.dimensions = tuple(abs(v) for v in blender(hi-lo))
        obj.data.materials.append(water)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        scene.collection.objects.link(obj)


def main():
    SCRATCH.mkdir(parents=True,exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    args = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    if '--reference-only' in args:
        bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
    else:
        build()
        if '--model-only' not in args:
            baker = Path(__file__).with_name('bake_mesh_volume.py')
            recipe = hashlib.sha256()
            for filename in [baker.name,'mesh_sampling.py','mesh_components.py','normal_orientation.py','texture_filter.py']:
                recipe.update(baker.with_name(filename).read_bytes())
            stamps = SCRATCH/'bake-history.json'
            history = json.loads(stamps.read_text()) if stamps.is_file() else {}
            for key,(digest,cell) in bake_inputs.items():
                signature = [digest, cell, 2, recipe.hexdigest(), bpy.app.version_string]
                volume = EXPORT/(key+'.fvx.gz')
                metadata = METADATA.with_name(key+'-volume.json')
                if '--incremental' in args and volume.is_file() and metadata.is_file() and history.get(key) == signature:
                    continue
                subprocess.run([bpy.app.binary_path,'--background','--python-exit-code','1',
                                '--python',str(baker),'--','--collection','duck-net','--asset',key],check=True)
                history[key] = signature
                write_json(stamps,history)
    for level in (LEVELS[:1] if '--model-only' in args else LEVELS):
        scene = bpy.data.scenes['Brook level '+str(level['number'])]
        scene.render.filepath = str(SCRATCH / f"level-{level['number']}-blender.png")
        bpy.ops.render.render(write_still=True,scene=scene.name)


if __name__ == '__main__':
    main()
