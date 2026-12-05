"""Author the Lantern Cove in metres, export its editable sampled volumes, and render its play camera.

Run Blender in background with --python-exit-code 1 --python tools/blender/broadside_scenery.py.
-- --no-bake produces the source and a CPU reference for look development.
-- --render opens the saved source and rerenders the reference.
"""
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from math import sin, cos, pi, tau

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / 'public/assets/broadside'
SOURCE = ROOT / 'assets/broadside/lantern-cove.blend'
META = ROOT / 'lib/core/imported-assets/metadata/broadside-cove.json'
STILLS = Path.home() / 'code/me/fluid-scratch/games/scenes/broadside'
arena = (ROOT / 'lib/games/broadside/arena.ts').read_text()


def arena_dimension(name):
    return float(re.search(rf'\b{name}:\s*([\d.]+)', arena)[1])


WIDTH, DEPTH, WATER = (arena_dimension(k) for k in ('width_m', 'depth_m', 'waterline_m'))
HX, HZ = WIDTH / 2, DEPTH / 2
CAMERA = dict(azimuth_rad=-.08, elevation_rad=.375, distance_m=12.15, tanHalfFov=.34,
              target_m=dict(x=.12, y=1.46, z=.06))
SUN = [-.54, .76, .36]
rng = random.Random(8047)
materials, assets, placements = {}, {}, []


def bl(p):
    return Vector((p[0], -p[2], p[1]))


def pigment(name, dark, light, rough, grain=1):
    """Packed tile, roughness and tangent normal. Each facet inherits the same metre-scale UVs."""
    size = 64
    y, x = np.indices((size, size)) * tau / size
    noise=np.random.default_rng(int(rng.random()*1e8)).normal(size=(size,size))
    spectrum=np.fft.fft2(noise)
    k=np.fft.fftfreq(size)*size
    def band(frequency):
        samples=np.fft.ifft2(spectrum*np.exp(-(k[:,None]**2+k[None,:]**2)/frequency**2)).real
        return samples/samples.std()
    wide=band(3)
    fine=band(11)
    if grain>=8:
        fine=.55*fine+.62*np.sin(6*y+1.5*wide+.30*np.sin(x))
    shade=np.clip(.50+.15*wide+.067*fine,0,1)[...,None]
    if name=='Algal shale':
        # This tile is parameterized continuously down the face and onto the
        # bed. Broad olive-green deposits thin to cool blue stone at the rim.
        coating=np.clip((y/tau-.12)/.53+.14*wide+.045*fine,0,1)
        coating=coating*coating*(3-2*coating)
        shade=coating[...,None]
    albedo = np.array(dark) * (1-shade) + np.array(light) * shade
    normal = np.stack([-.027 * (np.roll(fine, 1, 1) - fine),
                       -.027 * (np.roll(fine, 1, 0) - fine), np.ones_like(fine)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes['Principled BSDF']
    bs.inputs['Roughness'].default_value = rough
    for socket, values in [('Base Color', albedo), ('Roughness', np.clip(rough + .065*wide + .03*fine, .1, 1)[...,None]), ('Normal', .5 + .5*normal)]:
        im = bpy.data.images.new(name+' '+socket, width=size, height=size, alpha=False)
        im.colorspace_settings.name = 'sRGB' if socket == 'Base Color' else 'Non-Color'
        rgba = np.ones((size,size,4),dtype=np.float32)
        rgba[:,:,:3] = values
        im.pixels.foreach_set(rgba.ravel())
        im.pack()
        tex = tree.nodes.new('ShaderNodeTexImage')
        tex.image = im
        output = tex.outputs['Color']
        if socket == 'Normal':
            n = tree.nodes.new('ShaderNodeNormalMap')
            tree.links.new(output, n.inputs['Color'])
            output = n.outputs[0]
        tree.links.new(output,bs.inputs[socket])
    materials[name] = mat


def mesh(name, vertices, faces, palette, indices=None, smooth=False, uv_scale=.80):
    data = bpy.data.meshes.new(name)
    data.from_pydata([bl(p) for p in vertices], [], faces)
    data.update()
    for m in palette:
        data.materials.append(materials[m])
    if indices is not None:
        data.polygons.foreach_set('material_index',indices)
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    bm.to_mesh(data)
    bm.free()
    uv = data.uv_layers.new(name='Coastal metres')
    for f in data.polygons:
        f.use_smooth = smooth
        a,b = [(1,2),(0,2),(0,1)][max(range(3), key=lambda i: abs(f.normal[i]))]
        for loop in f.loop_indices:
            p = data.vertices[data.loops[loop].vertex_index].co
            uv.data[loop].uv = (p[a] / uv_scale,p[b] / uv_scale)
    obj = bpy.data.objects.new(name,data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def rings(name, rows, palette, mat=lambda i,j:0, smooth=False):
    n = len(rows[0])
    faces, indices = [], []
    for i in range(len(rows)-1):
        for j in range(n):
            a=i*n+j
            b=i*n+(j+1)%n
            faces.append((a,b,b+n,a+n))
            indices.append(mat(i,j))
    faces += [tuple(reversed(range(n))),tuple(range((len(rows)-1)*n,len(rows)*n))]
    indices += [mat(0,0),mat(len(rows)-2,0)]
    return mesh(name,[v for row in rows for v in row],faces,palette,indices,smooth)


def taper(name, path, radii, palette, sides=11, grooves=False):
    path = [Vector(v) for v in path]
    rows = []
    for i,(p,r) in enumerate(zip(path,radii)):
        tangent = (path[min(len(path)-1,i+1)]-path[max(i-1,0)]).normalized()
        axis = tangent.cross(Vector((0,0,1)) if abs(tangent.z)<.87 else Vector((1,0,0))).normalized()
        up = tangent.cross(axis)
        rows.append([p+r*(1+.035*sin(3*j+i*.6))*(cos(tau*j/sides)*axis+sin(tau*j/sides)*up) for j in range(sides)])
    return rings(name,rows,palette,lambda i,j: (j%len(palette) if grooves else 0),True)


def stone(name, centre, dims, yaw, mats, softness=.15, smooth=False):
    x,y,z=centre
    sx,sy,sz=dims
    count=9
    theta=[tau*(j+rng.uniform(-.15,.15))/count for j in range(count)]
    corners=[rng.uniform(.87,1.08) for _ in theta]
    rows=[]
    tilt=rng.uniform(-.13,.13)*sy
    for lift,rad in [(-.50,.65),(-.36,.93),(.22,1),(.5-softness/2,.85),(.50,.53)]:
        row=[]
        for j,t in enumerate(theta):
            a = math.copysign(abs(cos(t))**.72,cos(t))*rad*corners[j]*sx*.5
            b = math.copysign(abs(sin(t))**.72,sin(t))*rad*corners[j]*sz*.5
            row.append((x+a*cos(yaw)+b*sin(yaw),y+lift*sy+tilt*cos(t)+rng.uniform(-.033,.033)*sy,z-a*sin(yaw)+b*cos(yaw)))
        rows.append(row)
    return rings(name,rows,mats,lambda i,j: min(len(mats)-1,int(i>=2)+int(i>=3 and j%4!=1)),smooth)


def asset(slug, label, objects, cell, surface):
    key = 'cove-'+slug
    # Sampled SDFs are expressed in metres. Model each physical size before baking.
    native_scale={'jetty':1.27,'daymark':1.39,'leaf-fall':1.45,'rockrose':1.25}.get(slug,1.)
    for obj in objects:
        obj.scale*=native_scale
        obj.location*=native_scale
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects: obj.select_set(True)
    bpy.context.view_layer.objects.active=objects[0]
    bpy.ops.export_scene.gltf(filepath=str(PUBLIC/(key+'.glb')),use_selection=True,export_format='GLB',export_yup=True)
    collection=bpy.data.collections.new(label)
    collection.use_fake_user=True
    for obj in objects:
        for c in list(obj.users_collection): c.objects.unlink(obj)
        collection.objects.link(obj)
    assets[key]=(collection,surface,dict(id=key,name=label,mesh=key+'.glb',volume=key+'.fvx.gz',cellSize=cell,bandCells=2))
    return key


def place(key, pos=(0,0,0), yaw=0, scale=1):
    # Keep a small reusable library at actual metric sizes. The engine deliberately
    # rejects scaling a field program at runtime (its derivatives are metric too).
    sizes={'cove-wind-oak': [.72,1.,1.35], 'cove-outcrop':[.72,1.], 'cove-sea-lily':[1.,1.45]}
    physical=min(sizes.get(key,[1.]),key=lambda s:abs(s-scale))
    if physical!=1.:
        source, surface, entry=assets[key]
        slug=key.removeprefix('cove-')+'-'+str(round(100*physical))
        variant='cove-'+slug
        if variant not in assets:
            copies=[]
            for obj in source.objects:
                clone=obj.copy()
                clone.scale*=physical
                clone.location*=physical
                bpy.context.scene.collection.objects.link(clone)
                copies.append(clone)
            asset(slug,entry['name']+' '+str(round(100*physical))+'%',copies,entry['cellSize']*physical,surface)
        key=variant
    item=dict(asset=key,position=list(pos),yaw=yaw,surface=assets[key][1])
    placements.append(item)
    instance(assets[key][0],pos,yaw,1)


def instance(collection,pos,yaw,scale):
    o=bpy.data.objects.new(collection.name,None)
    bpy.context.scene.collection.objects.link(o)
    o.instance_collection=collection
    o.instance_type='COLLECTION'
    o.location=bl(pos)
    o.rotation_euler.z=yaw
    o.scale=(scale,)*3
    o.empty_display_size=.1
    return o


def path_center(z):
    return .55+1.04*sin((z+4.35)*.71)+.23*sin(z*1.28)


def grade(x,z):
    # Two headlands rise on either side of the footpath. They fall towards the saddle.
    dist=max(abs(x)-HX,abs(z)-HZ,0)
    f=1-math.exp(-dist*.52)
    bluff=(.48 + 1.32*math.exp(-((x-5.5)/3.1)**2-((z+8)/5)**2)
           + 1.04*math.exp(-((x+5.9)/3.9)**2-((z+8)/6)**2))
    swells=.20*sin(x*1.08+z*.44)+.16*sin(z*.95-x*.49)+.10*cos(z*1.5+x*.86)
    return WATER+.15+f*(bluff+swells+.25*(1-math.exp(-dist*.5)))


def terrain():
    # Build the footpath into the surface topology. Every row has a vertex on
    # either side of the winding path. Its boundary remains smooth through bends.
    points=72
    n=points*4
    distances=[0,.22,.45,.69]+[.90+i*.27 for i in range(49)]
    vertices=[]; faces=[]; indices=[]
    edge=[]
    path_slot=points//2-1
    for d in distances:
        sx,sz=HX+d,HZ+d
        cx=path_center(-sz)
        half=.50+.09*sin(sz*.85)
        left=np.linspace(-sx,cx-half,path_slot+1).tolist()
        right=np.linspace(cx+half,sx,points-path_slot).tolist()
        north=left+right[:-1]
        row=[(x,-sz) for x in north]
        row += [(sx,-sz+2*sz*j/points) for j in range(points)]
        row += [(sx-2*sx*j/points,sz) for j in range(points)]
        row += [(-sx,sz-2*sz*j/points) for j in range(points)]
        if not edge: edge=row[:]
        vertices.extend((x,grade(x,z),z) for x,z in row)
    for i in range(len(distances)-1):
        for j in range(n):
            a=i*n+j;b=i*n+(j+1)%n
            tri=[(a,b,b+n),(a,b+n,a+n)] if (i+j)%2 else [(a,b,a+n),(b,b+n,a+n)]
            for face in tri:
                x,_,z=np.mean([vertices[k] for k in face],axis=0)
                faces.append(face)
                side=j//points
                on_path=side==0 and j==path_slot
                indices.append(0 if on_path or side==2 else 2)
    last=(len(distances)-1)*n
    outer=len(vertices)
    vertices += [(x,-.7,z) for x,y,z in vertices[last:last+n]]
    bottom=len(vertices);vertices.append((0,-.7,0))
    for j in range(n):
        k=(j+1)%n
        faces += [(last+j,last+k,outer+k,outer+j),(outer+j,outer+k,bottom)]
        indices += [1,1]

    # Continuous wet stone, from the rubbed top edge down to the mineral bed.
    # The free-slip face can recede only half a cell (6.25 cm), even at the toe.
    previous=0
    def wet_ring(row):
        nonlocal previous
        start=len(vertices)
        vertices.extend(row)
        for j in range(n):
            k=(j+1)%n
            faces.append((previous+j,previous+k,start+k,start+j))
            indices.append(5)
        previous=start
    def pebble(x,z):
        return .020+.011*sin(1.1*x+.56*z)+.008*cos(.72*x-1.26*z)
    for y,inset in [(WATER+.025,0),(.93,.013),(.48,.024),(.13,.026),(.055,.040),(.034,.055)]:
        row=[]
        for x,z in edge:
            ebb=inset*(.65+.30*sin(.81*x+.92*z))
            row.append((x*(1-ebb/HX),y,z*(1-ebb/HZ)))
        wet_ring(row)
    for radius in [.977,.94,.86,.72,.55,.36,.18,.07]:
        wet_ring([(x*radius,pebble(x*radius,z*radius),z*radius) for x,z in edge])
    center=len(vertices);vertices.append((0,pebble(0,0),0))
    for j in range(n):
        faces.append((previous+j,previous+(j+1)%n,center));indices.append(5)
    ground=mesh('Turf apron, tidal shale and saddle trail',vertices,faces,
                ['Honey path','Clay','Thyme','Turf','Wet slate','Algal shale'],indices,True,3.65)
    uvs=ground.data.uv_layers.active.data
    for poly in ground.data.polygons:
        if poly.material_index!=5: continue
        for loop in poly.loop_indices:
            point=ground.data.vertices[ground.data.loops[loop].vertex_index].co
            x,z,y=point.x,-point.y,point.z
            depth=max(0.,min(1.,(WATER-y)/WATER))
            from_edge=max(0.,min(HX-abs(x),HZ-abs(z)))
            # Gradual changes in mineral coverage follow the whole water column.
            # There is no material boundary at the right angle of the basin.
            u=x*.12+z*.09+.09*depth
            v=.05+.39*depth+.28*(1-math.exp(-1.26*from_edge))
            uvs[loop].uv=(u,v)
    return ground


def course():
    # The rubbed face is registered to each free-slip boundary at the waterline.
    for side,(length,origin,angle) in enumerate([(WIDTH,(-HX,-HZ),0),(DEPTH,(HX,-HZ),-pi/2),
                                                 (WIDTH,(HX,HZ),pi),(DEPTH,(-HX,HZ),pi/2)]):
        objects=[];s=0
        while s<length-.01:
            width=min(rng.uniform(.65,1.48),length-s)
            height=rng.uniform(.39,.64)
            pts=[]
            # Outside is local -z. The bottom two arrises follow the water plane,
            # the upper arrises step back in irregular, broad slate layers.
            for y,front,back,end in [(-.28,-.012,-.52,.04),(.015,.012,-.58,.007),
                                     (height*.62,-rng.uniform(.025,.16),-.70,.0),
                                     (height*.77,-rng.uniform(.15,.31),-.62,.06)]:
                a=s+end;b=s+width-end;c=min(.12,width*.14)
                pts.append([(a+c,y,front),(b-c,y+.022,front),(b,y,front-.13),(b,y,back+.07),
                            (b-c,y,back),(a+c,y,back),(a,y,back+.13),(a,y+.005,front-.09)])
            objects.append(rings('Rubbed slate',pts,['Wet slate','Slate','Lichen slate'],
                                 lambda i,j: 0 if i==0 else (2 if j in (2,5) or i==2 else 1)))
            if rng.random()<.65:
                objects.append(leaf_mass('Soft moss lip',s+width*.53,height*.73,-.48,width*.47,.105,.31,['Moss shadow','Moss','Moss sun']))
            s+=width
        place(asset(['north','east','south','west'][side]+'-shore','Tide-worn slate '+str(side+1),objects,.061,'stone'),
              (origin[0],WATER,origin[1]),angle)


def leaf_mass(name,x,y,z,rx,ry,rz,palette):
    # A continuous lobed envelope rolls over the tips of the main branches.
    # Offset latitude bands avoid the sliced cheese-wheel silhouettes of stacked rings.
    count=13
    phase=rng.random()*tau
    rows=[]
    for i,latitude in enumerate([-.5*pi,-1.02,-.55,-.05,.43,.89,1.23,.5*pi]):
        row=[]
        for j in range(count):
            t=tau*(j+.25*sin(i))/count
            undulation=1+.095*sin(3*t+phase)+.072*cos(5*t-phase+i*.18)
            r=max(.025,cos(latitude))*undulation
            wobble=.07*r*cos(4*t+phase)
            row.append((x+rx*r*cos(t),y+ry*(sin(latitude)+wobble),z+rz*r*sin(t)))
        rows.append(row)
    return rings(name,rows,palette,lambda i,j: min(len(palette)-1,int(i>=1)+int(i>=4 and sin(tau*j/count+phase)+i>4.6)),True)


def crown(name,x,y,z,rx,ry,rz,moss=False):
    palette=['Moss shadow','Moss','Moss sun'] if moss else ['Leaf shadow','Gorse','Leaf sun']
    # Small satellite lobes merge into the main cushion in silhouette.
    out=[leaf_mass(name,x,y,z,rx*.69,ry*.69,rz*.68,palette)]
    for j in range(5):
        t=tau*j/5+rng.uniform(-.19,.19)
        scale=rng.uniform(.50,.68)
        out.append(leaf_mass(name,x+.47*rx*cos(t),y+rng.uniform(-.15,.15)*ry,z+.42*rz*sin(t),
                             rx*scale,ry*scale,rz*scale,palette))
    return out


def tree():
    wood=['Bark','Bark','Bark gold','Bark','Bark shade','Bark']
    out=[]
    for i in range(6):
        t=i*tau/6+.15
        end=(.85*cos(t)-.15,-.09,.68*sin(t))
        out.append(taper('Buttressed root',[end,(end[0]*.57,.08,end[2]*.53),(.05,.56,0)],[.035,.15,.28],wood,10,True))
    out.append(taper('Weather-shaped trunk',[(0,-.07,0),(.0,.43,0),(.16,.80,-.02),(.48,1.15,0),(.85,1.47,-.03),(1.23,1.95,0)],
                     [.43,.34,.28,.24,.19,.10],wood,13,True))
    for i,(x,y,z,r) in enumerate([(-.37,1.83,-.23,.87),(.28,2.15,.53,1.13),(.93,2.42,-.34,1.12),
                                  (1.67,2.42,.14,1.17),(2.35,2.59,-.18,.93)]):
        root=(.14+.17*i,.82+.1*i,0)
        out.append(taper('Spreading limb',[root,((root[0]+x)*.5,y-.60,z*.66),(x-.06,y-.19,z),(x,y,z)],
                         [.19,.135,.08,.045],wood,9,True))
        out+=crown('Sunlit bent oak foliage',x,y,z,r,.52+.1*r,r*.85)
    return asset('wind-oak','Wind-pruned coast oak',out,.085,'organic')


def rockery():
    out=[]
    for i,(x,y,z,w,h,d,theta) in enumerate([(0,0,0,1.50,.60,.94,-.07),(.65,-.05,.06,.88,.43,.86,.17),(-.39,-.04,-.5,1.03,.41,.66,.3)]):
        out.append(stone('Cleaved blue stone',(x,y+.13,z),(w,h,d),theta,['Wet slate','Slate','Lichen slate']))
        out+=crown('Lichen and creeping thyme',x+.14,y+h*.40,z-.12,w*.60,.16,d*.58,True)
    return asset('outcrop','Stratified moss outcrop',out,.070,'stone')


def leaf(name,base,yaw,length,h,w):
    x,y,z=base;rows=[]
    for i,(extent,lift,breadth) in enumerate([(0,0,.36),(.13,.52,.9),(.44,1.,1.),(.73,1.04,.65),(1,.85,.045)]):
        along=length*extent;half=w*breadth
        rows.append([(x+along*cos(yaw)-side*sin(yaw),y+lift*h+rise*w,z+along*sin(yaw)+side*cos(yaw))
                     for side,rise in [(-half,0),(0,.32),(half,0),(0,-.22)]])
    return rings(name,rows,['Blade','Blade sun'],lambda i,j: int(j==1),True)


def lily():
    out=[]
    for i in range(11):
        a=tau*i/11+rng.uniform(-.17,.17)
        out.append(leaf('Strap leaf',(0,.014,0),a,rng.uniform(.27,.52),rng.uniform(.30,.65),rng.uniform(.060,.098)))
    for t in [1.4,3.2]:
        x,z=.29*cos(t),.29*sin(t)
        out.append(taper('Arched stem',[(0,0,0),(x*.23,.42,z*.23),(x*.74,.64,z*.74),(x,.53,z)],
                         [.027,.026,.025,.020],['Blade sun'],7))
        for j in range(5):
            a=tau*j/5
            out.append(stone('Ivory bell petal',(x+.045*cos(a),.49,z+.045*sin(a)),
                             (.095,.13,.084),a,['Bell shade','Bell ivory'],smooth=True))
    return asset('sea-lily','Coastal sea lily',out,.028,'foliage')


def rockrose():
    out=[]
    for x,z,r,h in [(0,0,.55,.31),(-.43,.04,.31,.21),(.38,-.10,.42,.32),(.60,.17,.25,.19)]:
        out.append(leaf_mass('Low creeping thyme',x,h*.24,z,r,h,r*.70,['Moss shadow','Moss','Moss sun']))
    for i in range(12):
        x,z=rng.uniform(-.65,.5),rng.uniform(-.22,.43)
        h=rng.uniform(.1,.33)
        a=rng.uniform(0,tau)
        out.append(leaf('Flax in thyme',(x,h*.14,z),a,rng.uniform(.10,.23),h,.040))
    # Coastal thyme grows in mats. Keeping the broad tops close to the soil
    # lets the sharp grey edges of the adjoining slate remain visible.
    for obj in out:
        obj.scale=(1.10,1.0,.52)
    return asset('rockrose','Creeping thyme and young sea flax',out,.035,'foliage')


def leaf_fall():
    out=[]
    for x,z,w,a in [(0,0,.25,.6),(.25,-.09,.16,2.8),(-.23,-.11,.15,-.4),(.53,.13,.13,1.3)]:
        rows=[]
        for l,width,h in [(0,.008,.028),(.19,.22,.030),(.45,.31,.043),(.72,.23,.051),(1,.01,.079)]:
            rows.append([(x+w*(l*cos(a)-side*sin(a)),w*(h+raise_by),z+w*(l*sin(a)+side*cos(a)))
                         for side,raise_by in [(-width,.065),(0,.02),(width,.11),(0,-.035)]])
        out.append(rings('Windfall oak leaf',rows,['Copper leaf','Leaf amber'],lambda i,j: int(j==1)))
    return asset('leaf-fall','Autumn leaves on the slipway path',out,.012,'organic')


def dock():
    out=[]
    def plank(name,x,z,y,w,d,h,tip,mat):
        # slight chamfer protects every corner of a separate, replaceable board
        r=min(.045,.18*min(w,d))
        corners=[(-w/2+r,-d/2),(w/2-r,-d/2),(w/2,-d/2+r),(w/2,d/2-r),
                 (w/2-r,d/2),(-w/2+r,d/2),(-w/2,d/2-r),(-w/2,-d/2+r)]
        rows=[[(x+u*k,y+lift+tip*u,z+v*k) for u,v in corners] for lift,k in [(0,.97),(.025,1),(h-.018,1),(h,.975)]]
        return rings(name,rows,[mat,'Timber shade'],lambda i,j: 1 if i==0 else 0)
    for j in range(11):
        out.append(plank('Honey oak launch board',0,j*.151-.85,.0,.72+rng.uniform(-.025,.025),.143,.078,rng.uniform(-.017,.017),
                         'Timber' if j%4 else 'Timber gold'))
    for x in [-.26,.26]:
        out.append(plank('Oak bearer',x,-.10,-.13,.09,1.82,.13,0,'Timber shade'))
    for i,(x,z,h) in enumerate([(-.38,.65,.42),(.38,.65,.48),(-.38,-.77,.25),(.38,-.77,.31)]):
        out.append(taper('Hand-hewn mooring pile',[(x,-.90,z),(x,-.30,z),(x+.015,.12,z),(x+.018,h,z)],
                         [.092,.10,.095,.086],['Timber','Timber','Timber shade'],10,True))
        if i<2:
            path=[];count=65
            for j in range(count):
                a=tau*2.9*j/(count-1)
                path.append((x+.018+.10*cos(a),h-.22+.127*j/(count-1),z+.10*sin(a)))
            out.append(taper('Twisted line on post',path,[.025]*count,['Hemp'],7))
    return asset('jetty','Oak launching jetty and mooring lines',out,.031,'wood')


def beacon():
    out=[]
    def circular(name,sections,mat,n=16):
        return rings(name,[[(r*cos(tau*j/n),y,r*sin(tau*j/n)) for j in range(n)] for y,r in sections],[mat])
    # Each ashlar wedge meets its neighbour on its mortar line at a slightly recessed radius.
    out.append(circular('Lime mortar pointing',[(-.03,.47),(.95,.31)],'Mortar',28))
    for i in range(7):
        y0=i*.14;y1=y0+.133
        r0=.50-.15*y0;r1=.50-.15*y1
        count=13-i//3
        for j in range(count):
            a=tau*(j+(i%2)*.5)/count+.009;b=a+tau/count-.018
            section=[]
            for h,r in [(y0,r0-.007),(y0+.012,r0),(y1-.013,r1),(y1,r1-.008)]:
                sec=[(r*cos(t),h,r*sin(t)) for t in (a,(a+b)/2,b)]
                sec+=[((r-.09)*cos(t),h,(r-.09)*sin(t)) for t in (b,a)]
                section.append(sec)
            out.append(rings('Limewashed ashlar',section,['Chalk' if (i+j)%5 else 'Chalk warm']))
    out.append(circular('Oxblood painted gallery',[(.965,.36),(.99,.406),(1.08,.405),(1.1,.38)],'Vermilion'))
    out.append(circular('Warm lens',[(1.10,.169),(1.16,.198),(1.33,.17),(1.40,.102)],'Lens',12))
    for j in range(8):
        a=tau*j/8
        x,z=.273*cos(a),.273*sin(a)
        out.append(taper('Glazing bar',[(x,1.09,z),(x,1.45,z)],[.025,.023],['Copper'],7))
    out.append(circular('Copper lantern roof',[(1.44,.34),(1.49,.36),(1.63,.15),(1.69,.045)],'Vermilion'))
    out.append(circular('Copper finial',[(1.65,.043),(1.71,.073),(1.76,.058),(1.82,.014)],'Copper'))
    return asset('daymark','Limewashed daymark and copper lantern',out,.032,'architectural')


def setup_reference():
    scene=bpy.context.scene
    scene.name='Lantern Cove'
    scene.render.engine='CYCLES'
    scene.cycles.device='CPU'
    scene.cycles.samples=22
    scene.cycles.use_denoising=True
    scene.render.threads_mode='FIXED'
    scene.render.threads=4
    scene.render.resolution_x,scene.render.resolution_y=1152,648
    scene.render.resolution_percentage=100
    cam=bpy.data.cameras.new('Play camera')
    camera=bpy.data.objects.new('Play camera',cam)
    scene.collection.objects.link(camera)
    scene.camera=camera
    target=bl([CAMERA['target_m'][k] for k in 'xyz'])
    a,e,d=CAMERA['azimuth_rad'],CAMERA['elevation_rad'],CAMERA['distance_m']
    camera.location=target+bl([sin(a)*cos(e)*d,d*sin(e),cos(a)*cos(e)*d])
    camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
    cam.sensor_fit='VERTICAL'
    cam.lens=cam.sensor_height/(2*CAMERA['tanHalfFov'])
    world=bpy.data.worlds.new('Kloofendal daylight')
    world.use_nodes=True
    scene.world=world
    sky=STILLS.parents[1]/'hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr'
    # The production sky uses the authored horizon fill with a partial
    # Kloofendal contribution (cloud coverage divided by 0.45 at the zenith).
    tree=world.node_tree
    tc=tree.nodes.new('ShaderNodeTexCoord')
    axis=tree.nodes.new('ShaderNodeSeparateXYZ')
    tree.links.new(tc.outputs['Generated'],axis.inputs[0])
    ramp=tree.nodes.new('ShaderNodeMapRange')
    ramp.inputs['From Min'].default_value=-1
    ramp.inputs['From Max'].default_value=1
    tree.links.new(axis.outputs['Z'],ramp.inputs['Value'])
    gradient=tree.nodes.new('ShaderNodeMixRGB')
    gradient.inputs[1].default_value=(.085,.29,.52,1)
    gradient.inputs[2].default_value=(.24,.70,1.26,1)
    tree.links.new(ramp.outputs[0],gradient.inputs[0])
    sky_color=gradient.outputs[0]
    if sky.is_file():
        env=tree.nodes.new('ShaderNodeTexEnvironment')
        env.image=bpy.data.images.load(str(sky),check_existing=True)
        env.image.pack()
        cloud=tree.nodes.new('ShaderNodeMixRGB')
        cloud.inputs[0].default_value=.13/.45
        tree.links.new(sky_color,cloud.inputs[1])
        tree.links.new(env.outputs[0],cloud.inputs[2])
        sky_color=cloud.outputs[0]
    tree.links.new(sky_color,tree.nodes['Background'].inputs[0])
    tree.nodes['Background'].inputs[1].default_value=.64
    light=bpy.data.lights.new('Low sunny afternoon','SUN')
    light.energy,light.angle,light.color=3.5,.055,(1,.89,.70)
    sun=bpy.data.objects.new('Low sunny afternoon',light)
    scene.collection.objects.link(sun)
    sun.rotation_euler=(-bl(SUN)).to_track_quat('-Z','Y').to_euler()

    # Source-only art composition witnesses. The game owns its liquid and active hulls.
    water=bpy.data.materials.new('Reference | clear green cove water')
    water.use_nodes=True
    tree=water.node_tree
    bs=tree.nodes['Principled BSDF']
    bs.inputs['Base Color'].default_value=(.012,.26,.162,1)
    bs.inputs['Transmission Weight'].default_value=.20
    bs.inputs['Roughness'].default_value=.13
    bs.inputs['IOR'].default_value=1.333
    tc=tree.nodes.new('ShaderNodeTexCoord')
    tex=tree.nodes.new('ShaderNodeTexNoise')
    tex.inputs['Scale'].default_value=12.
    tex.inputs['Detail'].default_value=2.
    tree.links.new(tc.outputs['Object'],tex.inputs['Vector'])
    bump=tree.nodes.new('ShaderNodeBump')
    bump.inputs['Distance'].default_value=.028
    bump.inputs['Strength'].default_value=.27
    tree.links.new(tex.outputs['Fac'],bump.inputs['Height'])
    tree.links.new(bump.outputs[0],bs.inputs['Normal'])
    bpy.ops.mesh.primitive_cube_add(size=1,location=bl((0,WATER/2,0)))
    water_obj=bpy.context.object
    water_obj.name='Reference only | flat initial liquid'
    water_obj.dimensions=(WIDTH,DEPTH,WATER)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    water_obj.data.materials.append(water)
    source=bpy.data.collections.new('Reference only | authored galleon')
    bpy.ops.import_scene.gltf(filepath=str(ROOT/'public/assets/galleons/sailing-galleon.glb'))
    for obj in list(bpy.context.selected_objects):
        for c in list(obj.users_collection): c.objects.unlink(obj)
        source.objects.link(obj)
    instance(source,(-2.2,WATER,-2.2),pi/2,.1)
    instance(source,(2.2,WATER,2.2),-pi/2,.1)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    for name,dark,light,rough,grain in [
        ('Honey path',(.62,.32,.14),(.92,.58,.26),.82,2),('Clay',(.43,.28,.14),(.67,.47,.21),.87,3),
        ('Thyme',(.33,.44,.08),(.63,.68,.16),.84,2),('Turf',(.25,.37,.12),(.50,.56,.18),.85,2),
        ('Wet slate',(.19,.26,.26),(.33,.39,.41),.46,4),('Slate',(.32,.36,.42),(.50,.52,.54),.75,4),
        ('Lichen slate',(.40,.44,.44),(.59,.59,.48),.76,3),('Algal shale',(.10,.22,.23),(.24,.68,.50),.72,3),
        ('Moss shadow',(.25,.32,.10),(.40,.45,.13),.86,2),('Moss',(.35,.44,.10),(.59,.62,.15),.83,2),
        ('Moss sun',(.47,.56,.08),(.74,.73,.12),.82,2),('Bark',(.43,.23,.10),(.68,.41,.19),.79,10),
        ('Bark gold',(.44,.27,.13),(.65,.42,.22),.75,9),('Bark shade',(.25,.18,.12),(.40,.26,.14),.85,9),
        ('Leaf shadow',(.16,.27,.11),(.33,.39,.14),.78,2),('Gorse',(.32,.44,.11),(.54,.59,.18),.76,2),
        ('Leaf sun',(.42,.54,.08),(.68,.72,.13),.74,3),('Blade',(.33,.42,.11),(.53,.63,.18),.65,5),
        ('Blade sun',(.45,.53,.12),(.68,.70,.18),.65,5),('Bell shade',(.72,.70,.51),(.88,.87,.72),.61,1),
        ('Bell ivory',(.85,.84,.67),(.99,.97,.86),.60,1),('Timber',(.49,.32,.16),(.75,.51,.25),.61,8),
        ('Timber gold',(.62,.39,.18),(.83,.59,.30),.58,8),('Timber shade',(.32,.22,.13),(.51,.34,.17),.75,8),
        ('Hemp',(.62,.49,.28),(.88,.73,.47),.82,4),('Chalk',(.79,.76,.63),(.96,.94,.81),.79,2),
        ('Chalk warm',(.73,.68,.53),(.93,.88,.73),.77,2),('Mortar',(.54,.52,.45),(.67,.64,.54),.85,3),
        ('Vermilion',(.56,.16,.08),(.79,.28,.11),.47,3),('Copper',(.36,.23,.12),(.65,.43,.23),.48,3),
        ('Lens',(.87,.61,.20),(.99,.84,.47),.32,1),('Copper leaf',(.67,.32,.10),(.86,.46,.13),.72,3),('Leaf amber',(.75,.38,.10),(.97,.58,.17),.70,3)]:
        pigment(name,dark,light,rough,grain)
    place(asset('headlands','Wooded headlands with central footpath',[terrain()],.18,'organic'))
    course()
    oak=tree();rock=rockery();lilies=lily()
    for x,z,yaw,s in [(-7.7,-5.9,.07,1.14),(-4.7,-6.6,.20,.96),(-2.85,-9.9,-.35,.77),
                      (-7.8,-11.2,.67,1.6),(2.2,-7.4,-.16,.88),(4.85,-7.6,.38,.90),
                      (7.8,-9.1,.14,1.35),(8.3,-4.8,-.22,.99),(-8,-.6,-.35,1.12),
                      (-11,-9,.22,1.15),(-9,-14,-.54,.94),(-4.5,-16,.64,.93),
                      (1.1,-16,.04,.59),(5,-14.8,-.12,.88),(9.8,-15,.33,1.0),(10.6,-9,.30,1.13)]:
        place(oak,(x,grade(x,z)-.05,z),yaw,s)
    for x,z,s,a in [(-5.2,-5.15,1.3,.31),(-5.83,-4.99,.74,-.76),(-6.57,-4.00,.75,1.33),(-6.5,-2.0,.85,.85),(-3.9,-6.5,1.02,.10),
                     (2.3,-4.98,1.08,-.12),(4.7,-5.25,1.20,.49),(6.7,-3.4,1.25,.16),(5.69,-5.12,1.06,1.44),(6.45,-4.69,.73,-.73),
                     (6.65,1.1,.83,.49),(-4.72,5.21,.90,-.13),(.65,5.36,.64,.31),(3.70,4.97,.65,-.44)]:
        place(rock,(x,grade(x,z)-(.12 if z>HZ else .065),z),a,s)
    for x,z,s,a in [(-4.12,4.88,.90,0),(3.05,5.05,.96,1.61),(-6.21,-3.43,1.6,-1.35),
                      (-5.52,-5.12,.96,1.28),(4.79,-4.93,.90,.50),(6.24,1.84,1.2,.20),
                      (-6.32,1.78,1.31,2.01),(5.27,-6.91,1.03,-.56)]:
        place(lilies,(x,grade(x,z),z),a,s)
    scrub,fall=rockrose(),leaf_fall()
    for x,z,s,a in [(-5.79,-4.98,1.42,.79),(-4.97,-5.21,1.27,-.19),(-6.29,-4.45,1.18,.74),(-4.05,-5.12,1.26,-.17),(-2.64,-5.55,1.40,.41),(-1.14,-5.05,.82,1.34),
                      (1.95,-5.12,1.24,.45),(3.02,-5.60,1.56,-.13),(4.66,-5.36,1.24,.70),
                      (5.78,-4.96,1.21,-.76),(6.26,-4.58,1.38,.75),(6.49,-4.05,1.30,1.12),(6.57,-4.71,1.65,.21),(6.75,-2.71,1.37,1.15),(-5.62,4.92,1.33,-.14),
                      (-4.10,5.62,1.03,.46),(-.56,5.70,.75,.83),(.65,5.66,.86,-.63),(3.89,5.10,1.15,1.47)]:
        place(scrub,(x,grade(x,z)-.015,z),a,s)
    for x,z,s,a in [(-1.78,5.65,1.7,.58),(-.65,5.68,1.45,.11),(.95,5.38,1.26,1.37),(-3.35,5.79,1.28,1.98),(-1.27,-5.12,1.35,-.44)]:
        place(fall,(x,grade(x,z)+.013,z),a,s)
    place(dock(),(-2.64,WATER+.52,HZ+.42),-.94,1.27)
    x,z=7.65,-3.47
    place(beacon(),(x,grade(x,z)-.07,z),.16,1.39)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    (PUBLIC/'manifest.json').write_text(json.dumps(dict(collection=dict(id='broadside',label='Lantern Cove'),source=SOURCE.name,
        assets=[a[2] for a in assets.values()]),indent=2)+'\n')
    META.write_text(json.dumps(dict(camera=CAMERA,sun=SUN,instances=placements),indent=2)+'\n')
    setup_reference()
    bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE),compress=True)


def main():
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    STILLS.mkdir(parents=True,exist_ok=True)
    PUBLIC.mkdir(parents=True,exist_ok=True)
    if '--render' in args:
        bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
    else:
        build()
    scene=bpy.context.scene
    scene.render.filepath=str(STILLS/'level-1-blender.png')
    bpy.ops.render.render(write_still=True)
    if '--no-bake' not in args and '--render' not in args:
        subprocess.run([bpy.app.binary_path,'--background','--python-exit-code','1','--python',str(Path(__file__).with_name('bake_mesh_volume.py')),
                        '--','--collection','broadside','--asset','all'],check=True)


if __name__=='__main__':
    main()
