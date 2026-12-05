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
CAMERA = dict(azimuth_rad=-.46, elevation_rad=.37, distance_m=11.25, tanHalfFov=.395,
              target_m=dict(x=.32, y=1.29, z=-1.24))
SUN = [-.80, .53, .28]
rng = random.Random(8047)
materials, assets, placements = {}, {}, []


def bl(p):
    return Vector((p[0], -p[2], p[1]))


def matte_pigment(name,srgb,roughness):
    # A face carries one paint. Plane changes, local lichen and cut edges
    # describe the form at the gameplay camera distance.
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    bs=mat.node_tree.nodes['Principled BSDF']
    linear=[v/12.92 if v<.04045 else ((v+.055)/1.055)**2.4 for v in srgb]
    bs.inputs['Base Color'].default_value=(*linear,1)
    bs.inputs['Roughness'].default_value=roughness
    materials[name]=mat


def pigment(name, dark, light, rough, grain=1):
    """Packed paint, roughness and tangent-normal tiles for detailed surfaces."""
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
    shade=np.clip(.50+.085*wide+(.048 if grain>=8 else .017)*fine,0,1)[...,None]
    if name=='Algal shale':
        # This tile is parameterized continuously down the face and onto the
        # bed. Broad olive-green deposits thin to cool blue stone at the rim.
        coating=np.clip((y/tau-.12)/.53+.14*wide+.045*fine,0,1)
        coating=coating*coating*(3-2*coating)
        shade=coating[...,None]
    albedo = np.array(dark) * (1-shade) + np.array(light) * shade
    normal = np.stack([-.009 * (np.roll(fine, 1, 1) - fine),
                       -.009 * (np.roll(fine, 1, 0) - fine), np.ones_like(fine)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes['Principled BSDF']
    bs.inputs['Roughness'].default_value = rough
    for socket, values in [('Base Color', albedo), ('Roughness', np.clip(rough + .025*wide + .008*fine, .1, 1)[...,None]), ('Normal', .5 + .5*normal)]:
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
    if mats[-1]=='Sheltered lichen':
        # The crust follows a sheltered shoulder. The broad cap and its
        # exposed seaward bevel keep the same mineral surface.
        palette=[*mats[:-1],'Lichen slate','Sheltered lichen']
        return rings(name,rows,palette,lambda i,j: 3 if i==3 and j in (2,3,4)
                     else int(i>=2)+int(i>=3),smooth)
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
    return .52+1.58*sin((z+4.35)*.86)+.25*sin(z*1.33)


def grade(x,z):
    # Two headlands rise on either side of the footpath. They fall towards the saddle.
    dist=max(abs(x)-HX,abs(z)-HZ,0)
    f=1-math.exp(-dist*.52)
    bluff=(.48 + 1.32*math.exp(-((x-5.5)/3.1)**2-((z+8)/5)**2)
           + 1.04*math.exp(-((x+5.9)/3.9)**2-((z+8)/6)**2))
    swells=.20*sin(x*1.08+z*.44)+.16*sin(z*.95-x*.49)+.10*cos(z*1.5+x*.86)
    # The near-left sandy landing rises and the central slip falls to the water.
    # A periodic wet margin lets the slate emerge in groups instead of a trim.
    slip=.10+.11*(.5+.5*sin(1.8*x+.9*z))**2
    landing=.50*math.exp(-((x+4.5)/2.6)**2-((z-5.35)/1.75)**2)
    landing+=.27*math.exp(-((x+6.25)/1.13)**2-((z-2.75)/1.55)**2)
    left_heights=.81*math.exp(-((x+6.6)/3.9)**2-((z+8)/2.8)**2)
    trail_cut=.43*math.exp(-((x-path_center(z))/1.2)**2-((z+7.4)/3.3)**2)
    ridge=(.89+.48*sin(.54*x))*math.exp(-((z+14.5)/2.8)**2)
    return WATER+slip+landing+f*(bluff+left_heights+ridge-trail_cut+swells+.25*(1-math.exp(-dist*.5)))


def headland_finishes():
    # Both finishes are authored in world space. Marks grow in small families
    # and remain broad enough to survive the 18 cm terrain bake.
    size=672
    v,u=(np.indices((size,size))+.5)/size
    x,z=28*u-14,28*v-19
    folds=np.sin(1.1*x+.88*z)+.65*np.sin(2.04*x-.72*z)+.38*np.cos(3.11*z+.55*x)
    moss=np.clip(.56+.104*folds+.035*np.sin(5.8*x)*np.sin(4.3*z),0,1)[...,None]
    meadow=np.array([.25,.37,.068])*(1-moss)+np.array([.72,.73,.16])*moss
    sand=np.zeros_like(x)
    for px,pz,w,d in [(-6.0,-5.65,1.7,.7),(-4.8,-6.9,1.8,.72),(-1.9,-8.6,.72,.52),
                       (2.9,-7.4,1.40,.64),(5.25,-5.7,1.12,.50),(6.7,-2.5,1.30,.51),
                       (-6.8,-1.2,1.15,.66),(-6.85,2.68,2.2,.83)]:
        sand=np.maximum(sand,np.exp(-((x-px)/w)**2-((z-pz)/d)**2))
    sand=np.clip((sand-.26+.095*folds)*1.44,0,1)[...,None]
    salt=np.random.default_rng(6710)
    strokes=np.zeros_like(x)
    chips=np.zeros_like(x)
    def brush(layer,px,pz,width,height,angle,amount):
        extent=max(width,height)*1.28
        c0=max(0,int((px-extent+14)*size/28));c1=min(size,int((px+extent+14)*size/28)+1)
        r0=max(0,int((pz-extent+19)*size/28));r1=min(size,int((pz+extent+19)*size/28)+1)
        if c1<=c0 or r1<=r0:return
        rect=np.s_[r0:r1,c0:c1]
        dx,dz=x[rect]-px,z[rect]-pz
        along=(dx*cos(angle)+dz*sin(angle))/width
        across=(-dx*sin(angle)+dz*cos(angle))/height
        stamp=np.clip(1-along*along-np.abs(across)*(1.08+.32*along),0,1)
        layer[rect]+=stamp*amount
    for _ in range(630):
        px,pz=salt.uniform(-11,11),salt.uniform(-18,8.4)
        if abs(px)<HX and abs(pz)<HZ:continue
        wind=.17+.48*sin(.8*px-.58*pz)+salt.uniform(-.40,.4)
        light=salt.choice([-.8,.9,1.5])
        for _ in range(salt.integers(3,8)):
            brush(strokes,px+salt.normal(0,.32),pz+salt.normal(0,.19),salt.uniform(.19,.45),
                  salt.uniform(.045,.11),wind+salt.uniform(-.29,.29),light)
    for _ in range(520):
        px,pz=salt.uniform(-11,11),salt.uniform(-18,8.4)
        if abs(px)<HX and abs(pz)<HZ:continue
        brush(chips,px,pz,salt.uniform(.06,.22),salt.uniform(.045,.12),
              salt.uniform(-pi,pi),salt.choice([-.85,-.6,.8,1.2]))
    # Gravel concentrates on the launch, the southern slip and the trodden bend.
    for i in range(208):
        if i<82: px,pz=salt.uniform(-5.4,5.8),salt.uniform(4.53,5.98)
        elif i<144: px,pz=salt.uniform(-7.6,-6.01),salt.uniform(-1.3,3.6)
        else:
            pz=salt.uniform(-10.2,-4.53);px=path_center(pz)+salt.uniform(-.57,.57)
        for _ in range(salt.integers(2,5)):
            sx,sz=px+salt.normal(0,.16),pz+salt.normal(0,.09)
            angle=salt.uniform(-.95,.95)
            width=salt.uniform(.062,.165);depth=width*salt.uniform(.39,.73)
            brush(chips,sx+.021,sz+.018,width*1.22,depth*1.31,angle,-.42)
            brush(chips,sx,sz,width*.77,depth*.79,angle,salt.uniform(1.35,2.4))
    strokes=np.clip(strokes,-1.6,1.6)
    chips=np.clip(chips,-1.15,1.15)
    meadow+=strokes[...,None]*np.array([.13,.094,.031])
    grit=.53+.070*folds+.045*np.sin(6.8*x+2.1*z+1.4*np.sin(1.2*z))+.028*np.cos(8.3*z-1.9*x)
    loam=np.array([.52,.30,.145])*(1-grit[...,None])+np.array([.95,.71,.40])*grit[...,None]
    loam+=chips[...,None]*np.array([.19,.14,.098])
    meadow=meadow*(1-sand)+loam*sand
    far=np.clip((-z-8.5)/7,0,1)[...,None]
    meadow=meadow*(1-.65*far)+np.array([.29,.49,.39])*.65*far
    centre=.52+1.58*np.sin((z+4.35)*.86)+.25*np.sin(z*1.33)
    margin=np.clip((np.abs(x-centre)-.43+.064*folds)*2.85,0,.62)
    margin=np.where(z < -HZ,margin,0)[...,None]
    loam=loam*(1-margin)+meadow*margin
    def finish(name,source,colors,relief,roughness):
        material=materials[source].copy()
        material.name=name
        materials[name]=material
        bs=material.node_tree.nodes.get('Principled BSDF')
        dz,dx=np.gradient(relief,28/size)
        normal=np.stack([-dx,-dz,np.ones_like(dx)],axis=2)
        normal/=np.linalg.norm(normal,axis=2,keepdims=True)
        for socket,values in [('Base Color',colors),('Roughness',roughness[...,None]),('Normal',.5+.5*normal)]:
            link=bs.inputs[socket].links[0].from_node
            tex=link.inputs['Color'].links[0].from_node if socket=='Normal' else link
            image=bpy.data.images.new(name+' '+socket,width=size,height=size,alpha=False)
            image.colorspace_settings.name='sRGB' if socket=='Base Color' else 'Non-Color'
            pixels=np.ones((size,size,4),dtype=np.float32)
            pixels[:,:,:3]=np.clip(values,0,1)
            image.pixels.foreach_set(pixels.ravel())
            image.pack()
            tex.image=image
        return name
    return (finish('Sandy loam and rounded grit','Honey path',loam,.0075*chips+.0025*folds,.86+.025*chips),
            finish('Salt meadow and windswept fescue','Thyme',meadow,.0065*strokes+.0015*folds,.91-.019*strokes))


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
        # The back headland reaches the distant pines. Side banks end beyond
        # the roots, and the launch bank ends behind the play camera.
        sx=HX+5.4*(1-math.exp(-d/5.4))
        south=HZ+3.95*(1-math.exp(-d/3.95))
        sz=HZ+d
        cx=path_center(-sz)
        half=(.68+.20*cos((sz-4.5)*.64))*max(.12,min(1.,(11.7-sz)/1.8))
        left=np.linspace(-sx,cx-half,path_slot+1).tolist()
        right=np.linspace(cx+half,sx,points-path_slot).tolist()
        north=left+right[:-1]
        row=[(x,-sz) for x in north]
        row += [(sx,-sz+(sz+south)*j/points) for j in range(points)]
        row += [(sx-2*sx*j/points,south) for j in range(points)]
        row += [(-sx,south-(sz+south)*j/points) for j in range(points)]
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
                on_path=side==0 and j==path_slot and z>-11.35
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
    loam,meadow=headland_finishes()
    ground=mesh('Turf apron, tidal shale and saddle trail',vertices,faces,
                [loam,'Clay',meadow,'Turf','Wet slate','Algal shale'],indices,True,3.65)
    uvs=ground.data.uv_layers.active.data
    for poly in ground.data.polygons:
        if poly.material_index in (0,2):
            for loop in poly.loop_indices:
                point=ground.data.vertices[ground.data.loops[loop].vertex_index].co
                uvs[loop].uv=((point.x+14)/28,(-point.y+19)/28)
            continue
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
            head=.5+.5*cos(s*1.02+side*2.4)
            height=rng.uniform(.21,.43)+head*.48
            if side==2:
                height*=.54+.35*head
            pts=[]
            # Outside is local -z. The bottom two arrises follow the water plane,
            # the upper arrises step back in irregular, broad slate layers.
            for y,front,back,end in [(-.28,-.012,-.52,.04),(.015,.012,-.58,.007),
                                     (height*.62,-rng.uniform(.025,.16),-.70,.0),
                                     (height*.77,-rng.uniform(.15,.31),-.62,.06)]:
                # Offset the top corners into splits and angle the bedrock strata.
                a=s+end;b=s+width-end;c=min(.19,width*.22)
                if y>.015:
                    a+=min(.12,width*.15)
                    b-=min(.08,width*.11)
                    front+=.16*head*(y/height)
                pts.append([(a+c,y,front),(b-c,y+.022,front),(b,y,front-.13),(b,y,back+.07),
                            (b-c,y,back),(a+c,y,back),(a,y,back+.13),(a,y+.005,front-.09)])
            # A sheltered patch belongs to the top face of a single slab.
            # Its narrow bevel stays blue-grey around the exposed wet edge.
            cap='Sheltered lichen' if rng.random()<.23 else 'Lichen slate'
            objects.append(rings('Rubbed slate',pts,['Wet slate','Slate',cap],
                                 lambda i,j: 0 if i==0 else (2 if i==2 and j in (2,3,4) else 1)))
            s+=width
        # Dry, cantilevered strata cast irregular silhouettes over the wet toe.
        # Their undersides stay above the water surface. The registered stone
        # face behind each ledge still meets the free-slip wall at the waterline.
        shelves={2:[(2.7,1.7,.41),(5.15,1.05,.48),(7.7,1.65,.62),(9.72,.85,.52)],
                 3:[(.67,1.03,.47),(2.07,1.16,.70),(3.44,.89,.40),
                    (5.27,1.47,.73),(7.49,1.13,.52)]}
        state=rng.getstate()
        for k,(along,width,reach) in enumerate(shelves.get(side,[])):
            y=.32+.068*cos(along)
            objects.append(stone('Root of the slate shelf',(along-.07*width,.105,-.41),
                                 (width*.93,.50,.82),.065*sin(along),['Wet slate','Slate','Lichen slate']))
            cap='Sheltered lichen' if k in (1,4) else 'Lichen slate'
            objects.append(stone('Overhanging slate shelf',(along,y,-.13+reach*.26),
                           (width,.25,reach*1.8),.15*sin(along),['Wet slate','Slate',cap]))
            if k%2==0:
                for phase in [-.34,.05,.49]:
                    objects.append(leaf('Sedgeland on the scarp',(along+.23*width,y+.15,-.18),
                                        pi*.46+phase,.34+.09*k,.22+.031*k,.071))
        rng.setstate(state)
        place(asset(['north','east','south','west'][side]+'-shore','Tide-worn slate '+str(side+1),objects,.061,'stone'),
              (origin[0],WATER,origin[1]),angle)


def leaf_mass(name,x,y,z,rx,ry,rz,palette):
    # A continuous lobed envelope rolls over the tips of the main branches.
    # Offset latitude bands avoid the sliced cheese-wheel silhouettes of stacked rings.
    count=11
    phase=rng.random()*tau
    rows=[]
    for i,latitude in enumerate([-.5*pi,-1.02,-.55,-.05,.43,.89,1.23,.5*pi]):
        row=[]
        for j in range(count):
            t=tau*(j+.25*sin(i))/count
            undulation=1+.087*sin(3*t+phase)+.028*cos(5*t-phase+i*.12)
            r=max(.025,cos(latitude))*undulation
            wobble=.024*r*cos(3*t+phase)
            row.append((x+rx*r*cos(t),y+ry*(sin(latitude)+wobble),z+rz*r*sin(t)))
        rows.append(row)
    return rings(name,rows,palette,lambda i,j: min(len(palette)-1,int(i>=2)+int(i>=5)),True)


def crown(name,x,y,z,rx,ry,rz):
    # Colour belongs to the whole foliar mass. Light rolls across the crown
    # without an extra painted latitude band competing with its cast shadow.
    colour='Leaf sun' if y>2.45 else 'Gorse'
    return [leaf_mass(name,x,y,z,rx*.98,ry*.85,rz*.86,[colour]),
            leaf_mass(name,x+rx*.52,y-ry*.13,z+rz*.20,rx*.65,ry*.63,rz*.60,
                      ['Gorse' if y>2.45 else 'Leaf shadow'])]


def tree():
    wood=['Bark','Bark','Bark gold','Bark','Bark shade','Bark']
    out=[]
    for i in range(6):
        t=i*tau/6+.15
        end=(.85*cos(t)-.15,-.09,.68*sin(t))
        out.append(taper('Buttressed root',[end,(end[0]*.57,.08,end[2]*.53),(.05,.56,0)],[.035,.15,.28],wood,10,True))
    out.append(taper('Weather-shaped trunk',[(0,-.07,0),(.0,.43,0),(.16,.80,-.02),(.48,1.15,0),(.85,1.47,-.03),(1.23,1.95,0)],
                     [.43,.34,.28,.24,.19,.10],wood,13,True))
    for i,(x,y,z,r) in enumerate([(-.37,1.83,-.23,.87),(.28,2.25,.53,1.13),(.93,2.57,-.34,1.12),
                                  (1.67,2.38,.14,1.17),(2.50,2.81,-.18,.93)]):
        root=(.14+.17*i,.82+.1*i,0)
        out.append(taper('Spreading limb',[root,((root[0]+x)*.5,y-.60,z*.66),(x-.06,y-.19,z),(x,y,z)],
                         [.19,.135,.08,.045],wood,9,True))
        out+=crown('Sunlit bent oak foliage',x,y,z,r,.52+.1*r,r*.85)
    return asset('wind-oak','Wind-pruned coast oak',out,.085,'organic')


def coastal_pine():
    # Open gaps between these wind-pruned shelves let the sky read through
    # the raised crown. Blue-green needles distinguish the recessive headland.
    wood=['Bark shade','Bark','Bark gold','Bark']
    out=[taper('Pine leaning into the cove',[(0,-.15,0),(.03,.61,.04),(.40,1.39,-.04),
                 (1.04,2.24,.01),(1.78,2.74,-.03)],[.32,.255,.19,.12,.042],wood,11,True)]
    for x,y,z,w,d in [(-.38,1.93,.12,.70,.55),(.32,2.36,-.38,1.13,.70),
                       (1.30,2.79,.01,1.22,.75),(2.04,2.98,-.12,.82,.54)]:
        root=(max(0.,x*.56),y-.74,0.)
        out.append(taper('Raking pine bough',[root,(x-.31,y-.31,z*.8),(x+.29,y-.01,z)],
                         [.13,.081,.045],wood,8,True))
        out.append(leaf_mass('Blue coastal pine fan',x,y,z,w,.24+d*.10,d,
                             ['Sage needles' if y>2.4 else 'Distant needles']))
    return asset('coastal-pine','Wind-shaped shore pine',out,.09,'organic')


def rockery():
    out=[]
    for i,(x,y,z,w,h,d,theta) in enumerate([(0,0,0,1.50,.60,.94,-.07),(.65,-.05,.06,.88,.43,.86,.17),(-.39,-.04,-.5,1.03,.41,.66,.3)]):
        crust='Sheltered lichen' if i==2 else 'Lichen slate'
        out.append(stone('Cleaved blue stone',(x,y+.13,z),(w,h,d),theta,['Wet slate','Slate',crust]))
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


def fescue_blade(x,z,yaw,reach,height,straw):
    # A continuous folded leaf, with each cross-section perpendicular to its
    # own centreline. Broad, overlapping basal sections survive the FVX bake
    # and the coarser game-camera mesh. The gold tip is part of the leaf.
    forward=Vector((cos(yaw),0,sin(yaw)))
    across=Vector((-sin(yaw),0,cos(yaw)))
    origin=Vector((x,-.085,z))
    centres=[origin+forward*(reach*t)+Vector((0,height*h,0))
             for t,h in [(0,0),(.14,.43),(.40,.82),(.74,1),(1,.99)]]
    rows=[]
    for i,(centre,width,thickness) in enumerate(zip(centres,[.105,.128,.109,.082,.026],[.079,.084,.071,.055,.022])):
        tangent=(centres[min(i+1,4)]-centres[max(i-1,0)]).normalized()
        fold=tangent.cross(across).normalized()
        rows.append([centre+width*a*across+thickness*b*fold
                     for a,b in [(-1,0),(-.42,.75),(.13,1),(1,.04),(.28,-.85),(-.48,-.71)]])
    return rings('Folded coastal fescue',rows,['Blade','Blade sun','Sun-dried fescue'],
                 lambda i,j: 2 if straw and i>=2 and j in (1,2) else int(j in (1,2)),True)


def rockrose():
    out=[]
    out.append(leaf_mass('Rooted mat of coastal thyme',.025,.018,.03,.83,.135,.34,
                         ['Moss shadow','Moss','Moss sun']))
    state=rng.getstate()
    matte_pigment('Sun-dried fescue',(.693,.591,.239),.92)
    for x,z,turn,weight in [(-.48,.10,.41,.75),(-.20,-.01,-.61,.89),
                             (.25,.10,.33,.71),(.52,.03,1.22,.89)]:
        for j in range(3):
            angle=turn+(j-1)*.59+rng.uniform(-.09,.09)
            scale=weight*rng.uniform(.87,1.09)
            out.append(fescue_blade(x,z,angle,.40*scale,.61*scale,straw=j==2))
    rng.setstate(state)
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
    state=rng.getstate()
    for px,pz,width,yaw in [(-.39,.10,.18,.52),(-.49,.06,.11,1.14),(.04,.19,.15,-.43),
                             (.47,.04,.087,.18),(.56,.016,.14,-.62)]:
        out.append(stone('Exposed rounded beach gravel',(px,.014,pz),(width,width*.32,width*.64),
                         yaw,['Clay','Lichen slate','Honey path'],.23,True))
    rng.setstate(state)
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
    for j in range(16):
        out.append(plank('Honey oak launch board',0,j*.151-1.17,.0,.72+rng.uniform(-.025,.025),.143,.078,rng.uniform(-.017,.017),
                         'Timber' if j%4 else 'Timber gold'))
    for x in [-.26,.26]:
        out.append(plank('Oak bearer',x,-.04,-.13,.09,2.49,.13,0,'Timber shade'))
    for i,(x,z,h) in enumerate([(-.38,.96,.42),(.38,.96,.48),(-.38,-1.09,.25),(.38,-1.09,.31)]):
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
    # A single limewashed masonry trunk keeps the tiny façade readable at
    # the play camera. The projecting foot and stepped sill belong to its mesh.
    courses=[(-.12,.535),(.035,.545),(.072,.535),(.085,.503),(.13,.497),
             (.29,.464),(.46,.440),(.64,.408),(.81,.386),(.90,.353),
             (.93,.350),(.94,.371),(.967,.368)]
    out.append(circular('Limewashed taper with foundation and sill',courses,'Chalk',24))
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
    scene.view_settings.view_transform='ACES 1.3'
    scene.view_settings.exposure=math.log2(1.035)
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
    gradient.inputs[1].default_value=(.19,.30,.52,1)
    gradient.inputs[2].default_value=(.17,.64,1.55,1)
    tree.links.new(ramp.outputs[0],gradient.inputs[0])
    sky_color=gradient.outputs[0]
    if sky.is_file():
        env=tree.nodes.new('ShaderNodeTexEnvironment')
        env.image=bpy.data.images.load(str(sky),check_existing=True)
        env.image.pack()
        cloud=tree.nodes.new('ShaderNodeMixRGB')
        cloud.inputs[0].default_value= .12/.45
        tree.links.new(sky_color,cloud.inputs[1])
        tree.links.new(env.outputs[0],cloud.inputs[2])
        sky_color=cloud.outputs[0]
    tree.links.new(sky_color,tree.nodes['Background'].inputs[0])
    # Display the full-radiance sky while its diffuse and glossy transport
    # follow the same two environment scales as the game lighting profile.
    rays=tree.nodes.new('ShaderNodeLightPath')
    strength=tree.nodes.new('ShaderNodeMapRange')
    strength.inputs['To Min'].default_value=.92
    strength.inputs['To Max'].default_value=.78
    tree.links.new(rays.outputs['Is Glossy Ray'],strength.inputs['Value'])
    camera_sky=tree.nodes.new('ShaderNodeMixRGB')
    tree.links.new(rays.outputs['Is Camera Ray'],camera_sky.inputs[0])
    tree.links.new(strength.outputs[0],camera_sky.inputs[1])
    camera_sky.inputs[2].default_value=(1,1,1,1)
    tree.links.new(camera_sky.outputs[0],tree.nodes['Background'].inputs[1])
    light=bpy.data.lights.new('Low sunny afternoon','SUN')
    light.energy,light.angle,light.color=5.78,.14,(1,.835,.565)
    sun=bpy.data.objects.new('Low sunny afternoon',light)
    scene.collection.objects.link(sun)
    sun.rotation_euler=(-bl(SUN)).to_track_quat('-Z','Y').to_euler()

    # Source-only art composition witnesses. The game owns its liquid and active hulls.
    water=bpy.data.materials.new('Reference | clear green cove water')
    water.use_nodes=True
    tree=water.node_tree
    bs=tree.nodes['Principled BSDF']
    bs.inputs['Base Color'].default_value=(.008,.233,.121,1)
    bs.inputs['Transmission Weight'].default_value=.10
    bs.inputs['Roughness'].default_value=.13
    bs.inputs['IOR'].default_value=1.333
    tc=tree.nodes.new('ShaderNodeTexCoord')
    tex=tree.nodes.new('ShaderNodeTexNoise')
    tex.inputs['Scale'].default_value=12.
    tex.inputs['Detail'].default_value=2.
    tree.links.new(tc.outputs['Object'],tex.inputs['Vector'])
    bump=tree.nodes.new('ShaderNodeBump')
    bump.inputs['Distance'].default_value=.028
    bump.inputs['Strength'].default_value=.36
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
    pigment('Honey path',(.62,.32,.14),(.92,.58,.26),.82,2)
    pigment('Clay',(.43,.28,.14),(.67,.47,.21),.87,3)
    pigment('Thyme',(.25,.4,.042),(.66,.73,.095),.84,2)
    pigment('Turf',(.25,.37,.12),(.5,.56,.18),.85,2)
    matte_pigment('Wet slate',(.275,.335,.365),.78)
    matte_pigment('Slate',(.405,.448,.515),.9)
    matte_pigment('Lichen slate',(.515,.518,.465),.93)
    pigment('Algal shale',(.044,.24,.24),(.09,.56,.37),.72,3)
    matte_pigment('Moss shadow',(.335,.395,.173),.96)
    matte_pigment('Moss',(.455,.52,.202),.97)
    matte_pigment('Moss sun',(.564,.6,.218),.97)
    pigment('Bark',(.43,.23,.1),(.68,.41,.19),.79,10)
    pigment('Bark gold',(.44,.27,.13),(.65,.42,.22),.75,9)
    pigment('Bark shade',(.25,.18,.12),(.4,.26,.14),.85,9)
    matte_pigment('Leaf shadow',(.245,.378,.166),.93)
    matte_pigment('Gorse',(.44,.543,.148),.93)
    matte_pigment('Leaf sun',(.6,.664,.157),.94)
    matte_pigment('Blade',(.407,.504,.162),.9)
    matte_pigment('Blade sun',(.552,.625,.21),.91)
    matte_pigment('Bell shade',(.788,.78,.648),.86)
    matte_pigment('Bell ivory',(.925,.914,.793),.85)
    pigment('Timber',(.49,.32,.16),(.75,.51,.25),.61,8)
    pigment('Timber gold',(.62,.39,.18),(.83,.59,.3),.58,8)
    pigment('Timber shade',(.32,.22,.13),(.51,.34,.17),.75,8)
    pigment('Hemp',(.62,.49,.28),(.88,.73,.47),.82,4)
    matte_pigment('Chalk',(.894,.873,.745),.91)
    matte_pigment('Chalk warm',(.815,.768,.618),.9)
    pigment('Mortar',(.54,.52,.45),(.67,.64,.54),.85,3)
    pigment('Vermilion',(.56,.16,.08),(.79,.28,.11),.47,3)
    pigment('Copper',(.36,.23,.12),(.65,.43,.23),.48,3)
    pigment('Lens',(.87,.61,.2),(.99,.84,.47),.32,1)
    pigment('Copper leaf',(.67,.32,.1),(.86,.46,.13),.72,3)
    pigment('Leaf amber',(.75,.38,.1),(.97,.58,.17),.7,3)
    matte_pigment('Distant needles',(.245,.38,.315),.94)
    matte_pigment('Sage needles',(.352,.472,.328),.94)
    matte_pigment('Sheltered lichen',(.475,.520,.325),.97)
    place(asset('headlands','Wooded headlands with central footpath',[terrain()],.18,'organic'))
    course()
    oak=tree();rock=rockery();lilies=lily()
    pine=coastal_pine()
    for key,x,z,yaw,s in [
        (oak,-7.0,-6.0,.06,1.35),(pine,-4.9,-6.7,.22,1),(oak,-2.75,-10.1,-.45,.72),
        (pine,-8.6,-10.6,1.03,1),(oak,2.75,-7.25,-.17,1.0),(pine,5.7,-10.10,.14,1),
        (oak,-8.4,-1.4,.5,1.0),(pine,9.8,-13,.67,1),(pine,-5.6,-15.6,1.75,1),
        (pine,.48,-16,-.59,1),(pine,4.74,-14.4,.94,1),(pine,9.81,-6.55,-.35,1),
        (oak,10.15,-4.25,1.04,.72)]:
        place(key,(x,grade(x,z)-.05,z),yaw,s)
    for x,z,s,a in [(-5.2,-5.15,1.3,.31),(-5.83,-4.99,.74,-.76),(-6.57,-4.00,.75,1.33),(-6.5,-2.0,.85,.85),(-3.9,-6.5,1.02,.10),
                     (2.3,-4.98,1.08,-.12),(4.7,-5.25,1.20,.49),(6.7,-3.4,1.25,.16),(5.69,-5.12,1.06,1.44),(6.45,-4.69,.73,-.73),
                     (6.65,1.1,.83,.49),(-6.28,3.83,.85,.53),(-4.72,5.21,.90,-.13),(.12,6.22,.64,.31),(3.70,4.97,.65,-.44)]:
        place(rock,(x,grade(x,z)-(.12 if z>HZ else .065),z),a,s)
    for x,z,s,a in [(-6.29,3.24,1.45,-.58),(-4.12,4.88,.90,0),(3.05,5.05,.96,1.61),(-6.21,-3.43,1.6,-1.35),
                      (-5.52,-5.12,.96,1.28),(4.79,-4.93,.90,.50),(6.24,1.84,1.2,.20),
                      (-6.32,1.78,1.31,2.01),(5.27,-6.91,1.03,-.56)]:
        place(lilies,(x,grade(x,z),z),a,s)
    scrub,fall=rockrose(),leaf_fall()
    for x,z,s,a in [(-5.79,-4.98,1.42,.79),(-4.97,-5.21,1.27,-.19),(-6.29,-4.45,1.18,.74),(-4.05,-5.12,1.26,-.17),(-2.64,-5.55,1.40,.41),(-1.14,-5.05,.82,1.34),
                      (1.95,-5.12,1.24,.45),(3.02,-5.60,1.56,-.13),(4.66,-5.36,1.24,.70),
                      (5.78,-4.96,1.21,-.76),(6.26,-4.58,1.38,.75),(6.49,-4.05,1.30,1.12),(6.57,-4.71,1.65,.21),(6.75,-2.71,1.37,1.15),(-5.62,4.92,1.33,-.14),
                      (-4.10,5.62,1.03,.46),(3.87,5.62,1.15,-.13)]:
        place(scrub,(x,grade(x,z)-.015,z),a,s)
    for x,z,yaw in [(-6.78,-5.80,-.5),(-3.85,-6.36,.62),(-2.46,-6.51,-.34),
                    (.17,-7.06,.81),(1.69,-7.48,-.67),(3.60,-6.35,.41),(5.74,-6.14,1.76),
                    (7.52,-4.22,.43),(7.73,-2.43,-.52),(-6.75,.17,.86),(1.84,5.57,.07)]:
        place(scrub,(x,grade(x,z)-.025,z),yaw)
    for x,z,s,a in [(-1.78,5.65,1.7,.58),(-.65,5.68,1.45,.11),(.95,5.38,1.26,1.37),(-3.35,5.79,1.28,1.98),(-1.27,-5.12,1.35,-.44)]:
        place(fall,(x,grade(x,z)+.013,z),a,s)
    for key,px,pz,yaw in [(rock,8.31,-.24,.48),(scrub,8.41,-.44,-.12),
                          (scrub,9.48,-.18,.62),(lilies,9.20,-1.31,-.16)]:
        place(key,(px,grade(px,pz)-.04,pz),yaw)
    place(dock(),(-4.68,WATER+.52,1.62),-1.52,1.27)
    x,z=8.86,-.72
    place(beacon(),(x,grade(x,z)-.155,z),.16,1.39)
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
