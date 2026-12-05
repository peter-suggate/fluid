"""Bracken Weir, an editable 1:12 garden village, built in the game's metre frame.

Blender --background --python-exit-code 1 --python tools/blender/dam_keeper_scenery.py
Pass -- --model to build and render before baking, or -- --bake for just the volumes.
"""
from pathlib import Path
import json
import math
import random
import subprocess
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from math import sin, cos, pi, tau

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT/'public/assets/dam-keeper'
SOURCE = ROOT/'assets/dam-keeper/bracken-weir.blend'
METADATA = ROOT/'lib/core/imported-assets/metadata/dam-keeper-valley.json'
SCRATCH = Path.home()/'code/me/fluid-scratch/games/scenes/dam-keeper'
LAYOUT = json.loads((ROOT/'lib/games/dam-keeper/dam-keeper.generated.json').read_text())
GRADES, MARK = LAYOUT['grades'], LAYOUT['markers']
CAMERA = dict(azimuth_rad=.54, elevation_rad=.49, distance_m=2.73, tanHalfFov=.424,
              target_m=dict(x=-.084, y=.40, z=-.48))
SUN = [.60, .72, .35]
SUN_COLOR = [1, .775, .533]
SUN_ENERGY = 3.68
rng = random.Random(2307)
mats, assets, placements = {}, {}, []
current = []


def xyz(p):
    return Vector((p[0], -p[2], p[1]))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2)+'\n')


def make_image(name, colors, color=False):
    height, width = colors.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=False)
    image.colorspace_settings.name = 'sRGB' if color else 'Non-Color'
    rgba = np.ones((height,width,4), np.float32)
    rgba[:,:,:3] = np.clip(colors, 0, 1)
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    return image


def patterned(name, hue, fleck, rough=.72, timber=False):
    """Two-scale pigment, grain and roughness retained by the FVX texture sampler."""
    n=96
    y,x=np.indices((n,n))/n
    seed=int.from_bytes(name.encode()[:8],'little')
    source=np.random.default_rng(seed).normal(size=(n,n))
    freq=np.fft.fftfreq(n)*n
    spectrum=np.fft.fft2(source)
    def band(b):
        field=np.fft.ifft2(spectrum*np.exp(-(freq[:,None]**2+freq**2)/b**2)).real
        return field/(field.std()+1.e-7)
    broad=.13*band(3)
    fine=.06*band(16)
    if timber: fine+=.052*np.sin(tau*13*y+1.2*band(2))
    k=np.clip(.4+broad+fine,0,1)
    colors=np.array(hue)+(np.array(fleck)-hue)*k[:,:,None]
    relief=broad*.8+fine*.23
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    m.diffuse_color=(*hue,1)
    tree=m.node_tree
    p=tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value=(*hue,1)
    p.inputs['Roughness'].default_value=rough
    normal=np.stack([np.roll(relief,1,1)-np.roll(relief,-1,1),
                     np.roll(relief,1,0)-np.roll(relief,-1,0),np.ones_like(k)],axis=-1)
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    for key,data in [('Base Color', colors),('Roughness',(rough+fine*.24)[:,:,None]),('Normal',normal*.5+.5)]:
        tex=tree.nodes.new('ShaderNodeTexImage')
        tex.image=make_image(name+' • '+key,data,key=='Base Color')
        sock=tex.outputs[0]
        if key=='Normal':
            conv=tree.nodes.new('ShaderNodeNormalMap')
            tree.links.new(sock,conv.inputs['Color'])
            sock=conv.outputs[0]
        tree.links.new(sock,p.inputs[key])
    mats[name]=m


def mesh(name, verts, faces, mat, smooth=False, indices=None):
    me=bpy.data.meshes.new(name)
    me.from_pydata([xyz(p) for p in verts],[],faces)
    me.update()
    for k in [mat] if isinstance(mat,str) else mat:
        me.materials.append(mats[k])
    if indices: me.polygons.foreach_set('material_index',indices)
    bm=bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(me)
    bm.free()
    me.update()
    uv=me.uv_layers.new(name='Physical scale')
    for f in me.polygons:
        f.use_smooth=smooth
        axis=max(range(3),key=lambda a:abs(f.normal[a]))
        i,j=[(1,2),(0,2),(0,1)][axis]
        for li in f.loop_indices:
            v=me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv=(v[i]*3.4,v[j]*3.4)
    o=bpy.data.objects.new(name,me)
    bpy.context.collection.objects.link(o)
    current.append(o)
    return o


def weathered_normals(obj, blend):
    """Roll the light over worn edges while keeping each broad face legible."""
    me=obj.data
    normals=[None]*len(me.loops)
    for face in me.polygons:
        face.use_smooth=True
    me.update()
    for face in me.polygons:
        for index in face.loop_indices:
            corner=me.vertices[me.loops[index].vertex_index].normal
            normals[index]=tuple(face.normal.lerp(corner,blend).normalized())
    me.normals_split_custom_set(normals)
    return obj


def loft(name, rings, mat, smooth=False):
    n=len(rings[0]); k=len(rings)
    faces=[tuple(reversed(range(n))),tuple(range((k-1)*n,k*n))]
    faces += [(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(k-1) for j in range(n)]
    return mesh(name,[v for row in rings for v in row],faces,mat,smooth)


def block(name,c,size,mat,bevel=.012,tilt=0):
    x,y,z=c; a,b,d=(q/2 for q in size)
    e=min(bevel,a*.38,b*.38,d*.38)
    rings=[]
    for yy, inset in [(-b,e*.6),(-b+e,0),(b-e,0),(b,e*.6)]:
        w,h=a-inset,d-inset
        ring=[(-w+e,-h),(w-e,-h),(w,-h+e),(w,h-e),(w-e,h),(-w+e,h),(-w,h-e),(-w,-h+e)]
        rings.append([(x+xx,y+yy*cos(tilt)-zz*sin(tilt),z+zz*cos(tilt)+yy*sin(tilt)) for xx,zz in ring])
    obj=loft(name,rings,mat)
    if name in ('Dressed cap','Quarried ashlar','Buttress course','Tapered pilaster course','Pilaster cap'):
        weathered_normals(obj,.07)
    return obj


def tube(name,points,rads,mat,n=8, smooth=True):
    rings=[]
    for i,p in enumerate(points):
        t=(Vector(points[min(i+1,len(points)-1)])-Vector(points[max(i-1,0)])).normalized()
        a=t.cross(Vector((0,1,0)) if abs(t.y)<.9 else Vector((0,0,1))).normalized()
        b=t.cross(a)
        rings.append([Vector(p)+rads[i]*(a*cos(tau*j/n)+b*sin(tau*j/n)) for j in range(n)])
    return loft(name,rings,mat,smooth)


def rock(name,c,size,mat,seed=0):
    x,y,z=c; a,b,d=size
    rr=random.Random(seed)
    n=10
    rad=[rr.uniform(.83,1.12) for j in range(n)]
    rings=[]
    for k,(h,s) in enumerate([(-.86,.53),(-.53,.93),(.2,1),(.71,.8),(.98,.35)]):
        rings.append([(x+a*(cos(tau*j/n+.07*k)*s*rad[j]+.07*h),
                       y+b*(h+.095*sin(j*3+k)),
                       z+d*sin(tau*j/n+.07*k)*s*rad[j]) for j in range(n)])
    obj=loft(name,rings,mat)
    if name in ('Split slate','Cushion of moss','Foreground slate and moss','Moss in the slate fissure'):
        weathered_normals(obj,.44)
    return obj


def asset(key,label,cell,surface):
    """Each separate closed model keeps editable geometry and its baked surface."""
    key='keeper-'+key
    for ob in bpy.context.selected_objects: ob.select_set(False)
    for ob in current: ob.select_set(True)
    bpy.context.view_layer.objects.active=current[0]
    bpy.ops.export_scene.gltf(filepath=str(PUBLIC/(key+'.glb')),use_selection=True,export_format='GLB')
    coll=bpy.data.collections.new(label)
    for ob in current:
        for old in list(ob.users_collection): old.objects.unlink(ob)
        coll.objects.link(ob)
    coll.use_fake_user=True
    current.clear()
    assets[key]=(coll,surface,dict(id=key,name=label,mesh=key+'.glb',volume=key+'.fvx.gz',cellSize=cell,bandCells=2))
    return key


def place(key,p=(0,0,0),yaw=0,contact=False):
    placements.append(dict(asset=key,origin=list(p),yaw=yaw,surface=assets[key][1],contact=contact))


def instance(key,p,yaw):
    o=bpy.data.objects.new(assets[key][0].name,None)
    o.instance_type='COLLECTION'
    o.instance_collection=assets[key][0]
    o.location=xyz(p)
    o.rotation_euler.z=yaw
    o.empty_display_size=.035
    bpy.context.scene.collection.objects.link(o)


def masonry_finishes():
    # One quiet hue per course. A broad sediment band supplies just enough
    # variation to describe close-up stone without speckling the sunlit planes.
    ashlar={'Ashlar rose':(.540,.477,.454),'Ashlar honey':(.556,.502,.435),
            'Ashlar blue':(.474,.463,.480),'Ashlar fawn':(.568,.527,.469)}
    solids={'Lime bedding':(.427,.397,.362),'Coping velvet':(.458,.521,.207),
            'Coping thyme':(.390,.460,.202),'Dry moss tip':(.506,.548,.230),
            'Old gate bronze':(.530,.389,.193),'Turned chestnut':(.464,.309,.185)}
    n=128
    y,x=np.indices((n,n))/n
    for i,(name,color) in enumerate({**ashlar,**solids}.items()):
        mat=bpy.data.materials.new(name);mat.use_nodes=True
        plate=mat.node_tree.nodes['Principled BSDF']
        linear=tuple(((v+.055)/1.055)**2.4 for v in color)
        plate.inputs['Base Color'].default_value=(*linear,1)
        plate.inputs['Roughness'].default_value=.80 if name in ashlar else .84
        mat.diffuse_color=(*linear,1)
        if name in ashlar:
            phase=i*.73
            sediment=.63*np.sin(tau*(x+y)+phase)+.37*np.sin(tau*(x-2*y)+phase)
            pigment=np.asarray(color)+sediment[:,:,None]*np.array([.008,.006,.005])
            tex=mat.node_tree.nodes.new('ShaderNodeTexImage')
            tex.image=make_image(name+' • mineral wash',pigment,True)
            mat.node_tree.links.new(tex.outputs['Color'],plate.inputs['Base Color'])
        mats[name]=mat


def coping_moss(lip,top,centre,length,width,forward,height,phase,material):
    """A single watertight velvet mat wrapping over the capstone's eased lip."""
    sides=20
    def point(r,a,offset):
        scallop=1+.164*cos(3*a+phase)+.097*sin(5*a-phase)
        u=forward+width*r*(scallop*cos(a)+.15*sin(3*a+phase)*r)
        z=centre+length*r*(scallop*sin(a)+.105*cos(2*a+phase)*r)
        radius=.015
        arc=pi*radius/2
        if u < -radius: return (lip+u,top+offset,z)
        if u < arc-radius:
            t=(u+radius)/radius
            return (lip-radius+(radius+offset)*sin(t),top-radius+(radius+offset)*cos(t),z)
        return (lip+offset,top-radius-(u-arc+radius),z)
    vertices=[];faces=[]
    for lower in (False,True):
        centre_index=len(vertices)
        vertices.append(point(0,0,-.012 if lower else height))
        for j,r in enumerate((.35,.70,1)):
            ring=len(vertices)
            for k in range(sides):
                a=tau*k/sides
                offset=-.012 if lower else .002+height*(1-r*r)*(.97+.055*cos(2*a+phase)*r)
                vertices.append(point(r,a,offset))
            for k in range(sides):
                t=(k+1)%sides
                face=(centre_index,ring+k,ring+t) if j==0 else (ring-sides+k,ring+k,ring+t,ring-sides+t)
                faces.append(tuple(reversed(face)) if lower else face)
    lower_base=1+3*sides
    for k in range(sides):
        t=(k+1)%sides
        upper=1+2*sides
        faces.append((upper+k,lower_base+upper+k,lower_base+upper+t,upper+t))
    return mesh('Velvet moss over capstone',vertices,faces,material,True)


def masonry():
    dam=MARK['dam']; x0,y0,z0=dam['min']; x1,y1,z1=dam['max']
    stones=['Ashlar rose','Ashlar honey','Ashlar blue','Ashlar fawn']
    block('Internal lime bedding',((x0+x1)/2,(y1+y0)/2,(z1+z0)/2),
          (x1-x0-.022,y1-y0-.023,z1-z0-.012),'Lime bedding',.005)
    joints=[y0,.169,.325,.455,.598,.728,.858,.949,y1]
    for row,(base,top) in enumerate(zip(joints,joints[1:])):
        z=z0
        while z<z1-.002:
            w=rng.uniform(.16,.25) if row!=7 else rng.uniform(.17,.29)
            if z1-z-w<.10: w=z1-z
            end=z+w
            depth=(x1-x0)+(.018 if row==7 else rng.uniform(-.002,.004))
            block('Dressed cap' if row==7 else 'Quarried ashlar',((x0+x1)/2,(base+top)/2,(z+end)/2),
                  (depth,top-base-.0085,w-.0085),rng.choice(stones),rng.uniform(.0145,.0175))
            z=end
    for op in LAYOUT['terrain']:
        if op['op']=='fill' and abs(op['min'][0]-x1)<.001 and abs(op['max'][0]-x1-.10)<.001:
            lo,hi=op['min'],op['max']
            for j in range(4):
                block('Buttress course',((lo[0]+hi[0])*.5,(j+.5)*hi[1]/4,(lo[2]+hi[2])*.5),
                      (.105,hi[1]/4-.011,hi[2]-lo[2]+.006),stones[j],.016)
    for z in [-.85,-.45,.45,.85]:
        # Shallow pilasters laid into the existing contact face.
        for j in range(4):
            block('Tapered pilaster course',(x1+.001,.55+j*.103,z),
                  (.038-j*.005,.094,.152-j*.013),'Ashlar honey' if j%2 else 'Ashlar rose',.014)
        block('Pilaster cap',(x1+.005,.911,z),(.031,.046,.143),'Ashlar fawn',.012)
    # A bronze spindle and crossbar mark the gate on its far cap, readable
    # in silhouette against the reservoir. They are clear of the patch band.
    valve_x=(x0+x1)*.5; valve_z=-.82
    block('Bronze gate pedestal',(valve_x,1.020,valve_z),(.103,.042,.085),'Ashlar blue',.007)
    tube('Valve stem',[(valve_x,1.037,valve_z),(valve_x,1.141,valve_z)],[.013,.012],'Old gate bronze',10)
    tube('Turn handle',[(valve_x-.074,1.135,valve_z),(valve_x+.074,1.135,valve_z)],
         [.013,.013],'Turned chestnut',10)
    for offset in [-.072,.072]:
        rock('End of turned handle',(valve_x+offset,1.135,valve_z),(.017,.017,.017),'Old gate bronze',12)
    for z,length,width,forward,height,phase,material in [
        (-.79,.125,.078,-.031,.019,.9,'Coping thyme'),(-.49,.057,.056,-.085,.018,2.5,'Coping velvet'),
        (-.14,.139,.086,-.044,.022,.3,'Coping velvet'),(.26,.079,.063,-.084,.018,1.4,'Coping thyme'),
        (.59,.136,.083,-.047,.021,2.1,'Coping velvet'),(.91,.065,.060,-.047,.018,.7,'Dry moss tip')]:
        coping_moss(x1+.009,y1,z,length,width,forward,height*.66,phase,material)
    for i,z in enumerate([-.85,-.45,.45,.85]):
        base=GRADES['hill'] if abs(z)>.8 else GRADES['meadow']
        rock('Moss at a buttress toe',(-.253,base+.009,z),(.027,.018,.062),'Coping thyme',930+i)
    place(asset('weir','Dressed slate weir',.013,'stone'),contact=True)


def profile(x,z):
    # The closed land is split at the exact gameplay box boundaries.
    h=GRADES['bed'] if x<-.35 else GRADES['meadow'] if x<1 else GRADES['village']
    if x>=-.35 and abs(z)>=.80: h=GRADES['hill']
    if .15<x<.65 and -.70<z<-.25: h=.15
    return h


def outer_height(x,z):
    xx=min(1.999,max(-1.999,x)); zz=min(.999,max(-.999,z))
    base=profile(xx,zz)
    dist=math.hypot(x-xx,z-zz)
    ramp=min(1,dist/.40); ease=ramp*ramp*(3-2*ramp)
    verge=.82 if xx<-.35 else base+.12
    wave=.15*sin(2.2*x+.8*z)+.12*sin(1.4*z-x)+.07*cos(2.9*z)
    if xx<-.35:
        # The live water stops exactly at the domain perimeter. The natural
        # bank continues from that plane, including across the upstream end.
        base=GRADES['water']+.025+.008*sin(z*13+x*11)
    return (1-ease)*base+ease*(verge+wave*.54)+max(0,dist-.45)*(.055+.022*sin(x))


def ground_tile(name,x0,x1,z0,z1,base,outer,step,joined=None):
    # Give the top its own tessellation. The closed bottom and side walls can be
    # cut, including at a riser or across the edge of a cell.
    nx=max(1,math.ceil((x1-x0)/step)); nz=max(1,math.ceil((z1-z0)/step))
    points=[]; faces=[]; ids=[]
    def index(i,j): return i*(nz+1)+j
    for i in range(nx+1):
        for j in range(nz+1):
            x=x0+(x1-x0)*i/nx;z=z0+(z1-z0)*j/nz
            if 0<i<nx and 0<j<nz:
                x+=rng.uniform(-.22,.22)*(x1-x0)/nx
                z+=rng.uniform(-.22,.22)*(z1-z0)/nz
            y=outer_height(x,z) if outer else base
            # Rounded turf ridges stay inside half a gameplay cell at contact.
            if outer or base>.16:
                y+=.006*sin(10*x+1.3*sin(8*z))+.005*sin(18*z-6*x)+.0016*sin(35*x+12*z)
            else:
                y+=.003*(sin(18*x+9*z)+.35*sin(36*z-19*x))
            points.append((x,y,z))
    for i in range(nx):
        for j in range(nz):
            a=index(i,j);b=index(i+1,j);c=index(i+1,j+1);d=index(i,j+1)
            for f in ((a,b,c),(a,c,d)):
                mat=5 if base is not None and base<=.16 else 0
                faces.append(f);ids.append(mat)
    edge=[index(i,0) for i in range(nx)]+[index(nx,j) for j in range(nz)]+[index(i,nz) for i in range(nx,0,-1)]+[index(0,j) for j in range(nz,0,-1)]
    if joined is not None:
        joined.append((points,faces,ids,edge))
        return
    bottom=[]
    for a in edge:
        x,_,z=points[a];bottom.append(len(points));points.append((x,-.078,z))
    for j,a in enumerate(edge):
        k=(j+1)%len(edge);faces.append((a,edge[k],bottom[k],bottom[j]));ids.append(6)
    faces.append(tuple(reversed(bottom)));ids.append(6)
    return ground_mesh(name,points,faces,ids)


def ground_mesh(name,points,faces,ids):
    obj=mesh(name,points,faces,['Painted meadow','Moss','Meadow','Sunlit turf','Ochre earth','River gravel','Loam'],indices=ids)
    uv=obj.data.uv_layers.active
    for face in obj.data.polygons:
        if face.material_index!=0: continue
        for loop in face.loop_indices:
            p=obj.data.vertices[obj.data.loops[loop].vertex_index].co
            uv.data[loop].uv=((p.x+6)/11,(-p.y+6)/10)
    return obj


def continuous_valley(tiles):
    """Stitch the top across equal grades and retain walls only at real steps.

    Boundary chains include every incident terrace height at a corner so the
    single closed mesh remains manifold even at the edge of the reedbed.
    """
    points=[]; faces=[]; materials=[]; vertices={}; columns={}; edges={}
    base=-.078
    def vertex(p):
        key=tuple(round(n,8) for n in p)
        if key not in vertices:
            vertices[key]=len(points)
            points.append(key)
        return vertices[key]
    def point2(v):
        x,_,z=points[v]
        return x,z
    def face(indices,material):
        faces.append(indices)
        materials.append(material)
    for tile,triangles,ids,edge in tiles:
        top=[vertex(p) for p in tile]
        floor=[vertex((x,base,z)) for x,_,z in tile]
        for tri,mat in zip(triangles,ids):
            face(tuple(top[v] for v in tri),mat)
            face(tuple(floor[v] for v in reversed(tri)),6)
        for i,a in enumerate(edge):
            u,v=top[a],top[edge[(i+1)%len(edge)]]
            # Canonical XZ orientation for pairing columns on either side.
            if point2(u)>point2(v): u,v=v,u
            key=(point2(u),point2(v))
            edges.setdefault(key,[]).append((u,v))
            for idx in (u,v): columns.setdefault(point2(idx),set()).add(idx)
    for (a,b),spans in edges.items():
        if len(spans)==1:
            for x,z in (a,b): columns[(x,z)].add(vertex((x,base,z)))
        elif len(spans)!=2: raise ValueError('Non-manifold meadow boundary')
    for (a,b),spans in edges.items():
        outside=len(spans)==1
        if outside:
            spans=spans+[(vertex((a[0],base,a[1])),vertex((b[0],base,b[1])))]
        if spans[0]==spans[1]: continue
        low,high=sorted(spans,key=lambda span:points[span[0]][1])
        def chain(at,lo,hi):
            return sorted((v for v in columns[at] if points[lo][1]<=points[v][1]<=points[hi][1]),
                          key=lambda idx:points[idx][1])
        wall=chain(a,low[0],high[0])+list(reversed(chain(b,low[1],high[1])))
        # The low village step has a living turf face; higher exposed banks
        # and the hollow reedbed expose the soil beneath their turf.
        turf=not outside and points[high[0]][1]-points[low[0]][1]<.12
        face(wall,0 if turf else 6)
    return ground_mesh('Continuous green, reedbed and village terrace',points,faces,materials)


def land():
    tiles=[]
    for x0,x1 in zip([-2,-.35,.15,.65,1],[-.35,.15,.65,1,2]):
        for z0,z1 in zip([-1,-.8,-.70,-.25,.80],[-.8,-.70,-.25,.80,1]):
            h=profile((x0+x1)/2,(z0+z1)/2)
            ground_tile('Terrace and planted meadow',x0,x1,z0,z1,h,False,.078,tiles)
    continuous_valley(tiles)
    # The clay walk has shallow, asymmetric clusters of grit, especially where
    # feet disturb its verge. Keep their tops within the terrain contact band.
    pathstones=random.Random(14992)
    for cx,cz in [(-.14,.53),(-.12,.39),(-.10,.175),(.033,.082),(.32,-.064),
                  (.65,.038),(.88,.068),(1.05,.19),(1.15,.30),(1.29,.41),
                  (1.39,.565),(.88,-.392),(.67,-.539),(1.21,-.245)]:
        for i in range(pathstones.randint(2,4)):
            x=cx+pathstones.uniform(-.029,.029);z=cz+pathstones.uniform(-.037,.037)
            y=profile(x,z)+.006*sin(10*x+1.3*sin(8*z))+.005*sin(18*z-6*x)
            rock('Worn flint in the clay walk',(x,y+.004,z),
                 (pathstones.uniform(.016,.035),pathstones.uniform(.007,.011),pathstones.uniform(.013,.029)),
                 pathstones.choice(['Flint in clay','Dry ochre clod','Dry ochre clod']),90+i)
    # The masonry inlet follows the authored slit. Build its soffit from
    # separate worn slabs within the collision envelope. The flanking bank is
    # rooted against the source, leaving the central jet completely open.
    for label,lo,hi in [('Wet spring sill',.85,.90),('Spring arch lintel',1.0,1.10)]:
        for j in range(3):
            z=-.2+(j+.5)*.4/3
            block(label,(-1.925,(hi+lo)/2,z),(.155,hi-lo-.002,.4/3-.001),
                  ['Bluestone','Pale grit','Greywacke'][j],.010)
    for sign in [-1,1]:
        for j in range(2):
            block('Worn spring jamb',(-1.925,.925+.05*j,sign*.15),(.155,.049,.103),'Greywacke',.007)
        rock('Rock embracing the spring',(-1.96,.927,sign*.20),(.105,.121,.085),'Bluestone',430+sign)
        rock('Wet moss around spring',(-1.955,1.018,sign*.20),(.094,.036,.069),'Moss dark',438+sign)
        for j in range(3):
            rock('Overhanging heather cushion',(-1.954+.033*j,1.101,sign*(.187-.034*j)),
                 (.081,.027,.055),['Moss','Meadow','Moss dark'][j],451+j+sign)
    # An earthen toe supports the portal above its fluctuating waterline.
    rock('Spring foundation',(-1.956,.81,0),(.105,.052,.203),'River gravel',36)
    for side in [-1,1]:
        for j in range(3):
            x=-.35
            while x<1.999:
                end=min(2,x+rng.uniform(.17,.30))
                floor=GRADES['village'] if x>=1 else GRADES['meadow']
                low=floor+(GRADES['hill']-floor)*j/3
                high=floor+(GRADES['hill']-floor)*(j+1)/3
                z=side*(.8+.023)
                block('Garden terrace shelf',((x+end)/2,(low+high)/2,z),
                      (end-x-.014,high-low-(.023 if j==2 else .012),.062),rng.choice(['Ashlar blue','Ashlar honey','Ashlar rose']),.016)
                x=end
    local=random.Random(1279)
    for side in [-1,1]:
        for xx in [-.23,.02,.26,.57,.88,1.36,1.54,1.89]:
            for j in range(local.randint(2,4)):
                x=xx+local.uniform(-.083,.083)
                z=side*local.uniform(.802,.828)
                rock('Scalloped turf edge',(x,.643+local.uniform(-.014,.005),z),
                     (local.uniform(.045,.077),local.uniform(.015,.032),.030),local.choice(['Coping thyme','Coping velvet','Dry moss tip']),450+j)
            for j in range(2):
                x=xx+local.uniform(-.045,.045)
                tube('Terrace root',[(x,.655,side*.826),(x+.007,.625,side*.802),
                                      (x-.012,.578,side*.791),(x-.004,.548,side*.802)],
                     [.009,.008,.005,.0025],'Alder bark',6)
    place(asset('valley','Reservoir bed, meadow paths and stepped village green',.029,'organic'),contact=True)
    for x0,x1,z0,z1 in [(-6,-2,-6,4),(2,5,-6,4),(-2,2,-6,-1),(-2,2,1,4)]:
        ground_tile('Rising garden',x0,x1,z0,z1,None,True,.16)
    for k,(xx,zz,w,h,d) in enumerate([(-.17,1.24,.118,.062,.073),(-.30,1.25,.11,.065,.075),
                                      (.41,1.31,.085,.043,.061)]):
        yy=outer_height(xx,zz)
        rock('Foreground slate and moss',(xx,yy+.004,zz),(w,h,d),'Greywacke' if k%2 else 'Bluestone',48+k)
        rock('Moss in the slate fissure',(xx-.016,yy+h*.77,zz+.009),
             (w*.74,h*.31,d*.69),'Coping thyme' if k%2 else 'Coping velvet',6+k)
    place(asset('garden','Outer wooded garden',.065,'organic'))


def roof_tile(x,y,z,w,length,angle,mat):
    # The hips of each fired pantile lift a little at the edges.
    rings=[]
    for t,frac in [(-length/2,.92),(-length/2+.010,1),(length/2-.009,1),(length/2,.91)]:
        shape=[(-.5,-.005),(-.37,-.008),(.25,-.007),(.5,-.004),(.5,.003),(.38,.012),(.14,.012),(-.08,.007),(-.42,.004),(-.5,.002)]
        # A staggered, scalloped nose and a convex roll catch the sun on the lower lap.
        flow=1 if angle>0 else -1
        row=[]
        for s,h in shape:
            rim=flow*.008*(1-min(1,2*abs(s))**2) if t*flow>length*.40 else 0
            along=t+rim
            crown=h+.006*(1-min(1,2*abs(s))**2)
            row.append((x+s*w*frac,y+crown*cos(angle)-along*sin(angle),z+along*cos(angle)+crown*sin(angle)))
        rings.append(row)
    weathered_normals(loft('Hand-pressed pantile',rings,mat),.46)


def cottage(key,half_timber=False,dormer=False):
    width,depth,eaves,pitch=.58,.45,.34,.31
    if half_timber: width,depth,eaves,pitch=.54,.49,.39,.34
    base=.055
    block('Dressed stone plinth',(0,base/2,0),(width+.025,base,depth+.025),'Pale grit',.009)
    block('Limewashed walls',(0,(eaves+base)/2,0),(width,eaves-base,depth),'Limewash',.014)
    # Ridge along x. The proper gable receives timberwork and a second window.
    verge=.052
    pent=[(-depth/2,eaves-.01),(depth/2,eaves-.01),(0,eaves+pitch)]
    loft('Limewash gables',[[(x,h,z) for z,h in pent] for x in [-width/2,width/2]],'Limewash')
    tile_mats=['Pantile','Copper clay','Fired clay','Rose clay']
    for sign in [-1,1]:
        angle=sign*math.atan2(pitch,depth/2+verge); length=math.hypot(pitch,depth/2+verge)
        block('Deep timber eave',(0,eaves+pitch*.485-.014,sign*(depth/2+verge)*.50),(width+verge*2,.032,length+.03),'Fired clay',.009,angle)
        count=7
        for r in range(5):
            z=sign*(depth/2+verge)*(1-(r+.40)/5)
            y=eaves+pitch*(r+.40)/5+.028
            spans=[(i/count,(i+1)/count) for i in range(count)]
            if r%2:
                spans=[(max(0,(i-.5)/count),min(1,(i+.5)/count)) for i in range(count+1)]
            for a,b in spans:
                w=(width+2*verge)*(b-a)
                x=(width+2*verge)*((a+b)/2-.5)
                roof_tile(x,y+rng.uniform(-.002,.002),z,w+.002,length/5+.022,angle,rng.choice(tile_mats))
    for j in range(7):
        x=(j+.5-3.5)*(width+2*verge)/7
        tube('Terracotta ridge cap',[(x-(width+2*verge)/14,eaves+pitch+.02,0),(x+(width+2*verge)/14,eaves+pitch+.02,0)],
             [.030,.027],tile_mats[j%4],9)
    # Arched oak doors and boarded shutters on the long facade.
    dx=.095;face=depth/2+.010
    def door_outline(w, h):
        return [(-w/2,0),(w/2,0)]+[(w/2*cos(j*pi/10),h-w/2+w/2*sin(j*pi/10)) for j in range(11)]
    def door_shape(w,h,z,name,mat):
        loft(name,[[(dx+x,base+y,zz) for x,y in door_outline(w,h)] for zz in [z-.013,z]],mat)
    door_shape(.135,.235,face+.003,'Arched stone door surround','Honey stone')
    door_shape(.103,.211,face+.011,'Arched oak door','Oak plank')
    for j in [-1,0,1]:
        x=dx+j*.022
        tube('Door plank joint',[(x,base+.006,face+.013),(x,base+.191,face+.013)],[.002,.002],'Oak',5)
    rock('Bronze latch',(dx+.035,base+.09,face+.014),(.008,.009,.007),'Bronze',1)
    for s in [-1,1]:
        # Windows on x gables and south/front elevation.
        block('Recessed gable window',(s*(width/2+.003),.205,-.035),(.015,.129,.125),'Oak',.004)
        block('Blue green glazing',(s*(width/2+.011),.205,-.035),(.012,.103,.098),'Glazing',.004)
        for h in [.203,.247]: block('Oak transom',(s*(width/2+.017),h,-.035),(.009,.009,.105),'Honey stone',.003)
        block('Oak mullion',(s*(width/2+.018),.205,-.035),(.008,.106,.010),'Honey stone',.002)
        for zz in [-.125,.055]: block('Green gable shutter',(s*(width/2+.015),.204,zz),(.015,.125,.04),'Shutter',.004)
    block('Front window surround',(-.131,.211,face),(.143,.153,.025),'Honey stone',.006)
    block('Blue green glazing',(-.131,.211,face+.011),(.117,.126,.016),'Glazing',.004)
    for h in [.197,.248]: block('Painted window bar',(-.131,h,face+.020),(.113,.008,.007),'Oak plank',.002)
    block('Painted mullion',(-.131,.211,face+.02),(.009,.124,.009),'Oak plank',.002)
    for x in [-.227,-.037]:
        block('Sage shutters',(x,.211,face+.01),(.045,.144,.020),'Shutter',.004)
        for h in [.173,.25]: block('Shutter crosspiece',(x,h,face+.022),(.047,.010,.008),'Sea green',.003)
    block('Doorstep',(dx,.026,face+.035),(.159,.048,.083),'Greywacke',.008)
    chimney_x=width*.25;bottom=eaves+pitch*.58
    block('Chimney stack',(chimney_x,bottom+.096,-.085),(.087,.195,.076),'Fired clay' if half_timber else 'Limewash',.007)
    block('Flashing and crown',(chimney_x,bottom+.191,-.085),(.104,.024,.089),'Rose clay',.005)
    for x in [chimney_x-.022,chimney_x+.021]:
        tube('Chimney pot',[(x,bottom+.19,-.085),(x,bottom+.25,-.085),(x,bottom+.255,-.085)],[.016,.014,.017],'Copper clay',9)
    if half_timber:
        for s in [-1,1]:
            xx=s*(width/2+.009)
            for a,b in [((xx,eaves,-depth*.5),(xx,eaves,depth*.5)),((xx,eaves,0),(xx,eaves+pitch,0)),
                        ((xx,eaves,-.16),(xx,eaves+.19,0)),((xx,eaves,.16),(xx,eaves+.19,0))]:
                tube('Hand-hewn gable framing',[a,b],[.013,.012],'Oak',5,False)
    if half_timber:
        # The lane-facing gable has its own arched entry, trellis and lavender.
        gx=-width/2-.012; gz=.095
        for w,h,xx,mat in [(.143,.242,gx,'Honey stone'),(.115,.220,gx-.012,'Oak plank')]:
            loft('Gable entry', [[(q,base+y,gz+z) for z,y in door_outline(w,h)] for q in [xx,xx-.012]],mat)
        for z in [-.021,.017]:
            tube('Door seam',[(gx-.026,base+.007,gz+z),(gx-.026,base+.198,gz+z)],[.002,.002],'Oak',5)
        block('Gable step',(gx-.033,.027,gz),(.083,.048,.161),'Pale grit',.007)
        for i in range(8):
            h=.10+i*.037
            z=-.17+.022*sin(i*.9)
            leaf('Climbing clematis',(gx-.015,h,z),pi*.45,.032,.051,.017,'Leaf')
            if i in [2,3,5,7]:
                for side in [-1,1]:
                    rock('Clematis blossom',(gx-.032,h+.013,z+side*.012),(.011,.014,.012),'Clematis',i)
    # A staved barrel sits at the eave. Its curved hoops retain their relief.
    px,pz=-.26,.30
    def barrel_ring(h,r):
        return [(px+r*cos(tau*j/12),h,pz+r*sin(tau*j/12)) for j in range(12)]
    loft("Coopered oak barrel",[barrel_ring(h,r) for h,r in [(0,.028),(.009,.034),(.050,.041),(.090,.034),(.096,.031)]],'Oak plank')
    for h,r in [(.018,.036),(.075,.038)]: loft('Iron hoop',[barrel_ring(h,r),barrel_ring(h+.005,r)],'Mortar')
    if dormer:
        arch_x=-.13
        rings=[]
        for zz in [.095,.155]:
            rings.append([(arch_x+.073*cos(i*pi/12),eaves+.175+.064*sin(i*pi/12),zz) for i in range(13)])
        loft('Arched dormer front',rings,'Limewash')
        block('Dormer glazing',(arch_x,eaves+.190,.159),(.067,.041,.012),'Glazing',.005)
        pts=[(arch_x+.078*cos(i*pi/12),eaves+.175+.072*sin(i*pi/12),.158) for i in range(13)]
        tube('Curved terracotta dormer lip',pts,[.012]*13,'Pantile')
    # Smaller actual houses on the upper terraces give the village its depth.
    size=.86 if half_timber else .81 if dormer else .68
    for o in current:
        # The eaves dip with the hand-hewn ridge. All roof layers and the
        # gables receive the same bend so no tile sinks into its timber bed.
        for v in o.data.vertices:
            x,z,y=v.co.x,-v.co.y,v.co.z
            upper=max(0,min(1,(y-eaves+.055)/.055))
            eave=min(1,abs(z)/(depth/2+verge))
            wave=.017*(cos(3*pi*(x/width+.08))+.42*sin(4.5*pi*(x/width-.05)))
            v.co.z+=upper*eave**1.15*wave
        o.data.update()
        o.scale=(size,size,size)
    return asset(key,'Half-timbered cottage' if half_timber else 'Valley keeper cottage' if dormer else 'Pumphouse cottage',.008,'wood')


def leaf(name,p,direction,rise,span,width,mat):
    x,y,z=p
    u,v=cos(direction),sin(direction)
    pairs=[]
    for t,w in [(0,.13),(.18,.64),(.46,1),(.73,.78),(.94,.26),(1,.06)]:
        mid=(x+u*span*t,y+rise*(1.72*t-.72*t*t)+.09*rise*sin(pi*t),z+v*span*t)
        wx,wz=-v*width*w,u*width*w
        thick=.003+.075*width*w
        pairs.append([(mid[0]+wx,mid[1],mid[2]+wz),(mid[0],mid[1]+thick*1.8,mid[2]),
                      (mid[0]-wx,mid[1],mid[2]-wz),(mid[0],mid[1]-thick,mid[2])])
    return loft(name,pairs,mat,True)


def reedbed_fan(x,z,y,yaw,height,seed):
    """A few broad, folded flag leaves make the lowest green readable at play scale."""
    local=random.Random(seed)
    spread=Vector((cos(yaw),0,sin(yaw)))
    facing=Vector((-sin(yaw),.22,cos(yaw))).normalized()
    for j in range(9):
        side=(j-4)/4
        h=height*(1-.38*abs(side))*local.uniform(.88,1.06)
        lateral=height*(.10+abs(side)*.88)*(1 if side>=0 else -1)
        depth=local.uniform(-.07,.07)
        w=local.uniform(.015,.023)
        row=[]
        for t,b in [(0,.23),(.14,.72),(.34,1),(.54,.91),(.73,.65),(.92,.28),(1,.035)]:
            stem=Vector((x,y,z))+spread*(lateral*t**1.7)+facing*(depth*t)
            stem.y+=h*(1-(1-t)**2.25)
            tangent=spread*(1.7*lateral*max(.005,t)**.7)+facing*depth+Vector((0,2.25*h*(1-t)**1.25,0))
            width=tangent.cross(facing).normalized()*w*b
            row.extend([stem-width,stem+facing*(.003+.007*b),stem+width,stem-facing*(.001+.004*b)])
        faces=[(3,2,1,0),(24,25,26,27)];ids=[1,0]
        for k in range(6):
            for n in range(4):
                faces.append((k*4+n,k*4+(n+1)%4,(k+1)*4+(n+1)%4,(k+1)*4+n))
                ids.append(0 if n==0 else 1)
        mesh('Folded flag iris',row,faces,['Golden iris','Iris green' if j%4 else 'Leaf'],smooth=True,indices=ids)


def plants():
    for i in range(15):
        a=rng.uniform(0,tau); r=rng.uniform(0,.027)
        leaf('Arching sedge blade',(r*cos(a),0,r*sin(a)),a,rng.uniform(.065,.16),
             rng.uniform(.065,.14),rng.uniform(.009,.019),rng.choice(['Leaf dark','Leaf','Lime leaf']))
    sedge=asset('sedge','Yellow flag sedge',.0055,'foliage')
    for i in range(8):
        a=rng.uniform(0,tau);r=rng.uniform(0,.07);x,z=cos(a)*r,sin(a)*r
        h=rng.uniform(.046,.102)
        tube('Flower stalk',[(x,0,z),(x+.009,h,z)],[.0032,.0025],'Leaf',6)
        for j in range(5):
            ang=j*tau/5+a
            leaf('White campion petal',(x+.009,h,z),ang,.009,.022,.0075,'Petal')
        rock('Pollen button',(x+.009,h+.003,z),(.006,.005,.006),'Pollen',i)
        leaf('Broad ground leaf',(x,.004,z),a,.026,.052,.016,'Leaf dark')
    flowers=asset('campion','Woodland white campion',.0038,'foliage')
    rocks=['Bluestone','Greywacke','Slate']
    for i,(x,y,z,w,h,d) in enumerate([(0,.095,0,.245,.132,.186),(.19,.053,-.06,.138,.094,.137),(-.13,.032,.116,.11,.056,.088)]):
        rock('Split slate',(x,y-.020,z),(w,h*.98,d),rocks[i],i+45)
        # Derive one asymmetric cap from the original scatter so the surrounding
        # planting retains its deterministic layout.
        lobes=[]
        for j in range(4 if i==0 else 2):
            angle=rng.uniform(0,tau);distance=rng.uniform(.05,.38)
            lobes.append((cos(angle)*distance,sin(angle)*distance,
                          rng.uniform(.45,.7),rng.uniform(.50,.78),
                          rng.choice(['Coping thyme','Coping velvet','Dry moss tip'])))
        dx=sum(q[0] for q in lobes)/len(lobes);dz=sum(q[1] for q in lobes)/len(lobes)
        rock('Cushion of moss',(x+w*dx,y+h*.51,z+d*dz),
             (w*max(q[2] for q in lobes),h*.38,d*max(q[3] for q in lobes)),lobes[0][4],i*7)
    stone=asset('moss-slate','Mossy slate outcrop',.009,'stone')
    return sedge,flowers,stone


def alder():
    bark='Alder bark'
    tube('Coiled trunk',[(0,-.05,0),(.024,.17,-.03),(-.045,.56,-.012),(.036,.84,.035),(.13,1.02,.14)],
         [.14,.12,.096,.063,.038],bark,10)
    for j in range(6):
        a=j*tau/6+.21
        tube('Flared roots',[(.01,.185,0),(.13*cos(a),.052,.13*sin(a)),(.30*cos(a),-.006,.26*sin(a))],
             [.082,.065,.008],bark,7)
    for j in range(8):
        a=j*tau/8+rng.uniform(-.3,.3)
        z0=rng.uniform(.52,.77);out=rng.uniform(.28,.59);high=rng.uniform(.91,1.28)
        start=(.02,z0,0);elbow=(.18*cos(a),z0+.16,.18*sin(a));end=(out*cos(a),high,out*sin(a))
        tube('Forked alder limbs',[start,elbow,end],[.061,.043,.021],bark)
        for k in [-1,1]:
            tip=(end[0]+.15*cos(a+k*.9),high+.17,end[2]+.15*sin(a+k*.9))
            tube('Lateral shoot',[end,tip],[.025,.009],bark,7)
            rock('Clustered hornbeam crown',tip,(rng.uniform(.24,.36),rng.uniform(.16,.26),rng.uniform(.22,.31)),
                 rng.choice(['Gold leaf','Leaf','Lime leaf','Ochre leaf']),j*11+k)
            for l in range(3):
                ang=a+l*.63
                leaf('Silhouette leaf',tip,ang,-.07,.23,.071,'Ochre leaf' if j%2 else 'Lime leaf')
    for o in current: o.scale=(.76,.76,.63)
    return asset('alder','Garden alder, branching trunk and canopy',.024,'foliage')


def copse():
    """Branching, layered oval leaves grown along the outer reservoir shore."""
    local=random.Random(4336)
    # Alternate fork heights and hang lower sprays in front of their stems.
    # The leaves turn toward the camera as well as toward the overhead light.
    for j in range(6):
        a=j*tau/6+.12*local.random()
        h=local.uniform(.34,.58); reach=local.uniform(.26,.43)
        root=Vector((.045*cos(a),-.02,.045*sin(a)))
        elbow=Vector((.19*cos(a),h*.54,.19*sin(a)))
        tip=Vector((reach*cos(a),h,reach*sin(a)))
        tube('Coppiced trunk',[root,elbow,tip],[.034,.022,.013],'Alder bark',8)
        for k in range(3):
            ang=a+local.uniform(-.8,.8)
            ctr=tip+Vector((.09*k*cos(ang),local.uniform(-.055,.085),.09*k*sin(ang)))
            tube('Twig under leaves',[tip,ctr+Vector((.012,.013,.01))],[.013,.006],'Alder bark',7)
            rock('Layered hornbeam foliage',ctr,
                 (local.uniform(.14,.22),local.uniform(.075,.12),local.uniform(.14,.21)),
                 ['Leaf dark','Leaf','Ochre leaf','Gold leaf','Lime leaf'][(j+2*k)%5],73+7*j+k)
            for l in range(5):
                la=ang+local.uniform(-1.6,1.6)
                start=ctr+Vector((.08*cos(la),local.uniform(-.018,.032),.08*sin(la)))
                leaf('Overlapping woodland leaf',start,la,local.uniform(-.11,-.035),local.uniform(.086,.13),
                     local.uniform(.027,.047),['Lime leaf','Ochre leaf','Leaf','Gold leaf'][(j+l+k)%4])
    return asset('hornbeam','Low hornbeam along the reservoir',.012,'foliage')


def verge(key, flowers):
    """An asymmetric patch with a scalloped turf edge, seedheads and stiff blades."""
    local=random.Random(3661 if flowers else 4469)
    # The meadow isn't a field of evenly distributed blades. Several low moss
    # cushions join into a ribbon that fades into the worn path at each end.
    palette=['Moss dark','Moss','Meadow','Sunlit turf']
    for i in range(12):
        t=(i-5.5)/5.5
        z=.024*sin(t*4)+local.uniform(-.024,.024)
        x=.19*t+local.uniform(-.020,.020)
        rock('Scalloped edge of creeping thyme',(x,.0034,z),
             (local.uniform(.029,.058),local.uniform(.006,.013),local.uniform(.025,.048)),
             palette[(i+1)%4],900+i)
        for j in range(4 if abs(t)<.65 else 2):
            a=local.uniform(0,tau);rise=local.uniform(.018,.043)
            leaf('Folded meadow blade',(x+local.uniform(-.019,.019),.003,z+local.uniform(-.018,.018)),
                 a,rise,local.uniform(.025,.048),local.uniform(.004,.008),
                 ['Lime leaf','Leaf','Leaf dark'][j%3])
    if flowers:
        for i,(x,z,h) in enumerate([(-.14,-.015,.066),(-.108,.022,.089),(-.08,-.002,.074),
                                      (.008,.014,.055),(.043,.004,.072),(.10,-.011,.058)]):
            a=local.uniform(0,tau);dx=.016*cos(a);dz=.016*sin(a)
            top=(x+dx,h,z+dz)
            tube('Wildflower stem',[(x,0,z),(x+dx*.4,h*.54,z+dz*.4),top],[.004,.0032,.003],'Leaf dark',6)
            for j in range(5):
                theta=a+j*tau/5
                leaf('Five-petal meadow flower',top,theta,.006,.018,.0085,'Rose campion' if i<3 else 'Petal')
            rock('Flower heart',(top[0],h+.004,top[2]),(.006,.005,.006),'Pollen',i+11)
    for i in range(2 if flowers else 4):
        x=local.uniform(-.145,.15);z=local.uniform(-.018,.026)
        h=local.uniform(.052,.086);dx=local.uniform(.012,.029);dz=local.uniform(-.014,.016)
        top=(x+dx,h,z+dz)
        tube('Bent sweet vernal grass',[(x,-.003,z),(x+.30*dx,h*.51,z+.30*dz),top],
             [.0042,.0037,.0032],'Leaf dark',6)
        for j in range(4):
            t=j/4
            root=(top[0]+t*.014,top[1]+t*.028,top[2]+t*.006)
            leaf('Ripe vernal spikelet',root,(.66 if j%2 else 3.24)+i*.35,
                 .012,.015-.003*t,.0058,'Ochre leaf' if j<2 else 'Pollen')
    return asset(key,'Flowering meadow shoulder' if flowers else 'Creeping thyme and grass shoulder',.0045,'foliage')


def meadow_shoulders():
    dry=verge('thyme-verge',False)
    bloom=verge('flowering-verge',True)
    # Tangents to the painted paths. The bank's playable approach and the six
    # bag footprints stay clear; tall flowering clumps sit on their far side.
    for key,x,z,angle in [
        (dry,-.12,-.13,-.04),(bloom,.24,-.115,.14),(dry,.68,-.133,.04),
        (dry,.81,.28,-.90),(bloom,1.07,.38,-.67),(dry,1.29,.54,-.92),
        (bloom,.70,-.63,-.86),(dry,.89,-.65,-.35),(dry,1.32,-.06,1.12),
        (bloom,.50,-.83,.12),(dry,.18,-.88,.05),(bloom,.02,.91,-.45),
        (bloom,.20,1.125,-1.23),(dry,-.20,1.10,.22),(dry,.81,.64,.40),
        (bloom,.78,.87,1.13),(dry,1.69,-.22,.38),(dry,-.07,-1.01,.6),
        (dry,.39,.994,.17),(dry,.66,.98,-.25),(bloom,-.045,1.225,-.20),
    ]:
        y=profile(x,z) if -2<x<2 and -1<z<1 else outer_height(x,z)
        place(key,(x,y-.003,z),angle)


def hessian():
    # Long axis is body x; the seam is part of the closed sack.
    length,height,width=MARK['sandbags']['size']
    rings=[]
    for v,scale in [(-1,.60),(-.58,.90),(0,1),(.57,.91),(1,.62)]:
        row=[]
        for j in range(24):
            a=tau*j/24
            # Pillow corners and a convex stuffed middle.
            xx=math.copysign(abs(cos(a))**.49,cos(a))
            zz=math.copysign(abs(sin(a))**.53,sin(a))
            row.append((xx*length*.50*scale,v*height*.49+.002*cos(a*4)*(1-abs(v)),
                        zz*width*.49*scale*(.98+.02*cos(3*a))))
        rings.append(row)
    loft('Bias-cut woven hessian sack',rings,'Hessian',True)
    return asset('hessian-sandbag','Hand-stitched hessian sandbag',.0035,'organic')


def paint_ground():
    """Paint the turf and trodden soil at their shared world-space scale."""
    n=1024
    z,x=np.indices((n,n),dtype=np.float32)
    x=(x+.5)/n*11-6;z=(z+.5)/n*10-6
    g=np.random.default_rng(1910)
    freq=np.fft.fftfreq(n)*n
    spec=np.fft.fft2(g.normal(size=(n,n)))
    def octave(b):
        v=np.fft.ifft2(spec*np.exp(-(freq[:,None]**2+freq**2)/b**2)).real
        return (v/v.std()).astype(np.float32)
    wide,fleck,grain=octave(10),octave(36),octave(107)
    ink=.74*wide+.37*fleck+.12*grain
    lookup=np.array([[.280,.377,.161],[.328,.438,.170],[.396,.493,.180],
                     [.458,.545,.192],[.535,.588,.218]])
    field=np.interp(ink,[-1.65,-.73,0,.76,1.65],range(5))
    field=.73*field+.27*np.round(field*1.6)/1.6
    field=np.clip(field,0,4)
    index=np.floor(field).astype(int)
    grass=lookup[index]*(1-(field-index)[:,:,None])+lookup[np.minimum(index+1,4)]*(field-index)[:,:,None]

    def stamp(mask,cx,cz,rx,rz,angle,weight):
        # A tapering mark is large enough to survive the editable surface's mip.
        reach=max(rx,rz)*1.35
        left=max(0,int((cx-reach+6)*n/11));right=min(n,int((cx+reach+6)*n/11)+1)
        bottom=max(0,int((cz-reach+6)*n/10));top=min(n,int((cz+reach+6)*n/10)+1)
        if left>=right or bottom>=top: return
        dx=x[bottom:top,left:right]-cx;dz=z[bottom:top,left:right]-cz
        along=(dx*cos(angle)+dz*sin(angle))/rx
        across=(-dx*sin(angle)+dz*cos(angle))/rz
        mark=np.clip(1-along*along-across*across*(1+.46*np.clip(along,-1,1)),0,1)
        patch=mask[bottom:top,left:right]
        np.maximum(patch,mark*weight,out=patch)

    blades=np.zeros_like(x);thatch=np.zeros_like(x)
    for j in range(1600):
        cx,cz=(g.uniform(-2.15,2.4),g.uniform(-2.05,1.7)) if j<1050 else (g.uniform(-6,5),g.uniform(-6,4))
        axis=.28*sin(3.5*cx+cz)+.41*cos(1.5*cx-2*cz)+g.uniform(-.73,.73)
        for k in range(g.integers(3,7)):
            angle=axis+g.uniform(-.83,.83);radius=g.uniform(.027,.069)
            sx=cx+g.uniform(-.033,.033);sz=cz+g.uniform(-.038,.038)
            stamp(blades if k%3 else thatch,sx+radius*.35*cos(angle),sz+radius*.35*sin(angle),
                  radius,g.uniform(.009,.020),angle,g.uniform(.56,1))
    grass+=blades[:,:,None]*np.array([.060,.058,.027])-thatch[:,:,None]*np.array([.041,.040,.018])

    dist=np.full(x.shape,30.,dtype=np.float32)
    routes=[[(1.68,.90),(1.25,.40),(1.09,.10),(.98,-.20),(.78,-.43),(.58,-.64),(.58,-1.13)],
            [(1.09,.10),(.83,.04),(.49,-.02),(.18,.02),(-.15,.18),(-.13,.75)],
            [(.78,-.43),(1.03,-.37),(1.23,-.18),(1.44,-.09)]]
    grit=np.zeros_like(x);clods=np.zeros_like(x)
    for curve in routes:
        for (a,b),(c,d) in zip(curve,curve[1:]):
            vx,vz=c-a,d-b;length=math.hypot(vx,vz)
            t=np.clip(((x-a)*vx+(z-b)*vz)/length**2,0,1)
            dist=np.minimum(dist,np.hypot(x-a-t*vx,z-b-t*vz))
            for j in range(int(48*length)+1):
                t=g.uniform(0,1);side=g.uniform(-.087,.087)
                cx=a+t*vx-side*vz/length;cz=b+t*vz+side*vx/length
                for k in range(g.integers(2,5)):
                    stamp(grit if k%3 else clods,cx+g.uniform(-.022,.022),cz+g.uniform(-.022,.022),
                          g.uniform(.011,.035),g.uniform(.008,.022),g.uniform(0,pi),g.uniform(.62,1))
    width=.089+.014*wide+.010*fleck+.005*grain
    dirt=np.clip((width+.021-dist)/.046,0,1)
    wear=np.clip(1-dist/np.maximum(.045,width),0,1)
    clay=np.clip(.49+.245*fleck+.10*grain+.24*wear,0,1)
    soil=np.array([.413,.261,.160])+(np.array([.793,.535,.299])-[.413,.261,.160])*clay[:,:,None]
    soil+=grit[:,:,None]*np.array([.135,.132,.095])-clods[:,:,None]*np.array([.119,.070,.037])
    pigment=grass*(1-dirt[:,:,None])+soil*dirt[:,:,None]
    pigment+=.008*grain[:,:,None]

    relief=(.0021*fleck+.00042*grain+.0042*blades-.0018*thatch)*(1-dirt)
    relief+=(.0008*grain+.006*grit-.0038*clods-.003*wear)*dirt
    dz,dx=np.gradient(relief,10/n,11/n)
    normal=np.stack((-dx,-dz,np.ones_like(dx)),axis=-1)
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    roughness=np.clip((.81-.020*blades)*(1-dirt)+(.69-.105*wear+.10*clods+.039*grain)*dirt,.50,.91)

    patterned('Painted meadow',(.46,.50,.15),(.60,.63,.20))
    bs=mats['Painted meadow'].node_tree.nodes['Principled BSDF']
    bs.inputs['Base Color'].links[0].from_node.image=make_image('Meadow and trodden clay',pigment,True)
    bs.inputs['Roughness'].links[0].from_node.image=make_image('Grass and compacted soil roughness',roughness[:,:,None])
    bs.inputs['Normal'].links[0].from_node.inputs['Color'].links[0].from_node.image=make_image('Grass blades, grit and clay relief',normal*.5+.5)


def make_materials():
    tones={
        'Slate':( (.37,.38,.42),(.47,.49,.51)), 'Greywacke':((.43,.43,.44),(.55,.53,.50)),
        'Bluestone':((.34,.37,.43),(.46,.48,.53)), 'Pale grit':((.51,.49,.47),(.65,.62,.55)),
        'Rosy slate':((.393,.345,.357),(.584,.524,.503)),
        'Warm hewn stone':((.422,.38,.347),(.634,.575,.499)),
        'Blue hewn stone':((.317,.327,.369),(.56,.53,.515)),
        'Mortar':((.27,.27,.30),(.37,.35,.36)), 'Meadow':((.48,.53,.18),(.62,.65,.22)),
        'Moss dark':((.29,.37,.13),(.43,.47,.18)), 'Moss':((.38,.45,.14),(.54,.57,.19)),
        'Sunlit turf':((.52,.57,.14),(.70,.69,.23)), 'Ochre earth':((.62,.37,.19),(.75,.50,.29)),
        'Dry ochre clod':((.48,.30,.16),(.66,.43,.25)), 'Flint in clay':((.52,.43,.31),(.71,.61,.45)),
        'River gravel':((.31,.40,.34),(.47,.52,.39)), 'Loam':((.33,.24,.15),(.48,.33,.21)),
        'Honey stone':((.67,.53,.31),(.80,.66,.44)), 'Limewash':((.80,.68,.48),(.94,.84,.63)),
        'Copper clay':((.69,.32,.16),(.81,.40,.21)), 'Fired clay':((.57,.25,.12),(.73,.34,.16)),
        'Pantile':((.77,.36,.16),(.88,.46,.23)), 'Rose clay':((.68,.31,.20),(.82,.43,.24)),
        'Oak':((.26,.17,.10),(.42,.29,.15)), 'Oak plank':((.45,.29,.14),(.66,.46,.24)),
        'Shutter':((.25,.31,.17),(.40,.45,.24)), 'Sea green':((.28,.34,.18),(.47,.51,.25)),
        'Glazing':((.14,.22,.21),(.32,.39,.36)), 'Bronze':((.40,.29,.11),(.72,.54,.24)),
        'Leaf dark':((.26,.39,.12),(.46,.53,.17)), 'Leaf':((.38,.49,.13),(.58,.65,.20)),
        'Lime leaf':((.54,.62,.15),(.77,.77,.24)), 'Ochre leaf':((.66,.55,.12),(.83,.69,.23)),
        'Gold leaf':((.70,.55,.11),(.86,.70,.15)), 'Alder bark':((.43,.27,.14),(.63,.40,.19)),
        'Petal':((.90,.83,.65),(.98,.95,.82)), 'Pollen':((.84,.56,.12),(.98,.76,.25)),
        'Lichen grey':((.51,.54,.40),(.64,.66,.54)), 'Lichen gold':((.56,.50,.28),(.69,.63,.36)),
        'Rose campion':((.72,.31,.36),(.92,.50,.48)),
        'Clematis':((.52,.31,.56),(.77,.49,.74)),
        'Golden iris':((.58,.63,.115),(.83,.81,.21)), 'Iris green':((.37,.46,.11),(.63,.68,.20)),
        'Hessian':((.63,.44,.27),(.79,.59,.38))}
    for name,(low,high) in tones.items():
        patterned(name,low,high,.39 if name=='Glazing' else .55 if name in ['Golden iris','Iris green'] else .69 if name.startswith('Oak') else .80,
                  name in ['Alder bark','Oak','Oak plank','Hessian'])


def reference(bag):
    sc=bpy.context.scene
    # Import the same authored robot mesh used for the keeper's skin.
    before=set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(ROOT/'public/assets/characters/bub.glb'))
    imported=set(bpy.data.objects)-before
    verts=[o.matrix_world@Vector(c) for o in imported if o.type=='MESH' for c in o.bound_box]
    if verts:
        lower=min(c.z for c in verts); upper=max(c.z for c in verts)
        scale=.28/(upper-lower)
        centre=Vector(((max(c.x for c in verts)+min(c.x for c in verts))/2,
                       (max(c.y for c in verts)+min(c.y for c in verts))/2,lower))
        feet=list(MARK['bub']['p']);feet[1]=GRADES['meadow']
        for o in imported:
            if o.parent not in imported:
                o.location=(o.location-centre)*scale+xyz(feet)
                o.scale*=scale
    # Body poses and the source water surface are Blender-only reference objects.
    # Gameplay supplies both from the live simulation in the app.
    for p in MARK['sandbags']['p']: instance(bag,p,0)
    lo,hi=MARK['water']['min'],MARK['water']['max']
    water=bpy.data.materials.new('Initial reservoir • reference water')
    water.use_nodes=True
    bs=water.node_tree.nodes['Principled BSDF']
    bs.inputs['Base Color'].default_value=(.012,.18,.13,1)
    bs.inputs['Roughness'].default_value=.095
    bs.inputs['Metallic'].default_value=.24
    bs.inputs['IOR'].default_value=1.333
    noise=water.node_tree.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=21
    bump=water.node_tree.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value=.14;bump.inputs['Distance'].default_value=.012
    water.node_tree.links.new(noise.outputs['Fac'],bump.inputs['Height'])
    water.node_tree.links.new(bump.outputs[0],bs.inputs['Normal'])
    mats['water-reference']=water
    block('Reservoir initial surface',tuple((a+b)/2 for a,b in zip(lo,hi)),
          tuple(b-a for a,b in zip(lo,hi)),'water-reference',.002)
    current.clear()
    cam_data=bpy.data.cameras.new('Downstream bank')
    obj=bpy.data.objects.new('Game camera',cam_data)
    sc.collection.objects.link(obj)
    target=xyz([CAMERA['target_m'][k] for k in 'xyz'])
    a,e,d=CAMERA['azimuth_rad'],CAMERA['elevation_rad'],CAMERA['distance_m']
    obj.location=target+xyz([d*cos(e)*sin(a),d*sin(e),d*cos(e)*cos(a)])
    obj.rotation_euler=(target-obj.location).to_track_quat('-Z','Y').to_euler()
    cam_data.sensor_fit='VERTICAL'
    cam_data.lens=cam_data.sensor_height/(2*CAMERA['tanHalfFov'])
    sc.camera=obj
    sky=bpy.data.worlds.new('Garden daylight')
    sky.use_nodes=True
    sc.world=sky
    bg=sky.node_tree.nodes['Background']
    env=SCRATCH.parents[1]/'hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr'
    if env.exists():
        node=sky.node_tree.nodes.new('ShaderNodeTexEnvironment')
        node.image=bpy.data.images.load(str(env),check_existing=True);node.image.pack()
        sky.node_tree.links.new(node.outputs[0],bg.inputs[0])
    else: bg.inputs[0].default_value=(.61,.75,.83,1)
    bg.inputs[1].default_value=.443
    lamp=bpy.data.lights.new('Afternoon through the copse','SUN')
    lamp.energy=SUN_ENERGY;lamp.angle=.113;lamp.color=SUN_COLOR
    ob=bpy.data.objects.new('Warm sun',lamp)
    sc.collection.objects.link(ob)
    ob.rotation_euler=(-xyz(SUN)).to_track_quat('-Z','Y').to_euler()
    sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=20;sc.cycles.use_denoising=True
    sc.render.resolution_x=1120;sc.render.resolution_y=630;sc.render.resolution_percentage=100
    sc.render.threads_mode='FIXED';sc.render.threads=3
    sc.render.filepath=str(SCRATCH/'level-1-blender.png')


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    make_materials()
    masonry_finishes()
    paint_ground()
    masonry()
    land()
    hero=cottage('keeper-cottage',dormer=True)
    frame=cottage('timbered-cottage',half_timber=True)
    pump=cottage('pump-cottage')
    place(hero,(.50,.644,-1.035),-.21)
    place(frame,(1.33,.397,-.45),1.27)
    place(pump,(1.12,outer_height(1.12,-1.66)-.027,-1.66),.16)
    cop=copse()
    for x,z,angle in [(-2.37,-.36,1.8),(-1.52,-1.42,-.3),(-.67,-1.85,1.8),
                      (.98,-2.53,.2),(1.36,-2.89,2.2),(-1.97,-2.35,.9),(-.23,-3.5,1.2)]:
        place(cop,(x,outer_height(x,z)-.025,z),angle)
    grass,white,stone=plants()
    tree=alder()
    for x,z,a in [(-.92,-1.25,.1),(-2.12,.22,1.4),(1.37,-2.46,2.8),(-2.58,-1.72,2.3),(-3.55,-2.08,2.7),(-3.43,-3.29,.9),(-2.25,-3.73,.8),(-.35,-4.46,2.9),(.65,-4.0,1.9)]:
        place(tree,(x,outer_height(x,z)-.018,z),a)
    for x,z,a in [(-1.37,-1.10,.5),(-1.8,-1.12,1.5),(-2.05,.82,.4),(-2.08,-.24,1.9),(-2.06,.23,2.5),
                  (-.44,-1.19,1.3),(-.11,-1.28,.5),(-.91,1.27,.3),(-.47,1.43,1.9),
                  (-.13,1.47,2.1),(1.63,1.34,.4),(.10,-1.46,1.1),(1.6,-1.07,1.6),
                  (-.15,-.99,.3),(.92,-1.10,1.2),(.08,-1.16,1.7)]:
        y=profile(x,z) if -2<x<2 and -1<z<1 else outer_height(x,z)
        place(stone,(x,y-.020,z),a)
    # In the camera foreground the hill breaks into shallow bands of exposed
    # slate. Sink the existing stone cluster to leave the grass and flowers above it.
    for x,z,angle,sink in [(-.015,1.294,.74,.106),(.96,.873,1.1,.107)]:
        y=profile(x,z) if z<1 else outer_height(x,z)
        place(stone,(x,y-sink,z),angle)
    # Continuous, low, irregular banks around the depression leave its floor open.
    for k,(x,z) in enumerate([(.14,-.32),(.23,-.25),(.32,-.24),(.48,-.26),(.61,-.25),
                              (.65,-.35),(.66,-.48),(.65,-.60),(.59,-.71),(.45,-.70),
                              (.30,-.71),(.20,-.71),(.16,-.61),(.15,-.47)]):
        rock('Pond margin pebble',(x,.285,z),(rng.uniform(.041,.067),rng.uniform(.029,.038),rng.uniform(.036,.058)),
             rng.choice(['River gravel','Greywacke','Bluestone']),k+74)
    for j in range(11):
        x=.2+.38*(.5+.48*sin(j*2.31));z=-.47+.15*cos(j*3.07)
        rock('Damp gravel',(x,.149,z),(.037,.010,.030),'River gravel',j)
    reedbed_fan(.22,-.728,.293,-.54,.245,1235)
    reedbed_fan(.132,-.387,.294,-.30,.19,2532)
    reedbed_fan(.62,-.233,.292,-.69,.20,6411)
    place(asset('pool-margin','Pebbled reedbed margin',.009,'stone'))
    for x,z,a in [(.66,-.53,2),(.72,.66,.5),
                  (-.11,.92,1.0),(.11,1.04,1.6),(-1.34,-1.08,1.9),(-1.87,-1.1,.3),(-.07,-.88,.5),(.19,-1.19,2),
                  (1.23,-.79,1.6),(.88,-1.25,.3),(1.65,-.09,2.5),(1.1,1.05,2)]:
        y=profile(x,z) if -2<x<2 and -1<z<1 else outer_height(x,z)
        place(grass,(x,y-.009,z),a)
    for x,z,a in [(.56,-.84,1.1),(.70,-.88,.32),(1.15,-.12,.6),(1.67,-.42,1.5),
                  (-.09,1.19,2.4),(.05,1.10,.6),(.14,1.02,1.9),(-.36,1.02,.3),(-.20,-1.04,1.8)]:
        y=profile(x,z) if -2<x<2 and -1<z<1 else outer_height(x,z)
        place(white,(x,y-.004,z),a)
    bag=hessian()
    meadow_shoulders()
    write(PUBLIC/'manifest.json',dict(collection=dict(id='dam-keeper',label='Dam Keeper'),
                                      assets=[a[2] for a in assets.values()]))
    write(METADATA,dict(camera=CAMERA,sun=SUN,sunColor=SUN_COLOR,sunEnergy=SUN_ENERGY,instances=placements))
    for p in placements: instance(p['asset'],p['origin'],p['yaw'])
    reference(bag)
    bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE),compress=True)
    bpy.ops.render.render(write_still=True)


if __name__=='__main__':
    opts=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    SCRATCH.mkdir(exist_ok=True,parents=True)
    if '--bake' not in opts: build()
    if '--model' not in opts:
        subprocess.run([bpy.app.binary_path,'--background','--python-exit-code','1','--python',
                        str(Path(__file__).with_name('bake_mesh_volume.py')),'--','--collection','dam-keeper'],check=True)
        subprocess.run([bpy.app.binary_path,'--background','--python-exit-code','1','--python',
                        str(Path(__file__).with_name('bake_surface_mapping.py')),'--','--collection','dam-keeper',
                        '--asset','keeper-weir','--texture-size','128','--output-dir',str(SCRATCH/'surface-mapping'),'--publish'],check=True)
