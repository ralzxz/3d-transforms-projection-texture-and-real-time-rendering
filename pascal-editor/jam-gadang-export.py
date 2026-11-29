#!/usr/bin/env python3
"""Jam Gadang landmark display asset. Run: python3 Jam_Gadang_export.py
Optional first argument: destination folder (default: current directory).
Writes Jam_Gadang_Low_Poly.glb with an embedded atlas, and Jam_Gadang_Atlas.png.
Uses only the Python standard library, no network or plug-ins.
"""
from collections import defaultdict
from pathlib import Path
import json, math, struct, sys, zlib

ARCH = [(5,11,17),(12,11,5),(5,4,0),(3,0,4),(6,5,17),(12,5,0),(3,4,10),(7,6,17),(12,0,1),(3,10,9),(8,7,17),(13,12,1),(3,9,8),(8,17,16),(14,13,1),(2,3,8),(8,16,15),(14,1,2),(2,8,15),(15,14,2)]
POCKET = [(5,6,0),(0,1,2),(2,3,4),(4,5,0),(0,2,4)]
GABLE = [(7,8,0),(1,2,3),(6,7,0),(1,3,4),(5,6,0),(1,4,5),(5,0,1)]
R = [(5.2,0,0),(5.2,.25,0),(4.92,.25,0),(4.92,.48,0),(4.62,.48,0),(4.62,.66,0),(4.32,.66,0),(4.2,3.05,1),(4.34,3.05,12),(4.34,3.32,7),(4.12,3.32,7),(4.12,3.5,7),(3.05,3.5,7),(2.94,7.65,2),(3.11,7.65,6),(3.11,7.87,7),(2.92,7.87,7),(2.81,11.73,3),(2.98,11.73,6),(2.98,11.96,7),(2.79,11.96,7),(2.68,15.48,4),(2.84,15.48,6),(2.84,15.69,7),(2.79-.13,15.69,7),(2.60,19.86,5),(3.13,19.86,12),(3.33,20.06,6),(3.33,20.33,7),(3.15,20.46,7),(2.55,20.46,7),(2.44,21.02,10)]
SQUARE = ((0,0),(1,0),(1,1),(0,1))
PAL = [(135,119,98),(146,129,107),(237,231,212),(238,232,216),(235,228,209),(243,236,218),(221,211,189),(242,236,216),(39,46,48),(154,119,71),(84,65,50),(67,55,44),(184,170,145)]

def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))

def model():
    verts, faces, uvs, normals, keys = [], [], [], [], {}
    def tri(a,b,c,k,chart):
        f=[]
        for p in (a,b,c):
            key=tuple(round(x*1e6) for x in p)
            if key not in keys:
                keys[key]=len(verts); verts.append(tuple(p))
            f.append(keys[key])
        a,b,c=[verts[i] for i in f]; n=cross(sub(b,a),sub(c,a)); size=math.sqrt(dot(n,n))
        if size<=1e-6: raise ValueError('Degenerate face')
        faces.append(tuple(f)); normals.append(tuple(x/size for x in n))
        uvs.append([((k%4+(8+240*u)/256)/4,(k//4+(8+240*(1-v))/256)/4) for u,v in chart])
    def quad(a,b,c,d,k,w=SQUARE):
        tri(a,b,c,k,(w[0],w[1],w[2])); tri(a,c,d,k,(w[0],w[2],w[3]))
    def pick(f,p,k,w):
        tri(p[f[0]],p[f[1]],p[f[2]],k,[w[i] for i in f])
    def rect(r,y,s): return [(-r,y,-s),(-r,y,s),(r,y,s),(r,y,-s)]
    def mix(a,b,t): return tuple(x+(y-x)*t for x,y in zip(a,b))
    rings=[rect(r,y,r*(1 if r>3.33 else .94)) for r,y,_ in R]
    a,b,c,d=rings[0]; tri(a,c,b,0,[(0,0),(1,1),(1,0)]); tri(a,d,c,0,[(0,0),(0,1),(1,1)])
    curves=[[(m-.104,.022+i*.00017),(m+.104,.022+i*.00017)]+[(m+.104*math.cos(s*math.pi/4),.507+.307*math.sin(s*math.pi/4)) for s in range(5)] for i,m in enumerate((.32,.68))]
    for i in range(1,len(R)):
        for j in range(4):
            n=(j+1)%4; a,b,c,d=rings[i-1][j],rings[i-1][n],rings[i][n],rings[i][j]; k=R[i][2]
            dx,dz=b[0]-a[0],b[2]-a[2]; L=math.hypot(dx,dz)
            def face(p): return (.5+((p[0]-(a[0]+b[0])*.5)*dx+(p[2]-(a[2]+b[2])*.5)*dz)/(L*L),(p[1]-a[1])/(c[1]-a[1]))
            if k!=1:
                quad(a,b,c,d,k,list(map(face,(a,b,c,d))) if k in (2,3,4,5) else SQUARE)
                continue
            def point(q):
                u,v=q; return mix(mix(a,b,u),mix(d,c,u),v)
            ps=list(map(point,list(SQUARE)+curves[0]+curves[1])); w=list(map(face,ps))
            for f in ARCH: pick(f,ps,1,w)
            for H in curves:
                A=list(map(point,H)); D=[(x+.29*dz/L,y,z-.29*dx/L) for x,y,z in A]
                for q in range(7):
                    h=(q+1)%7; quad(A[q],A[h],D[h],D[q],11)
                w=[(.5+(u-(H[0][0]+.104))*3,v) for u,v in H]
                for f in POCKET: pick(f,D,11,w)
    S=rings[-1]; times=(0,.073,.20,.5,.80,.927,1); rise=(26,24.05,22.73,21.96,22.73,24.05,26); pinch=(1,.990,.957,.918,.957,.990,1)
    crown=rect(3.08,0,2.96); center=(0,23.28,0); ins=[]; rake=[]
    def plan(p): return (.5+p[0]/6.6,.5+p[2]/6.6)
    def top(a,b,c): tri(a,b,c,8,[plan(a),plan(b),plan(c)])
    for j in range(4):
        A=[]
        for t,y,r in zip(times,rise,pinch):
            x,_,z=mix(crown[j],crown[(j+1)%4],t); A.append((x*r,y,z*r))
        ins.append((A[3][0]*.49,22.70,A[3][2]*.49)); rake.append(A)
    for j in range(4):
        n=(j+1)%4; A,I,J=rake[j],ins[j],ins[n]; L=[(x*.962,y-.17,z*.962) for x,y,z in A]
        for i in range(6):
            top(A[i],A[i+1],I); quad(L[i],L[i+1],A[i+1],A[i],9,[(times[i],0),(times[i+1],0),(times[i+1],1),(times[i],1)])
        x,_,z=A[6]; D=(x*.47,23.48,z*.47)
        top(I,A[6],D); top(D,A[6],J); top(I,D,center); top(D,J,center)
        p=[S[j],S[n]]+L[::-1]; w=[(.09,0),(.91,0)]+[(t,(y-.17-21.02)/4.98) for t,y in zip(times,rise)][::-1]
        for f in GABLE: pick(f,p,10,w)
    edges=defaultdict(list); adj=[set() for _ in verts]; volume=0
    for f in faces:
        a,b,c=(verts[i] for i in f); volume+=dot(a,cross(b,c))/6
        for a,b in zip(f,f[1:]+f[:1]):
            adj[a].add(b); adj[b].add(a); edges[min(a,b),max(a,b)].append(1 if a<b else -1)
    reached={0}; queue=[0]
    for a in queue:
        for b in adj[a]-reached: reached.add(b); queue.append(b)
    if (len(faces),len(verts),len(edges),len(reached))!=(590,297,885,297) or any(len(d)!=2 or sum(d) for d in edges.values()) or volume<=0:
        raise ValueError('Closed, connected, outward-facing mesh check failed')
    if any(not (0<u<1 and 0<v<1) for w in uvs for u,v in w): raise ValueError('UV outside atlas')
    return verts,faces,uvs,normals

def frac(x): return x-math.floor(x)
def clamp(x): return max(0,min(1,x))

def shade(k,u,v):
    col=PAL[k] if k<len(PAL) else PAL[6]; s=0; noise=frac(math.sin(u*772.7+v*396.77+k*5.32)*73758.5453)-.5
    if k in (0,1):
        row=int(v*9); x=u*14+(row%2)*.5; coln=int(x); gx,gy=frac(x),frac(v*9)
        s=11*(frac(math.sin(coln*14.7+row*6.17)*19738)-.5)+7*noise+3*math.sin(v*31+u*20)
        if min(gx,1-gx)<.031 or min(gy,1-gy)<.045: s-=19
        if k==1:
            for m in (.32,.68):
                a,b=(u-m)/.104,(v-.507)/.307; rim=math.hypot(a,b) if v>.507 else abs(a)
                if v>.011 and .97<rim<1.34:
                    col=(180,165,141); sector=math.atan2(b,a)/math.pi*8 if v>.507 else v*12
                    s+=-20 if frac(sector)<.06 else 6 if int(sector)%2 else -2
    if 2<=k<=5:
        s=1.4*noise-6*(1-v)**5
        if u<.075 or u>.925: col=(231,220,196); s+=-10 if u<.023 or u>.977 else 3
        if v>.945 or v<.065: s-=8
        if k<5:
            hw=.067 if k==4 else .058
            for m in ((.32,.68) if k==4 else (.26,.5,.74)):
                a=abs(u-m)
                if a<hw+.041 and .131<v<.85:
                    col=(210,197,171); s=0
                    if a>hw+.021 or v>.819 or v<.17: col=(247,241,222)
                    if a<hw+.012 and .196<v<.795: col=(115,108,90)
                    if a<hw and .218<v<.777:
                        col=(46,53,55); s=12*(1-v)+7*(u-m)/hw
                        if abs(u-m)<.004 or abs(v-.50)<.007: s+=16
                if a<hw+.052 and .123<v<.146: col=(182,167,139)
        else:
            for m in (.29,.71):
                a=abs(u-m)
                if a<.077 and .09<v<.299: col=(223,211,186)
                if a<.054 and .117<v<.27: col=(240,231,210)
            x,y=(u-.5)/.227,(v-.64)/.283; r=math.hypot(x,y); t=math.atan2(x,y)
            if r<1.075:
                col=(180,162,121) if r>1 else (54,47,38) if r>.927 else (163,135,88) if r>.878 else (70,59,42) if r>.844 else (239,224,180)
                s=2*noise-5*(1-y)*.5
                if r<.844:
                    h=round(t/(math.pi/6)); f=abs(t-h*math.pi/6); q=abs(t-round(t/(math.pi/30))*math.pi/30)
                    if (r>.749 and q<.013) or (.667<r<.807 and f<.041): col=(65,57,42)
                    i=h%12; a0=i*math.pi/6; lx,ly=x-math.sin(a0)*.57,y-math.cos(a0)*.57
                    marks=('XII','I','II','III','IIII','V','VI','VII','VIII','IX','X','XI')[i]
                    for j,ch in enumerate(marks):
                        a=lx-(j-(len(marks)-1)*.5)*.040
                        p=abs(a) if ch=='I' else abs(abs(a)-(.017+.23*ly)) if ch=='V' else abs(abs(a)-abs(ly*.40))
                        if abs(ly)<.064 and p<.009: col=(58,49,36)
                    def hand(bx,by,ex,ey,w):
                        t=clamp(((x-bx)*(ex-bx)+(y-by)*(ey-by))/((ex-bx)**2+(ey-by)**2))
                        return math.hypot(x-bx-t*(ex-bx),y-by-t*(ey-by))<w
                    if hand(.065,-.055,-.37,.41,.024) or hand(-.065,-.036,.55,.34,.020) or r<.048: col=(38,40,34)
    if k==8:
        a,b=abs(u-.5),abs(v-.5); rib=frac((v if a>b else u)*57)
        s=(-10 if rib<.12 else 3)+7*(1-max(a,b)*2)+noise*5
        if abs(a-b)<.012: col=(84,74,55)
    if k==9: s=15 if v>.75 else -31 if v<.16 else 0
    if k==10:
        s=(-16 if frac(u*19)<.09 else 0)+noise*6+math.sin(u*30)*3
        if abs(u-.5)<.018: col=(129,103,65)
        if v<.16 and abs(u-.5)<.30: col=(171,144,99) if v<.055 or abs(u-.5)>.268 else (82,69,49)
    if k==11: s=noise*7-12*v
    return tuple(max(0,min(255,round(a+s))) for a in col)

def atlas_png(N=1024):
    W=N//4; coord=[clamp(((i+.5)/W-.03125)/.9375) for i in range(W)]
    scan=bytearray()
    for y in range(N):
        row=y//W*4; v=1-coord[y%W]; scan.append(0)
        for x in range(N): scan.extend(shade(row+x//W,coord[x%W],v))
    def chunk(kind,data):
        return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    ihdr=struct.pack('>IIBBBBB',N,N,8,2,0,0,0)
    return bytes.fromhex('89504e470d0a1a0a')+chunk(b'IHDR',ihdr)+chunk(b'sRGB',b'\x00')+chunk(b'IDAT',zlib.compress(scan,9))+chunk(b'IEND',b'')

def glb(mesh,png):
    verts,faces,uvs,normals=mesh; pos=[]; uv=[]; norm=[]; ind=[]; keys={}
    for f,st,n in zip(faces,uvs,normals):
        for i,t in zip(f,st):
            key=(i,*(round(x,6) for x in t),*(round(x,6) for x in n))
            if key not in keys: keys[key]=len(keys); pos.extend(verts[i]); uv.extend(t); norm.extend(n)
            ind.append(keys[key])
    binary=bytearray(); views=[]
    def pad(b,fill=0): b.extend(bytes([fill])*((-len(b))%4))
    def view(data,target=None):
        pad(binary); v={'buffer':0,'byteOffset':len(binary),'byteLength':len(data)}
        if target: v['target']=target
        views.append(v); binary.extend(data)
    for a in (pos,norm,uv): view(struct.pack(f'<{len(a)}f',*a),34962)
    view(struct.pack(f'<{len(ind)}H',*ind),34963); view(png); pad(binary)
    bounds=list(zip(*verts))
    spec={'asset':{'version':'2.0','generator':'Jam Gadang low-poly atlas exporter'},'scene':0,'scenes':[{'nodes':[0]}],
          'nodes':[{'name':'Jam Gadang','mesh':0}], 'meshes':[{'name':'Jam Gadang | Closed shell','primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'material':0,'mode':4}],
          'extras':{'triangles':590,'weldedVertices':297,'weldedEdges':885,'boundaryEdges':0,'nonManifoldEdges':0}}],
          'materials':[{'name':'Jam Gadang | Combined atlas','pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':.92}}],
          'textures':[{'sampler':0,'source':0}],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}],
          'images':[{'mimeType':'image/png','bufferView':4,'name':'Jam Gadang atlas'}],'buffers':[{'byteLength':len(binary)}],'bufferViews':views,
          'accessors':[{'bufferView':0,'componentType':5126,'count':len(keys),'type':'VEC3','min':[min(a) for a in bounds],'max':[max(a) for a in bounds]},
                       {'bufferView':1,'componentType':5126,'count':len(keys),'type':'VEC3'}, {'bufferView':2,'componentType':5126,'count':len(keys),'type':'VEC2'},
                       {'bufferView':3,'componentType':5123,'count':len(ind),'type':'SCALAR','min':[0],'max':[len(keys)-1]}]}
    j=bytearray(json.dumps(spec,separators=(',',':')).encode('utf-8')); pad(j,32)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(binary))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(binary),b'BIN\0')+binary

if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd(); out.mkdir(parents=True,exist_ok=True)
    m=model(); png=atlas_png(); asset=glb(m,png)
    (out/'Jam_Gadang_Low_Poly.glb').write_bytes(asset); (out/'Jam_Gadang_Atlas.png').write_bytes(png)
    print('Wrote GLB and 1024 x 1024 PNG to',out.resolve())
    print('Validated: 590 triangles, 297 welded vertices, 885 paired edges, one connected shell; no boundary or non-manifold edges.')