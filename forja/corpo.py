# esculpe metade do dragao (x>=0) por campo de distancia; depois simplifica, abre UV e pesa os ossos
import numpy as np, numba as nb, json, time
from skimage.measure import marching_cubes
import pyfqmr, xatlas
V=lambda *a: np.array(a,float)
# ---------- ossos ----------
B={}; PAI={}
def osso(n,p,pai): B[n]=V(*p); PAI[n]=pai
osso('quadril',(0,2.55,-1.9),None); osso('col1',(0,2.7,-1.0),'quadril'); osso('col2',(0,2.75,0),'col1'); osso('peito',(0,2.7,.9),'col2')
nk=[(0,2.86,1.7),(0,3.16,2.25),(0,3.5,2.78),(0,3.78,3.33),(0,3.95,3.92)]
p='peito'
for i,q in enumerate(nk): osso(f'pes{i+1}',q,p); p=f'pes{i+1}'
osso('cabeca',(0,4.0,4.5),p); osso('mand',(0,3.80,4.62),'cabeca'); osso('ling',(0,3.62,5.0),'mand')
p='quadril'; NR=10
for i in range(NR):
    k=i/(NR-1); osso(f'rabo{i+1}',(0,2.45-1.15*k**.9,-2.7-7.4*k),p); p=f'rabo{i+1}'
osso('d_om',(.72,2.5,1.0),'peito'); osso('d_co',(1.08,1.45,.5),'d_om'); osso('d_pu',(1.08,.56,.92),'d_co'); osso('d_pe',(1.08,.16,1.2),'d_pu')
osso('t_co',(.66,2.4,-1.9),'quadril'); osso('t_jo',(1.12,1.55,-1.25),'t_co'); osso('t_to',(1.12,.74,-2.2),'t_jo'); osso('t_pe',(1.12,.16,-1.92),'t_to')
osso('a_om',(.55,3.2,.6),'peito'); osso('a_co',(2.1,3.5,-.3),'a_om'); osso('a_pu',(4.0,3.7,.9),'a_co')
TIP={1:V(9.2,3.5,-.6),2:V(8.3,3.4,-3.1),3:V(6.5,3.3,-4.5),4:V(4.3,3.2,-4.9)}
for i in TIP:
    w=B['a_pu']+V(.03*i-.05,0,-.05*i+.05); osso(f'f{i}a',w,'a_pu'); m=w+(TIP[i]-w)*.46+V(.22,.12,.10); osso(f'f{i}b',m,f'f{i}a')
P=[] # tipo,a,b,r1,r2,grupo,osso
def cone(o,a,b,r1,r2,g=0): P.append((0,V(*a),V(*b),r1,r2,g,o))
def elip(o,c,r,g=0): P.append((1,V(*c),V(*r),0,0,g,o))
b=B
elip('peito',(0,2.45,.75),(.80,.92,1.05)); elip('col2',(0,2.45,-.1),(.78,.88,1.05)); elip('col1',(0,2.45,-1.0),(.62,.72,.95)); elip('quadril',(0,2.55,-1.9),(.60,.62,.85))
elip('peito',(.30,2.05,1.12),(.52,.52,.62)); elip('peito',(0,1.93,1.15),(.40,.42,.66)); cone('peito',(0,2.55,1.0),(0,2.92,1.75),.80,.72); elip('peito',(0,3.05,.2),(.42,.34,1.3))
R=[.74,.66,.59,.53,.48,.43]
NK=[V(*q) for q in nk]+[B['cabeca']]
for i in range(5): cone(f'pes{i+1}',NK[i],NK[i+1],R[i],R[i+1],4)
RB=[B[f'rabo{i+1}'] for i in range(NR)]+[V(0,1.22,-10.7)]
cone('quadril',B['quadril'],RB[0],.55,.47,4)
for i in range(NR): cone(f'rabo{i+1}',RB[i],RB[i+1],.45*(1-i/NR)**.85+.05,.45*(1-(i+1)/NR)**.85+.05,4)
# perna da frente
elip('d_om',(.80,2.45,.98),(.38,.58,.50)); cone('d_om',b['d_om']+V(.05,0,0),b['d_co'],.44,.275); cone('d_om',(.98,2.1,.62),(1.1,1.55,.40),.24,.17)
cone('d_co',b['d_co'],b['d_pu'],.265,.175); elip('d_co',(1.12,1.2,.60),(.25,.40,.26)); cone('d_co',b['d_co'],(1.1,1.62,.18),.14,.05)
cone('d_pu',b['d_pu'],b['d_pe'],.185,.20); elip('d_pe',(1.08,.17,1.28),(.31,.17,.34))
def dedos(o,c,ang,L,r,g):
    for a in ang:
        a=np.radians(a); d=V(np.sin(a),0,np.cos(a)); p0=c+d*.12; p1=c+d*L*.55+V(0,.10,0); p2=c+d*L+V(0,-.05,0)
        cone(o,p0,p1,r*1.1,r,g); cone(o,p1,p2,r*1.08,r*.8,g); UNHA.append((o,p2+V(0,.01,0),d,r))
UNHA=[]
dedos('d_pe',V(1.08,.15,1.26),(-38,-10,16,44),.60,.112,0); dedos('d_pe',V(1.08,.15,1.14),(168,),.38,.085,0)
# perna de tras
elip('t_co',(.84,2.05,-1.72),(.42,.82,.66)); cone('t_co',b['t_co'],b['t_jo'],.50,.30); cone('t_jo',b['t_jo'],b['t_to'],.29,.165); elip('t_jo',(1.12,1.32,-1.62),(.25,.38,.32))
cone('t_to',b['t_to'],b['t_pe'],.175,.19); cone('t_to',b['t_to'],(1.12,.86,-2.44),.10,.04); elip('t_pe',(1.12,.17,-1.86),(.32,.18,.36))
dedos('t_pe',V(1.12,.15,-1.88),(-34,-8,18,44),.66,.118,0); dedos('t_pe',V(1.12,.15,-2.0),(172,),.36,.085,0)
# raiz da asa
elip('peito',(.48,3.05,.45),(.40,.36,.62))
# ---------- cabeca (grupo 1 = cranio, 2 = mandibula) ----------
elip('cabeca',(0,4.08,4.80),(.33,.29,.52),1); cone('cabeca',(0,4.05,4.95),(0,3.95,5.62),.275,.175,1); cone('cabeca',(.15,3.99,4.95),(.115,3.90,5.60),.19,.14,1); cone('cabeca',(0,4.25,4.95),(0,4.13,5.66),.10,.06,1)
cone('cabeca',(.27,4.27,4.70),(.19,4.20,5.24),.095,.06,1); cone('cabeca',(.19,4.20,5.24),(.12,4.13,5.60),.06,.045,1); elip('cabeca',(.27,3.96,4.72),(.17,.21,.28),1); cone('cabeca',(.29,3.99,5.0),(.17,3.90,5.58),.08,.06,1)
elip('cabeca',(.115,4.06,5.66),(.10,.09,.12),1); cone('cabeca',(0,3.92,5.70),(0,3.80,5.80),.12,.05,1)
JA=np.radians(20) # boca aberta na escultura
def J(x,y,z): q=V(x,y,z)-V(0,3.80,4.62); c,s=np.cos(JA),np.sin(JA); return V(x,q[1]*c-q[2]*s,q[1]*s+q[2]*c)+V(0,3.80,4.62)
cone('mand',J(.23,3.80,4.62),J(.12,3.74,5.50),.15,.10,2); cone('mand',J(0,3.74,4.75),J(0,3.72,5.54),.15,.11,2); elip('mand',J(.25,3.80,4.74),(.12,.20,.26),2); cone('mand',J(0,3.66,5.5),J(0,3.56,5.60),.09,.04,2)
P9=len(P)
# asa: bracos e dedos (grupo 3)
cone('a_om',b['a_om'],b['a_co'],.30,.165,3); cone('a_om',(1.0,3.32,.45),(1.8,3.46,-.05),.20,.13,3); cone('a_co',b['a_co'],b['a_pu'],.17,.105,3); elip('a_co',(2.75,3.6,.14),(.42,.15,.17),3); elip('a_pu',b['a_pu'],(.17,.13,.17),3)
for i in TIP: cone(f'f{i}a',b[f'f{i}a'],b[f'f{i}b'],.092,.062,3); elip(f'f{i}b',b[f'f{i}b'],(.085,.08,.085),3); cone(f'f{i}b',b[f'f{i}b'],TIP[i],.062,.028,3)
cone('a_co',b['a_co'],(1.95,3.56,-.62),.11,.04,3)
ESP=[('a_pu',b['a_pu']+V(.05,.02,.12),V(.35,.25,1.0),.055,.42)]
# espelha o que esta perto do plano
def monta(sel):
    L=[]
    for t,a,c,r1,r2,g,o in sel:
        L.append((t,a,c,r1,r2,g,o))
        if t==0 and (a[0]>0 or c[0]>0) and min(a[0],c[0])<.62: L.append((t,a*V(-1,1,1),c*V(-1,1,1),r1,r2,g,o))
        if t==1 and 0<a[0]<.62: L.append((t,a*V(-1,1,1),c,r1,r2,g,o))
    return np.array([[t,*a,*c,r1,r2,g] for t,a,c,r1,r2,g,o in L],np.float64)
HS=1.2
KB=np.array([.26,.055,.05,.07,.10]) # suavidade de cada grupo
@nb.njit(fastmath=True)
def prim(q,x,y,z):
    if q[0]==1:
        dx=(x-q[1])/q[4]; dy=(y-q[2])/q[5]; dz=(z-q[3])/q[6]; k0=np.sqrt(dx*dx+dy*dy+dz*dz); a=dx/q[4]; b=dy/q[5]; c=dz/q[6]; k1=np.sqrt(a*a+b*b+c*c)
        return k0*(k0-1)/max(k1,1e-6) if k0>1e-4 else -min(q[4],q[5],q[6])
    bx=q[4]-q[1]; by=q[5]-q[2]; bz=q[6]-q[3]; px=x-q[1]; py=y-q[2]; pz=z-q[3]; l=bx*bx+by*by+bz*bz; t=(px*bx+py*by+pz*bz)/l
    t=min(1.,max(0.,t)); ex=px-bx*t; ey=py-by*t; ez=pz-bz*t
    return np.sqrt(ex*ex+ey*ey+ez*ez)-(q[7]+(q[8]-q[7])*t)
@nb.njit(fastmath=True)
def smin(a,b,k):
    h=max(k-abs(a-b),0.)/k; return min(a,b)-h*h*h*k/6.
@nb.njit(fastmath=True)
def campo(Q,K,x,y,z):
    d0=9.;d1=9.;d2=9.;d3=9.;d4=9.; X9=x;Y9=y;Z9=z; hx=x/HS;hy=(y-4.0)/HS+4.0;hz=(z-4.5)/HS+4.5
    for i in range(Q.shape[0]):
        g=int(Q[i,9]); d=prim(Q[i],hx,hy,hz)*HS if (g==1 or g==2) else prim(Q[i],x,y,z)
        if g==0: d0=smin(d0,d,K[0]) if abs(x)>-1 else d0
        elif g==1: d1=smin(d1,d,K[1])
        elif g==2: d2=smin(d2,d,K[2])
        elif g==4: d4=smin(d4,d,K[4])
        else: d3=smin(d3,d,K[3])
    d0=smin(d0,d4,K[0])
    if d1<8: # olho fundo, narina, ceu da boca
        x=hx;y=hy;z=hz;d1/=HS;d2/=HS
        ax=abs(x)
        e=np.sqrt((ax-.285)**2+(y-4.115)**2+((z-5.02)*.8)**2)-.066; d1=-smin(-d1,e,.04)
        n=np.sqrt((ax-.135)**2+(y-4.075)**2+((z-5.745)*.8)**2)-.030; d1=-smin(-d1,n,.03)
        c=np.sqrt((x*.9)**2+((y-3.80)*1.35)**2)-.12+max(0.,z-5.5)*1.0; d1=-smin(-d1,max(c,4.85-z),.03) if z>4.8 else d1
        d0=smin(d0,smin(d1,d2,.05)*HS,.22)
    return min(d0,d3) if d3<8 else d0
@nb.njit(parallel=True,fastmath=True)
def grade(Q,K,x0,y0,z0,nx,ny,nz,h):
    F=np.empty((nx,ny,nz),np.float32)
    for i in nb.prange(nx):
        for j in range(ny):
            for k in range(nz): F[i,j,k]=campo(Q,K,x0+i*h,y0+j*h,z0+k*h)
    return F
@nb.njit(parallel=True,fastmath=True)
def pontos(Q,K,X):
    o=np.empty(len(X)); 
    for i in nb.prange(len(X)): o[i]=campo(Q,K,X[i,0],X[i,1],X[i,2])
    return o
QC=monta(P[:P9]); QA=monta(P[P9:])
def malha(Q,mn,mx,h,alvo,borda):
    n=[int(np.ceil((b-a)/h))+1 for a,b in zip(mn,mx)]; F=grade(Q,KB,*mn,*n,h); v,f,_,_=marching_cubes(F,0.,spacing=(h,h,h)); v+=np.array(mn)
    # so a maior peca
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    c=connected_components(coo_matrix((np.ones(len(f)*2),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),shape=(len(v),)*2))[1]; m=np.bincount(c).argmax(); f=f[c[f[:,0]]==m]
    print('bruta',len(v),len(f)); s=pyfqmr.Simplify(); s.setMesh(v,f); s.simplify_mesh(target_count=alvo,aggressiveness=4,preserve_border=borda,verbose=False); v,f,_=s.getMesh(); v=np.array(v); f=np.array(f)
    v[np.abs(v[:,0])<h*.6*borda,0]=0; return v,f
def grad(Q,X,e=.012):
    G=np.stack([pontos(Q,KB,X+d)-pontos(Q,KB,X-d) for d in np.eye(3)*e],1); return G/np.maximum(np.linalg.norm(G,axis=1,keepdims=True),1e-9)
if __name__=='__main__':
    t=time.time(); v1,f1=malha(QC,(0,-.03,-10.85),(1.9,4.7,6.35),.02,12500,True); print(len(v1),len(f1),time.time()-t)
    v2,f2=malha(QA,(.3,2.9,-5.05),(9.35,4.05,1.35),.02,4600,False); print(len(v2),len(f2),time.time()-t)
    n1=grad(QC,v1); n2=grad(QA,v2); n1[v1[:,0]==0,0]=0; n1/=np.linalg.norm(n1,axis=1,keepdims=True)
    # orientacao das faces
    for v,f,n in ((v1,f1,n1),(v2,f2,n2)):
        c=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); r=(c*n[f].sum(1)).sum(1)<0; print('viradas',r.mean()); 
        if r.mean()>.5: f[:]=f[:,::-1]
    v=np.r_[v1,v2]; n=np.r_[n1,n2]; f=np.r_[f1,f2+len(v1)]; parte=np.r_[np.zeros(len(v1),int),np.ones(len(v2),int)]
    # menos textura para a asa (fina) e mais para a cabeca: a escala entra na malha dada ao xatlas
    at=xatlas.Atlas(); esc=np.where(parte==1,.75,1.); dens=v.copy()
    at.add_mesh(dens.astype(np.float32),f.astype(np.uint32),n.astype(np.float32)); co=xatlas.ChartOptions(); co.max_iterations=3; co.normal_deviation_weight=1.2; po=xatlas.PackOptions(); po.resolution=2048; po.padding=5; po.bilinear=True
    at.generate(chart_options=co,pack_options=po); vm,fi,uv=at[0]; print('atlas',at.width,at.height,'cartas',at.chart_count,'uso',at.utilization, 'verts',len(vm))
    np.savez('metade.npz',v=v[vm],n=n[vm],f=fi,uv=uv,orig=vm,parte=parte[vm]); print(time.time()-t)
