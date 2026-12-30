import numpy as np, numba as nb, json, time
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from PIL import Image
import corpo as C
from corpo import V,B,PAI,campo,KB,QC,QA,P,HS,TIP,NR
rng=np.random.default_rng(7); D=np.load('metade.npz'); v,n,f,uv,parte=[D[k] for k in ('v','n','f','uv','parte')]; f=f.astype(np.int64)
Hd=lambda x,y,z: V(x*HS,(y-4.0)*HS+4.0,(z-4.5)*HS+4.5)
# ---------- eixo: cabeca -> rabo ----------
EIXO=[Hd(0,4.05,5.2),B['cabeca']]+[B[f'pes{i}'] for i in (5,4,3,2,1)]+[B['peito'],B['col2'],B['col1'],B['quadril']]+[B[f'rabo{i+1}'] for i in range(NR)]+[V(0,1.22,-10.7)]
EIXO=np.array(EIXO); ce=np.r_[0,np.cumsum(np.linalg.norm(np.diff(EIXO,axis=0),axis=1))]
def noEixo(X):
    best=np.full(len(X),1e9); S=np.zeros(len(X)); T=np.zeros((len(X),3)); Q=np.zeros((len(X),3))
    for i in range(len(EIXO)-1):
        a,b=EIXO[i],EIXO[i+1]; d=b-a; l=np.linalg.norm(d); t=np.clip((X-a)@d/l**2,0,1); q=a+t[:,None]*d; r=np.linalg.norm(X-q,axis=1); m=r<best; best[m]=r[m]; S[m]=ce[i]+t[m]*l; T[m]=d/l; Q[m]=q[m]
    return S,T,Q,best
# ---------- pesos ----------
OS=list(B); IO={o:i for i,o in enumerate(OS)}
@nb.njit(parallel=True,fastmath=True)
def dprim(q,X):
    o=np.empty(len(X))
    for i in nb.prange(len(X)): o[i]=C.prim(q,X[i,0],X[i,1],X[i,2])
    return o
def pesos(X,pt):
    W=np.full((len(X),len(OS)),9.)
    for t,a,c,r1,r2,g,o in P:
        q=np.array([t,*a,*c,r1,r2,g],float); Y=(X-V(0,4,4.5))/HS+V(0,4,4.5) if g in(1,2) else X; d=dprim(q,Y)*(HS if g in(1,2) else 1); W[:,IO[o]]=np.minimum(W[:,IO[o]],d)
    asa=np.array([o.startswith('a_') or o[0]=='f' for o in OS]); W[np.ix_(pt==0,asa)]=9; k=np.array([(not a) and o!='peito' for a,o in zip(asa,OS)]); W[np.ix_(pt==1,k)]=9; W[pt==1,IO['peito']]=np.maximum(W[pt==1,IO['peito']],0)+.12
    s=np.full(len(OS),.10); s[IO['mand']]=s[IO['cabeca']]=.05
    for o in OS:
        if o in('quadril','col1','col2','peito'): s[IO[o]]=.26
        elif o.startswith('pes'): s[IO[o]]=.17
        elif o.startswith('rabo'): s[IO[o]]=.15
    m=W.min(1,keepdims=True); w=np.exp(-(W-m)/s); i=np.argsort(-w,1)[:,:4]; w=np.take_along_axis(w,i,1); w[w<.03]=0; return i,w/w.sum(1,keepdims=True)
# ---------- ruido ----------
@nb.njit(fastmath=True)
def hs(i,j,k,s):
    h=np.sin(i*127.1+j*311.7+k*74.7+s*19.19)*43758.5453; return h-np.floor(h)
@nb.njit(fastmath=True)
def rui(x,y,z,s):
    i=np.floor(x);j=np.floor(y);k=np.floor(z);u=x-i;w=y-j;t=z-k;u=u*u*(3-2*u);w=w*w*(3-2*w);t=t*t*(3-2*t);o=0.
    for a in (0,1):
        for b in (0,1):
            for c in (0,1): o+=hs(i+a,j+b,k+c,s)*(u if a else 1-u)*(w if b else 1-w)*(t if c else 1-t)
    return o
@nb.njit(fastmath=True)
def worl(x,y,z,s):
    i=np.floor(x);j=np.floor(y);k=np.floor(z);a=9.;b=9.
    for p in range(-1,2):
        for q in range(-1,2):
            for r in range(-1,2):
                dx=i+p+hs(i+p,j+q,k+r,s)-x;dy=j+q+hs(i+p,j+q,k+r,s+1)-y;dz=k+r+hs(i+p,j+q,k+r,s+2)-z;d=dx*dx+dy*dy+dz*dz
                if d<a: b=a;a=d
                elif d<b: b=d
    return np.sqrt(a),np.sqrt(b)
@nb.njit(parallel=True,fastmath=True)
def fbm(X,fr,s,oc):
    o=np.empty(len(X))
    for i in nb.prange(len(X)):
        a=.5;q=fr;t=0.;m=0.
        for k in range(oc): t+=a*rui(X[i,0]*q,X[i,1]*q,X[i,2]*q,s+k);m+=a;a*=.5;q*=2.1
        o[i]=t/m
    return o
@nb.njit(parallel=True,fastmath=True)
def racha(X,fr,s):
    o=np.empty(len(X))
    for i in nb.prange(len(X)): a,b=worl(X[i,0]*fr,X[i,1]*fr,X[i,2]*fr,s); o[i]=b-a
    return o
ss=lambda a,b,x: (lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
# ---------- regioes ----------
SEG={'cab':0,'pes':1,'tronco':2,'rabo':3,'perna':4,'asa':5}
def regiao(X,N,pt):
    i,w=pesos(X,pt); nome=np.array([5 if (o.startswith('a_') or o[0]=='f') else 0 if o in('cabeca','mand','ling') else 1 if o.startswith('pes') else 3 if o.startswith('rabo') else 4 if o[:2] in('d_','t_') else 2 for o in OS]); r=nome[i[:,0]]; r[pt==1]=5
    S,T,Q,_=noEixo(X); up=N[:,1]; ventre=ss(-.25,-.72,up)*(ss(.62,.30,np.abs(X[:,0])))*np.isin(r,(1,2,3)); ventre=np.where((r==0),ss(-.4,-.8,up)*(i[:,0]==IO['mand']),ventre); dorso=ss(.15,.85,up)*(r!=5)
    pe=np.isin(i[:,0],[IO[o] for o in ('d_pe','t_pe')])
    tam=np.choose(r,[.062,.105,.125,.105,.095,.060])*(1+.45*dorso); tam=np.where(r==4,np.where(pe,.05,.055+.05*np.clip(X[:,1]/2.4,0,1)),tam); tam=np.where((r==0)&(X[:,2]>Hd(0,0,5.25)[2]),.042,tam); tam=np.where(r==3,.115-.055*np.clip((-X[:,2]-2.7)/7.5,0,1),tam)
    # direcao das escamas: para o rabo no tronco, para o pe na perna, para a ponta na asa
    d=T.copy(); m=r==4; d[m]=V(0,-1,-.25); m=r==5
    if m.any():
        for o in ('a_om','a_co','a_pu')+tuple(f'f{k}{l}' for k in TIP for l in 'ab'):
            q=m&(i[:,0]==IO[o]); a=B[o]; b={'a_om':B['a_co'],'a_co':B['a_pu'],'a_pu':B['f1a']+V(.4,0,0)}.get(o, B[o[:2]+'b'] if o.endswith('a') else TIP[int(o[1])] if o[0]=='f' else a); d[q]=b-a
        d[m&(i[:,0]==IO['peito'])]=B['a_co']-B['a_om']
    d-=N*(d*N).sum(1,keepdims=True); d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6); return r,tam,ventre,dorso,d,S,i
# ---------- atlas ----------
W0,H0=2560,2560
@nb.njit
def raster(uv,f,W,H):
    T=np.full((H,W),-1,np.int32); BA=np.zeros((H,W,2),np.float32)
    for t in range(len(f)):
        a=uv[f[t,0]];b=uv[f[t,1]];c=uv[f[t,2]]; x0=max(0,int(min(a[0],b[0],c[0])-2));x1=min(W-1,int(max(a[0],b[0],c[0])+2));y0=max(0,int(min(a[1],b[1],c[1])-2));y1=min(H-1,int(max(a[1],b[1],c[1])+2)); de=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(de)<1e-9: continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                px=x+.5;py=y+.5; u=((b[1]-c[1])*(px-c[0])+(c[0]-b[0])*(py-c[1]))/de; w=((c[1]-a[1])*(px-c[0])+(a[0]-c[0])*(py-c[1]))/de; g=1-u-w; m=min(u,w,g)
                if m>=-1e-4: T[y,x]=t; BA[y,x,0]=u; BA[y,x,1]=w
    return T,BA
@nb.njit(parallel=True)
def projeta(Q,K,X,N):
    # encosta o ponto na superficie esculpida de verdade
    O=X.copy()
    for i in nb.prange(len(X)):
        for k in range(4): d=campo(Q,K,O[i,0],O[i,1],O[i,2]); d=min(.03,max(-.03,d)); O[i]-=N[i]*d*.9
    return O
@nb.njit(parallel=True)
def oclusao(Q,K,X,N):
    o=np.empty(len(X))
    for i in nb.prange(len(X)):
        a=0.;w=1.
        for h in (.04,.10,.20,.36,.60): a+=w*max(0.,h-campo(Q,K,X[i,0]+N[i,0]*h,X[i,1]+N[i,1]*h,X[i,2]+N[i,2]*h))/h; w*=.8
        o[i]=max(0.,1-a*.42)
    return o
@nb.njit
def dardos(X,T,cel):
    g={}; ok=np.zeros(len(X),np.bool_); 
    for i in range(len(X)):
        a=int(np.floor(X[i,0]/cel));b=int(np.floor(X[i,1]/cel));c=int(np.floor(X[i,2]/cel)); bom=True
        for p in range(-1,2):
            for q in range(-1,2):
                for r in range(-1,2):
                    k=(a+p)*73856093^(b+q)*19349663^(c+r)*83492791
                    if k in g:
                        for j in g[k]:
                            m=.5*(T[i]+T[j]); d=(X[i,0]-X[j,0])**2+(X[i,1]-X[j,1])**2+(X[i,2]-X[j,2])**2
                            if d<m*m: bom=False;break
                    if not bom:break
                if not bom:break
            if not bom:break
        if bom:
            ok[i]=True;k=a*73856093^b*19349663^c*83492791
            if k in g: g[k].append(i)
            else: g[k]=nb.typed.List([i])
    return ok
@nb.njit(parallel=True,fastmath=True)
def escamas(X,I,CX,CN,CT,CS,al):
    H=np.zeros(len(X));K=np.zeros(len(X),np.int32);BO=np.ones(len(X))
    for i in nb.prange(len(X)):
        best=-1.;bk=-1;bq=1.
        for k in range(I.shape[1]):
            j=I[i,k];s=CS[j]*1.12;dx=X[i,0]-CX[j,0];dy=X[i,1]-CX[j,1];dz=X[i,2]-CX[j,2];t=CT[j];n=CN[j]
            bx=n[1]*t[2]-n[2]*t[1];by=n[2]*t[0]-n[0]*t[2];bz=n[0]*t[1]-n[1]*t[0]
            vv=(dx*t[0]+dy*t[1]+dz*t[2])/s;uu=abs(dx*bx+dy*by+dz*bz)/s;nn=abs(dx*n[0]+dy*n[1]+dz*n[2])/s
            if nn>1.: continue
            la=.66*(1-.35*max(0.,vv)); q=(uu/la)**2.4+(abs(vv-.08)/.92)**2.4
            if q<1:
                h=.30+.70*(vv*.5+.5)-.55*q**3+.30*np.exp(-(uu/.13)**2)*(1-q)+al[j]*.15
                if h>best: best=h;bk=j;bq=q
        H[i]=max(best,0.);K[i]=bk;BO[i]=bq
    return H,K,BO
if __name__=='__main__':
    t0=time.time(); T,BA=raster(uv*np.array([W0,H0]),f,W0,H0); my,mx=np.nonzero(T>=0); tt=T[my,mx]; b0=BA[my,mx,0][:,None].astype(float); b1=BA[my,mx,1][:,None].astype(float); b2=1-b0-b1; F=f[tt]
    X=v[F[:,0]]*b0+v[F[:,1]]*b1+v[F[:,2]]*b2; N=n[F[:,0]]*b0+n[F[:,1]]*b1+n[F[:,2]]*b2; N/=np.linalg.norm(N,axis=1,keepdims=True); pt=parte[F[:,0]]; print('texels',len(X),time.time()-t0)
    N0=N.copy()
    for q,k in ((QC,0),(QA,1)): m=pt==k; X[m]=projeta(q,KB,X[m],N[m]); N[m]=C.grad(q,X[m],.006)
    ar=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1).sum()/2; e1=uv[f[:,1]]-uv[f[:,0]]; e2=uv[f[:,2]]-uv[f[:,0]]; au=np.abs((e1[:,0]*e2[:,1]-e1[:,1]*e2[:,0])).sum()/2*W0*H0; mt=np.sqrt(ar/au); print('area',ar,'metro/texel',mt)
    r,tam,ven,dor,di,S,bo=regiao(X,N,pt)
    # semeia as escamas
    ii=rng.choice(len(X),min(len(X),700000),replace=False); jit=ii; sz=tam[ii]*(.8+.5*fbm(X[ii],1.7,3,2)); ok=dardos(X[ii],sz,.2); ii=ii[ok]; sz=sz[ok]; print('escamas',len(ii),time.time()-t0)
    kd=cKDTree(X[ii]); _,I=kd.query(X,k=12,workers=-1); al=rng.random(len(ii)); H,K,BO=escamas(X,I,X[ii],N[ii],di[ii],sz,al); print('alturas',time.time()-t0)
    s1=sz[np.maximum(K,0)]; a1=al[np.maximum(K,0)]; hE=H*s1*.20
    # placas largas do ventre
    pl=np.where(r==1,.17,.21); ph=S/pl+(fbm(X,2.2,9,2)-.5)*.35; fr=ph-np.floor(ph); hV=(.25+.75*fr)*.030*ss(0,.09,1-fr)-.012*ss(.35,.5,np.abs(X[:,0])); idv=np.floor(ph)
    vm=ss(.35,.65,ven+(fbm(X,6,4,2)-.5)*.4); h=hE*(1-vm)+hV*vm
    # pele grossa: rugas, fissuras, poros e caroços
    ru=np.abs(fbm(X,7,21,4)-.5)*2; fi=racha(X,5.5,31); f2=racha(X,16,41); po=fbm(X,70,51,2); ca=fbm(X,2.6,61,3); ver=np.clip(racha(X,26,71),0,1)
    fis=ss(.055,.0,fi)*ss(.42,.6,ca); mic=ss(.10,.0,f2)
    h+= (ru-.4)*.010 - fis*.026 - mic*.0045*(1-vm*.5) + (po-.5)*.0045 + (fbm(X,34,81,2)-.5)*.007
    verr=ss(.70,.80,fbm(X,19,91,1))*(1-vm)*ss(.45,.6,fbm(X,1.6,95,2)); h+=verr*.012
    ao=np.empty(len(X)); 
    for q,k in ((QC,0),(QA,1)): m=pt==k; ao[m]=oclusao(q,KB,X[m],N[m])
    print('ao',time.time()-t0)
    # relevo -> normal em espaco de tangente, somando a diferenca entre a escultura e a malha leve
    im=np.zeros((H0,W0),np.float32); im[my,mx]=h; vz=T<0; idx=ndi.distance_transform_edt(vz,return_distances=False,return_indices=True); im=im[idx[0],idx[1]]; im=ndi.gaussian_filter(im,.55)
    gx=ndi.sobel(im,1)/8/mt; gy=ndi.sobel(im,0)/8/mt
    e1=v[f[:,1]]-v[f[:,0]]; e2=v[f[:,2]]-v[f[:,0]]; u1=uv[f[:,1]]-uv[f[:,0]]; u2=uv[f[:,2]]-uv[f[:,0]]; de=u1[:,0]*u2[:,1]-u2[:,0]*u1[:,1]; de=np.where(np.abs(de)<1e-14,1e-14,de)[:,None]; Tg=(e1*u2[:,1:]-e2*u1[:,1:])/de; Bt=(e2*u1[:,:1]-e1*u2[:,:1])/de
    Tg=Tg[tt]; Bt=Bt[tt]; Tg-=N0*(Tg*N0).sum(1,keepdims=True); Tg/=np.linalg.norm(Tg,axis=1,keepdims=True)+1e-12; Bt-=N0*(Bt*N0).sum(1,keepdims=True); Bt/=np.linalg.norm(Bt,axis=1,keepdims=True)+1e-12
    ns=np.stack([(N*Tg).sum(1),(N*Bt).sum(1),np.maximum((N*N0).sum(1),.3)],1); fo=1.25; nn=np.stack([ns[:,0]/ns[:,2]-gx[my,mx]*fo,ns[:,1]/ns[:,2]-gy[my,mx]*fo,np.ones(len(X))],1); nn/=np.linalg.norm(nn,axis=1,keepdims=True)
    # cor
    c=lambda *a: np.array(a,float)/255
    mx3=lambda a,b,t: a+(b-a)*t[:,None]
    f1=fbm(X,.9,101,4); f3=fbm(X,3.2,111,3)
    cor=mx3(np.tile(c(116,70,50),(len(X),1)),np.tile(c(150,88,58),(len(X),1)),ss(.35,.7,f1)); cor=mx3(cor,np.tile(c(62,45,40),(len(X),1)),np.clip(dor*1.1+ss(.55,.75,f3)*.45,0,1)*.88); cor=mx3(cor,np.tile(c(168,116,82),(len(X),1)),vm*.8)
    cor=mx3(cor,np.tile(c(72,50,43),(len(X),1)),(r==5)*.7); cor=mx3(cor,np.tile(c(70,52,45),(len(X),1)),((r==4)*ss(1.3,.35,X[:,1]))*.75); cor=mx3(cor,np.tile(c(78,54,45),(len(X),1)),(r==0)*.55)
    # boca por dentro
    Y=(X-V(0,4,4.5))/HS+V(0,4,4.5); JJ=C.J(0,3.80,5.2); dentro=((r==0)&(Y[:,2]>4.72)&(((bo[:,0]==IO['cabeca'])&(N[:,1]<-.35)&(np.abs(Y[:,0])<.20))|((bo[:,0]==IO['mand'])&(N[:,1]>.45)&(np.abs(Y[:,0])<.17)&(Y[:,2]<5.62)))).astype(float); cor=mx3(cor,np.tile(c(120,44,40),(len(X),1)),dentro*.9)
    var=.74+.52*a1; cor*= (var*(1-vm)+vm*(.86+.28*np.modf(np.abs(np.sin(idv*12.9898)*43758.5))[0]))[:,None]
    cav=ss(0,.9,H)*(1-vm)+vm*ss(0,.25,np.minimum(fr,1-fr)*2+.1); cor*=(.42+.72*cav)[:,None]; bor=ss(.45,.85,H)*(1-vm); cor=mx3(cor,np.tile(c(176,140,112),(len(X),1)),bor*.20*(.4+a1*.8))
    cor*=(1-.72*fis)[:,None]; cor*=(1-.38*mic)[:,None]; cor*=(.80+.36*po)[:,None]; cor*=(.84+.3*ru)[:,None]; cor=mx3(cor,np.tile(c(150,118,92),(len(X),1)),verr*.35)
    cor=mx3(cor,np.tile(c(66,70,40),(len(X),1)),dor*ss(.60,.76,fbm(X,4,131,4))*.35) # musgo nas costas
    cor*=(.30+.70*ao)[:,None]; cor=np.clip(cor,0,1)
    def grava(a,nome,q):
        g=np.zeros((H0,W0,3),np.float32); g[my,mx]=a; g=g[idx[0],idx[1]]; Image.fromarray((np.clip(g,0,1)*255+.5).astype(np.uint8)).save(nome,quality=q,method=5)
    grava(cor,'../dragao/t/dragao.webp',84); grava(nn*V(1,-1,1)*.5+.5,'../dragao/t/dragao_n.webp',86); print('fim',time.time()-t0)
