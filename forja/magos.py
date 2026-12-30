# quatro magos: roupas moldadas no corpo escaneado. As partes soltas (saia, painel, capa, manga) sao pano simulado no jogo; aqui vai o que segue o corpo
import numpy as np, json, sys, subprocess, os
if len(sys.argv)<2:
    ps=[subprocess.Popen([sys.executable,'magos.py',str(i)]) for i in range(4)]; assert all(p.wait()==0 for p in ps); blob=b''; idx=[]
    for i in range(4):
        q=np.load(f'/tmp/mago{i}.npz'); d={}
        for k in 'pnujwcei': a=q[k]; blob+=b'\0'*(-len(blob)%4); d[k]=[len(blob),int(a.size),a.dtype.str[1:]]; blob+=a.tobytes()
        idx.append(d); print(i,len(q['p'])//3,len(q['i'])//3,'tri')
    hd=json.dumps({'magos':idx}).encode(); hd+=b' '*(-len(hd)%4); open('/home/claude/dragao/m/magos.bin','wb').write(np.uint32(len(hd)).tobytes()+hd+blob); print(len(blob)//1024,'KB'); sys.exit()
W9=int(sys.argv[1]); FEMI=W9==2
from glb import *; from PIL import Image; from scipy.spatial import cKDTree; from scipy import ndimage as ndi; import pyfqmr, contextlib, io as _io
G_=open('guerreiro.py').read().split('\n')
with contextlib.redirect_stdout(_io.StringIO()): exec('\n'.join(G_[0:60]))
if FEMI: # corpo de mulher: ombro e cintura finos, busto e quadril
    v=C['v']; X=v.copy(); y=X[:,1]; ar=np.char.find(dom,'Arm')>=0; ar|=(np.char.find(dom,'Hand')>=0)|(np.char.find(dom,'Finger')>=0)
    for S in 'LR':
        for a,b,k in ((S+'_UpperArm',S+'_Forearm',.78),(S+'_Forearm',S+'_Hand',.80),(S+'_Calf',S+'_Foot',.90)):
            m=dom==a; e=nrm(PO[b]-PO[a]); r=X[m]-PO[a]; al=np.outer(r@e,e); X[m]=PO[a]+al+(r-al)*k
    t=~ar&(y>.80)&(y<1.53); yy=y[t]; sx=np.interp(yy,[.80,.92,1.02,1.12,1.22,1.32,1.42,1.50],[1.04,1.08,.95,.80,.84,.86,.88,.86]); sz=np.interp(yy,[.80,.92,1.02,1.12,1.22,1.32,1.42,1.50],[1.02,1.02,.92,.86,.86,.86,.86,.86]); X[t,0]*=sx; X[t,2]=(X[t,2]+.01)*sz-.01
    b=0
    for s in (-1,1): b=b+np.exp(-((X[t,0]-s*.068)/.050)**2-((yy-1.262)/.052)**2)
    X[t,2]+=np.minimum(b,1.15)*.058*ss(.0,.06,X[t,2]); C['v']=X; TC=cKDTree(X); C['n']=normais(X,C['f'])
src=G_; exec('\n'.join(G_[102:108]))
L_=open('gente.py').read().split('\n'); a0=next(i for i,l in enumerate(L_) if l.startswith('partes={}; HM_')); a1=next(i for i,l in enumerate(L_) if l.startswith('G9={}'))
with contextlib.redirect_stdout(_io.StringIO()): exec('\n'.join(L_[a0:a1+3]))
LAY=['pele','cabC','cabD','fem2','cabA','la','p0','p1','p2','p3','couro','ouro','cabelo']; I={n:i for i,n in enumerate(LAY)}; I.update(aco=I['ouro'],cabB=I['cabA'],fem1=I['fem2'],fem3=I['fem2'],brocado=I['la'],tabardo=I['la'],malha=I['couro'],pelo=I['la'])
# tinta: 0 nada 1 pano 2 forro/segundo 3 couro 4 ouro 5 cabelo 6 detalhe 7 joia 8 couro escuro
partes={}; EB={}
def junta(nm,v,n,u,j,w,f,e=None):
    q=partes.setdefault(nm,[[],[],[],[],[],[],0]); [q[k].append(np.asarray(a,float)) for k,a in enumerate((v,n,u,j,w))]; q[5].append(np.asarray(f)+q[6]); q[6]+=len(v); EB.setdefault(nm,[]).append(np.full((len(v),2),255.) if e is None else np.minimum(e*1000,255))
# folha com debrum de ouro: mede em metros a distancia ate as bordas pedidas (l lado, b barra, t topo)
def pec(l,s,fn,nu,nv,jw,eu=None,ev=None,bd='lb',esp=.003,fecha=False,uv01=False):
    global EIXO_; uu,vv=np.meshgrid(np.linspace(0,1,nu+1),np.linspace(0,1,nv+1)); g=np.array([fn(a,b) for a,b in zip(uu.ravel(),vv.ravel())]).reshape(nv+1,nu+1,3); du=np.gradient(g,axis=1); dv=np.gradient(g,axis=0)
    if fecha: du[:,0]=du[:,-1]=(g[:,1]-g[:,-2])/2
    n_=nrm(np.cross(du,dv)); n_=-n_ if (n_*(g-EIXO_)).sum()<0 else n_
    su=np.r_[np.zeros((1,nv+1)),np.cumsum(np.linalg.norm(np.diff(g,axis=1),axis=2),1).T].T; sv=np.r_[np.zeros((1,nu+1)),np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=2),0)]; ex=np.full(su.shape,9.); ey=np.full(su.shape,9.)
    if 'l' in bd: ex=np.minimum(su,su[:,-1:]-su)
    if 'b' in bd: ey=np.minimum(ey,sv[-1:]-sv)
    if 't' in bd: ey=np.minimum(ey,sv)
    L=nu+1; f=np.array([t for b in range(nv) for a in range(nu) for i in [b*L+a] for t in ((i,i+1,i+L),(i+1,i+L+1,i+L))]); o=(g+n_*esp).reshape(-1,3); c=np.cross(o[f[:,1]]-o[f[:,0]],o[f[:,2]]-o[f[:,0]]); f=f[:,::-1] if (c*n_.reshape(-1,3)[f[:,0]]).sum()<0 else f
    uvs=np.stack([uu.ravel(),vv.ravel()],1) if uv01 else np.stack([(su/ (eu or .42)).ravel(),(sv/(ev or .42)).ravel()],1); j,w=jw(g.reshape(-1,3)); e=np.stack([ex.ravel(),ey.ravel()],1); junta(nome(l,s),o,n_.reshape(-1,3),uvs,j,w,f,e)
    # borda dobrada para dentro
    lp=[k for k in range(L)]+[b*L+nu for b in range(1,nv+1)]+[nv*L+a for a in range(nu-1,-1,-1)]+[b*L for b in range(nv-1,-1,-1)]; aneis=[lp] if not fecha else [list(range(L)),[nv*L+a for a in range(L)]]; gi=(g-n_*.006).reshape(-1,3)
    for r in aneis: m=len(r); q=np.r_[o[r],gi[r]]; ff=np.array([(i,i+1,i+m) for i in range(m-1)]+[(i+1,i+m+1,i+m) for i in range(m-1)]); cn=nrm(o[r]-g.reshape(-1,3).mean(0)); junta(nome(l,s),np.r_[q,q],np.r_[cn,cn,cn,cn],np.r_[uvs[r]]*1. if False else np.r_[uvs[r],uvs[r],uvs[r],uvs[r]],np.r_[j[r],j[r],j[r],j[r]],np.r_[w[r],w[r],w[r],w[r]],np.r_[ff,ff[:,::-1]+2*m],np.r_[e[r],e[r],e[r],e[r]])
def base3(n): n=nrm(n); a=nrm(np.cross(n,V(0,1,0) if abs(n[1])<.9 else V(1,0,0))); return a,np.cross(n,a),n
def rev(l,s,c,n,pf,jw,nu=18,ex=1.,esc=1.): # torneado: perfil (raio, altura) em volta de n
    a,b,k=base3(n); m=len(pf); A=np.linspace(0,2*np.pi,nu+1); g=np.array([[c+(a*np.cos(t)*ex+b*np.sin(t))*r+k*h for t in A] for r,h in pf]); v=g.reshape(-1,3); L=nu+1; f=np.array([q for i in range(m-1) for z in range(nu) for o in [i*L+z] for q in ((o,o+1,o+L),(o+1,o+L+1,o+L))]); nn=normais(v,f); 
    if (nn*(v-c-k*np.mean([h for _,h in pf]))).sum()<0: f=f[:,::-1]; nn=-nn
    u=np.array([[t/6.2832*esc*3,h*18*esc+r*9*esc] for r,h in pf for t in A]); junta(nome(l,s),v,nn,u,*jw(v),f)
def toro(c,n,R,r,jw,l='ouro',s=4,nu=20,nv=7,ex=1.): rev(l,s,c,n,[(R+np.cos(t)*r,np.sin(t)*r) for t in np.linspace(0,2*np.pi,nv+1)],jw,nu,ex)
def joia(c,n,R,jw,ex=1.): # engaste de ouro, pedra lapidada e garras
    toro(c,n,R*1.18,R*.26,jw,ex=ex); rev('ouro',4,c,n,[(R*1.5,-R*.2),(R*1.52,R*.02),(R*1.2,R*.12)],jw,18,ex); rev('ouro',7,c,n,[(R,0),(R*.86,R*.36),(R*.52,R*.56),(0.0001,R*.60)],jw,8,ex); a,b,k=base3(n)
    for t in np.linspace(0,2*np.pi,5)[:-1]+.785: rev('ouro',4,c+(a*np.cos(t)*ex+b*np.sin(t))*R*1.05+k*R*.18,k,[(R*.17,-R*.2),(R*.15,R*.2),(.0001,R*.32)],jw,6)
def elo(P,jw,R=.0085,r=.0024): # corrente de elos
    P=np.array(P); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; n=max(2,int(s[-1]/(R*1.55)))
    for i in range(n):
        q=(i+.5)/n*s[-1]; c=np.array([np.interp(q,s,P[:,k]) for k in range(3)]); d=nrm(np.array([np.interp(min(q+.004,s[-1]),s,P[:,k])-np.interp(max(q-.004,0),s,P[:,k]) for k in range(3)])); o=nrm(np.cross(d,V(0,0,1) if i%2 else V(0,1,.2))); t=np.linspace(0,2*np.pi,9); x=np.cross(o,d); g=[]
        for a in t: 
            for b in np.linspace(0,2*np.pi,5): rr_=R+np.cos(b)*r; g.append(c+(d*np.cos(a)*1.35+x*np.sin(a)*.8)*rr_+o*np.sin(b)*r)
        v=np.array(g); f=np.array([z for a in range(8) for b in range(4) for k in [a*5+b] for z in ((k,k+1,k+5),(k+1,k+6,k+5))]); nn=normais(v,f); 
        if (nn*(v-np.repeat(v.reshape(9,5,3).mean(1),5,0))).sum()<0: f=f[:,::-1]; nn=-nn
        junta(nome('ouro',4),v,nn,np.tile([.3,.3],(len(v),1))+v[:,:2]*3,*jw(v),f)
def caixa9(l,s,c,R,sz,jw,e=.35,esc=3.): # bolsa: superelipsoide
    U=np.linspace(0,2*np.pi,19); W=np.linspace(-np.pi/2,np.pi/2,11); sg=lambda a,k:np.sign(a)*np.abs(a)**k; g=np.array([[sg(np.cos(w),e)*sg(np.sin(u),e)*sz[0],sg(np.sin(w),e)*sz[1],sg(np.cos(w),e)*sg(np.cos(u),e)*sz[2]] for w in W for u in U]); v=c+g@np.array(R); f=np.array([z for a in range(10) for b in range(18) for k in [a*19+b] for z in ((k,k+1,k+19),(k+1,k+20,k+19))]); nn=normais(v,f)
    if (nn*(v-c)).sum()<0: f=f[:,::-1]; nn=-nn
    junta(nome(l,s),v,nn,np.stack([g[:,0]+g[:,2],g[:,1]],1)*esc,*jw(v),f)
pB=lambda v:pesoCorpo(v,6); fx=lambda *p:(lambda v:fixo(len(v),*p)); QU=fx(('Pelvis',1.)); PEI=fx(('Spine2',1.)); CAB_=fx(('Head',1.))
def mantelete(l,s,rx,rz,yf,yl,yb,y0=1.505,r0=.088,abre=0.,nu=56,nv=12,ep=2.4,on=.008,bd='lb',off=.0,fora=.010): # gola larga sobre os ombros
    global EIXO_; EIXO_=V(0,1.38,0)
    def fn(a,b):
        an=(abre+(2*np.pi-2*abre)*a) if abre else (a*2-1)*(np.pi-1e-4); c,s9=np.cos(an),np.sin(an); yh=(yf if c>0 else yb)*c*c+yl*s9*s9; rh=1/np.sqrt((s9/rx)**2+(c/rz)**2); r=r0+(rh-r0)*b**.80+fora*min(1,b*4); y=y0+.012*(c<0)*abs(c)-(y0-yh)*b**ep; w=on*b*np.sin(an*9+1.3*np.sin(an*2)); return V(s9*(r+w),y+w*.4+off,-.008+c*(r+w)*(1.-.10*(1-b)))
    pec(l,s,fn,nu,nv,pB,bd=bd if not abre else 'lb',fecha=not abre)
def cinta(y,h,off,l='couro',s=3,ar=True,inc=0.,oval=0.): 
    global EIXO_; EIXO_=V(0,1.,.01); pec(l,s,lambda a,b:T3(y+h*(.5-b)+inc*np.sin(a*6.2832-np.pi),a*6.2832-np.pi,off+.004*np.sin(b*np.pi)),56,3,pB,.30,.30,'',.003,True)
    if ar: [pec('ouro',4,lambda a,b,q=q:T3(y+q*h*.46+.005*(.5-b)*2+inc*np.sin(a*6.2832-np.pi),a*6.2832-np.pi,off+.006),56,1,pB,.2,.2,'',.003,True) for q in (-1,1)]
def tira(y,am,fa,off,h=.036,l='couro',s=3): 
    global EIXO_; EIXO_=V(0,1.2,.01); pec(l,s,lambda a,b:(lambda an:T3(min(1.45,y+am*np.sin(an+fa)+h*(.5-b)),an,off))(a*6.2832-np.pi),64,2,pB,.3,.3,'',.003,True)
def fivela(an,y,off,w=.028,h=.036,ang=0.):
    p=T3(y,an,off); n=V(np.sin(an),0,np.cos(an)); t=V(np.cos(an),0,-np.sin(an)); u=V(0,1,0); c,s=np.cos(ang),np.sin(ang); t,u=t*c+u*s,u*c-t*s; P=[p+t*a*w+u*b*h for a,b in ((-1,-.7),(-.7,-1),(.7,-1),(1,-.7),(1,.7),(.7,1),(-.7,1),(-1,.7),(-1,-.7))]; tubo(P,.0042,pB); tubo([p-t*w*.9+n*.003,p+t*w*.9+n*.003],.003,pB)
def tubo(P,r,jw,l='ouro',s=4,nv=6,r1=None): # cano por pontos
    P=np.array(P); m=len(P); T_=nrm(np.gradient(P,axis=0)); k=V(0,0,1) if abs(T_[0][2])<.8 else V(0,1,0); g=[]; t=np.linspace(0,2*np.pi,nv+1)
    for i in range(m): x=nrm(np.cross(T_[i],k)); y9=np.cross(T_[i],x); rr_=r if r1 is None else r+(r1-r)*i/(m-1); g+=[P[i]+(x*np.cos(a)+y9*np.sin(a))*rr_ for a in t]
    v=np.array(g); L=nv+1; f=np.array([z for i in range(m-1) for a in range(nv) for q in [i*L+a] for z in ((q,q+1,q+L),(q+1,q+L+1,q+L))]); nn=normais(v,f); 
    if (nn*(v-np.repeat(P,L,0))).sum()<0: f=f[:,::-1]; nn=-nn
    junta(nome(l,s),v,nn,np.stack([np.tile(t/6.28,m)*.15,np.repeat(np.arange(m)*.06,L)],1),*jw(v),f)
def bolsa(an,y,off=.06,sz=(.050,.058,.026)): p=T3(y+.05,an,off); p[1]=y; n=V(np.sin(an),0,np.cos(an)); t=V(np.cos(an),0,-np.sin(an)); R=[t,V(0,1,0),n]; caixa9('couro',3,p,R,sz,QU); caixa9('couro',8,p+V(0,sz[1]*.42,0)+n*.004,R,(sz[0]*1.06,sz[1]*.56,sz[2]*1.12),QU,.3); joia(p+n*(sz[2]*1.13)+V(0,sz[1]*.06,0),n,.008,QU); [tubo([p+t*a*sz[0]*.6+V(0,sz[1]*.9,0)+n*.01,p+t*a*sz[0]*.6+V(0,sz[1]*1.5,0)-n*.012],.007,QU,'couro',3) for a in (-1,1)]
def bracal(l='couro',s=3,t0=.30,t1=.96):
    for S in 'LR':
        global EIXO_; fa_,ha_=PO[S+'_Forearm'],PO[S+'_Hand']; e,x,z=quadro(fa_,ha_,V(0,.2,-1)); lf=np.linalg.norm(ha_-fa_); EIXO_=(fa_+ha_)/2; J=fx((S+'_Forearm',1.)); tb=ndi.gaussian_filter(np.array([[raioCorpo(fa_,e,x,z,lf*tt,aa) for aa in np.linspace(-np.pi,np.pi,17)[:-1]] for tt in np.linspace(.2,1,9)]),(1.2,2.2),mode=('nearest','wrap')); R=lambda t,a,o:fa_+e*lf*t+(x*np.cos(a)+z*np.sin(a))*(ndi.map_coordinates(tb,[[np.clip((t-.2)/.8*8,0,8)],[((a+np.pi)%(2*np.pi))/(2*np.pi)*16]],order=1,mode='grid-wrap')[0]+o); ex=.0 if not FEMI else -.012
        pec(l,s,lambda a,b:R(t0+(t1-t0)*b,a*6.2832,.020+ex),20,6,J,.25,.25,'',.003,True)
        for t in (t0+.02,(t0+t1)/2,t1-.02): pec('ouro',4,lambda a,b,t=t:R(t+(b-.5)*.045,a*6.2832,.026+ex),20,1,J,.2,.2,'',.003,True)
def bota9(alt,placa=True):
    bota(alt,'couro',8); global EIXO_
    for S in 'LR':
        ca,fo,th=PO[S+'_Calf'],PO[S+'_Foot'],PO[S+'_Thigh']; ld=np.sign(ca[0]); e,x,z=quadro(ca,fo,V(ld*.12,0,1)); lc=np.linalg.norm(fo-ca); EIXO_=(ca+fo)/2
        for t in (.42,.60,.78): pec('couro',3,lambda a,b,t=t:(lambda an:ca+e*lc*(t+(b-.5)*.05)+(x*np.cos(an)+z*np.sin(an))*(raioCorpo(ca,e,x,z,t*lc,an)+.026))(a*6.2832),18,1,fx((S+'_Calf',1.)),.3,.3,'',.003,True)
        if placa:
            pec('couro',8,lambda a,b:(lambda an,t:ca+e*lc*t+(x*np.cos(an)+z*np.sin(an))*(raioCorpo(ca,e,x,z,t*lc,an)+.030+.012*np.exp(-(an/.3)**2)))((a-.5)*2.5*(1-.35*b),.10+.62*b),12,10,fx((S+'_Calf',1.)),.25,.25,'lbt'); EIXO_=ca-V(0,0,.05); pec('couro',8,lambda a,b:ca+e*(b-.55)*.19+x*np.cos((a-.5)*2.7)*(.066+.034*np.sin(b*np.pi))+z*np.sin((a-.5)*2.7)*(.068+.016*np.sin(b*np.pi)),12,8,fx((S+'_Calf',.6),(S+'_Thigh',.4)),.25,.25,'lbt'); joia(ca+x*.104,x,.011,fx((S+'_Calf',.6),(S+'_Thigh',.4)))
def capuz9(l,s,c=None,off=0.): # capuz fundo: arcos que saem do rosto e fecham atras da nuca
    global EIXO_; EIXO_=V(0,1.66,-.02)
    def fn(a,t):
        u=(a-.5)*2; k=abs(u); sg=np.sign(u); q=max(0,1-t**2.6)**.5; w=.142*(.10+.90*q)*(1+.10*np.sin(min(1,t*1.6)*np.pi)); h=.150*(.18+.82*q)
        if k<.52: f=k/.52*np.pi/2; x=w*np.sin(f)**.9; y=1.678+h*np.cos(f)+.026*np.exp(-(f/.38)**2)*(1-t)**1.5; fr=np.cos(f)
        else: g=(k-.52)/.48; x=w*(1+.05*np.sin(g*np.pi)+.22*g*g+.35*g*g*t); y=1.690-(1.690-1.487+.03*t)*g; fr=0; 
        z=.128+.078*fr**.8-.300*t+.020*np.sin(k*np.pi)*(1-t); g2=max(0,(k-.52)/.48); z+=.030*g2*(1-t)*1.-.020*g2; do=.007*np.sin(t*22+k*7)*ss(.05,.25,t)*(1-.4*fr); return V(sg*(x+do),y+do*.7,z)
    pec(l,s,fn,44,16,lambda v:(lambda t:(np.tile([IO['Spine2'],IO['Neck'],IO['Head'],0],(len(v),1)),np.stack([(1-t)*.6,(1-t)*.4,t,0*t],1)))(ss(1.50,1.62,v[:,1])),bd='t')
def gola9(l,s,y0,y1,r0,r1,abre,l2=None,s2=None,ond=.0,bico=.03): # gola alta aberta na frente
    global EIXO_; EIXO_=V(0,1.52,.02)
    def fn(a,b): an=np.pi+(a-.5)*2*(np.pi-abre); fr=abs(a-.5)*2; r=r0+(r1-r0)*b**1.3+.030*fr**3*b; return V(np.sin(an)*r*1.04,y0+(y1-y0)*b*(1-.12*(1-fr))+bico*fr**4*b+ond*np.sin(a*20)*b,-.012+np.cos(an)*r*1.02+.012*fr**2)
    pec(l,s,fn,36,8,lambda v:(lambda t:(np.tile([IO['Spine2'],IO['Neck'],0,0],(len(v),1)),np.stack([1-t,t,0*t,0*t],1)))(ss(y0-.02,y1,v[:,1])*.7),bd='lt')
    if l2: pec(l2,s2,lambda a,b:(lambda p:p-nrm(V(p[0],0,p[2]+.012))*.007)(fn(a,b)),36,8,lambda v:(lambda t:(np.tile([IO['Spine2'],IO['Neck'],0,0],(len(v),1)),np.stack([1-t,t,0*t,0*t],1)))(ss(y0-.02,y1,v[:,1])*.7),bd='')
def frente(l,s,w0,w1,y0,y1,off,bd='l',an0=0.,uv=False,nu=10,nv=16): # faixa vertical no peito (ou costas), w em metros
    global EIXO_; EIXO_=V(0,1.2,.01); pec(l,s,lambda a,b:(lambda y,w:T3(y,an0+(a-.5)*w/max(.09,RTq(y,an0)),off))(y0+(y1-y0)*b,w0+(w1-w0)*b),nu,nv,pB,.42,.42,bd,.003,False,uv)
# ===== montagem =====
if W9==0: # gelo: velho de capuz, manto azul com ouro
    q=cabeca('c'); pescoco(); luva('couro',3); base_calca(2); bota9(.42); tronco('la',1,.020,1.47,manga=1,am=.010,esc=2.4); capuz9('la',1,'c',.004)
    mantelete('la',1,.355,.230,1.20,1.24,1.18,on=.012); mantelete('la',1,.285,.185,1.33,1.36,1.32,y0=1.512,off=.020,fora=.034,on=.006); frente('p0',1,.20,.23,1.44,1.00,.026,'',uv=True)
    cinta(1.000,.090,.044); cinta(.930,.034,.050,inc=.022); tira(1.10,.13,.75,.040,.040); tira(1.08,.08,-2.2,.042,.030); joia(T3(1.0,0,.060),V(0,0,1),.030,pB); joia(T3(1.335,.62,.075),nrm(V(.5,.3,.8)),.016,PEI); joia(T3(1.335,-.62,.075),nrm(V(-.5,.3,.8)),.016,PEI); fivela(.55,1.0,.056); fivela(-.55,1.0,.056); fivela(-.45,1.13,.050,.022,.028,.7)
    bolsa(-1.25,.86,.075,(.060,.075,.036)); bolsa(1.35,.90,.066,(.045,.052,.028))
    c=T3(.93,-.80,.090); d=nrm(V(.30,1,.05)); [rev('la',6,c+d*(-.13)+V(z*.018,0,abs(z)*.004),d,[(.0001,0),(.021,.001),(.022,.02),(.0215,.24),(.021,.262),(.012,.263),(.0001,.255)],QU,14) for z in (0,1)]; toro(c+V(.009,0,0),d,.036,.006,QU,'couro',3); toro(c+V(.009,0,0)+d*.07,d,.036,.005,QU,'couro',3)
    elo([T3(1.335,.62,.085)+(T3(1.335,-.62,.085)-T3(1.335,.62,.085))*t+V(0,-.055*np.sin(t*np.pi),.050*np.sin(t*np.pi)) for t in np.linspace(0,1,14)],PEI); elo([T3(.95,a,.075)+V(0,-.055*np.sin((a+1.1)/2.2*np.pi)**1,0) for a in np.linspace(-1.1,1.1,18)],QU,.007); bracal()
    # barba longa em mechas
    fios(q,lambda p,n:1.50<p[1]<1.632 and p[2]>.045 and n[2]>-.1 and abs(p[0])<.066 and not(abs(p[0])<.024 and p[1]>1.606),lambda p:.21*ss(.075,.0,abs(p[0]))*ss(1.64,1.57,p[1])+.045,lambda p,l,n:(n*.6+V(p[0]*.6,-1,.18),V(-p[0]*3.5,-1.4,-.12)),.026,7,.0072,seed=3,solto=.088)
elif W9==1: # fogo: jovem, casaco vermelho aberto, colete preto
    q=cabeca('d'); pescoco(); luva('couro',3); base_calca(8); bota9(.46); tronco('la',1,.020,1.47,manga=1,am=.010,esc=2.4); pano('la',8,(ybr>1.36)&(ybr<1.515)&~ehMao&~ehBraco&~ehAnte,.013,2.); frente('couro',8,.235,.225,1.455,.97,.028,''); frente('p1',1,.115,.10,1.42,1.02,.033,'l'); [frente('la',1,.070,.085,1.46,.97,.040,'l',an0=s*.86,nu=5) for s in (-1,1)]
    mantelete('la',2,.345,.200,1.27,1.26,1.20,abre=.42,on=.004); mantelete('la',1,.262,.160,1.36,1.385,1.33,abre=.40,y0=1.512,off=.048,fora=.016,on=.005); gola9('la',1,1.475,1.645,.092,.158,.62,'la',2)
    cinta(1.005,.075,.044); cinta(.925,.040,.050,inc=.018); cinta(1.085,.030,.042); tira(1.17,.17,.80,.046,.034); tira(1.17,.17,2.34,.046,.034); joia(T3(1.255,0,.052),V(0,0,1),.018,PEI); joia(T3(1.40,.66,.075),nrm(V(.5,.4,.8)),.021,PEI); joia(T3(1.40,-.66,.075),nrm(V(-.5,.4,.8)),.021,PEI); fivela(0,1.005,.060,.036,.044); fivela(.30,.925,.062); joia(T3(1.005,0,.064),V(0,0,1),.013,pB)
    elo([T3(1.40,.66,.09)+(T3(1.40,-.66,.09)-T3(1.40,.66,.09))*t+V(0,-.05*np.sin(t*np.pi),.03*np.sin(t*np.pi)) for t in np.linspace(0,1,14)],PEI); [elo([T3(.95,s*a,.078)+V(0,-.075*np.sin((a-.25)/1.1*np.pi),.0) for a in np.linspace(.25,1.35,14)],QU,.0075) for s in (-1,1)]; bolsa(-1.2,.87,.075,(.056,.066,.034)); bolsa(1.3,.88,.068,(.044,.050,.026)); bracal(t0=.12)
    fios(q,couroCab(.085,1.775),lambda p:.048+.115*ss(1.655,1.78,p[1]),lambda p,l,n:(n*.30+V(l*(.55*ss(1.72,1.80,p[1])+.1),-.55*(1-ss(1.72,1.80,p[1])),-.75),V(l*.25+.5*np.sin(p[1]*190+l*90),-2.6,-.35+.35*np.sin(p[0]*170+p[1]*60))),.017,6,.0074,seed=5,solto=.022); fios(q,lambda p,n:p[1]>1.752 and p[2]>.045 and n[1]>.05,lambda p:.085,lambda p,l,n:(n*.45+V(.55,.35,.45),V(.9,-3.0,.15)),.018,6,.0070,seed=8,solto=.03)
elif W9==2: # tempestade: mulher de roxo, corpete com ouro
    q=FEM['fem2']; poe('fem2',0,corta(q,q['v'][:,1]>1.468)); poe('pele',0,corta(C,(ybr>1.245)&(ybr<1.55)&~ehMao&~ehAnte)); luva(); poe('pele',0,corta(C,(ybr>.42)&(ybr<1.0)&~ehMao&~ehBraco&~ehAnte)); base_calca(8) if False else pano('la',8,(ybr<1.0)&(ybr>.80)&~ehMao&~ehAnte,.006,1.6); bota(.50,'couro',8); pano('couro',8,np.isin(dom,('L_Calf','R_Calf','L_Thigh','R_Thigh'))&(ybr>.44)&(ybr<.665),.012,2.6)
    for S in 'LR':
        ca,fo,th=PO[S+'_Calf'],PO[S+'_Foot'],PO[S+'_Thigh']; ld=np.sign(ca[0]); e,x,z=quadro(ca,fo,V(ld*.12,0,1)); lc=np.linalg.norm(fo-ca); EIXO_=(ca+fo)/2; pec('couro',8,lambda a,b:(lambda an,t:ca+e*lc*t+(x*np.cos(an)+z*np.sin(an))*(raioCorpo(ca,e,x,z,t*lc,an)+.020+.010*np.exp(-(an/.3)**2)))((a-.5)*2.4*(1-.35*b),.10+.66*b),12,10,fx((S+'_Calf',1.)),.25,.25,'lbt'); EIXO_=ca-V(0,0,.05); pec('couro',8,lambda a,b:ca+e*(b-.62)*.24+x*np.cos((a-.5)*2.7)*(.058+.030*np.sin(b*np.pi))+z*np.sin((a-.5)*2.7)*(.062+.012*np.sin(b*np.pi)),12,8,fx((S+'_Calf',.6),(S+'_Thigh',.4)),.25,.25,'lbt'); joia(ca+x*.090,x,.010,fx((S+'_Calf',.6),(S+'_Thigh',.4)))
        e3,x3,z3=quadro(th,ca,V(0,0,1)); lt=np.linalg.norm(ca-th); EIXO_=(th+ca)/2; pec('ouro',4,lambda a,b:th+e3*lt*(.595+.03*b)+(x3*np.cos(a*6.2832)+z3*np.sin(a*6.2832))*(raioCorpo(th,e3,x3,z3,.61*lt,a*6.2832,.2)+.016),20,1,fx((S+'_Thigh',1.)),.2,.2,'',.003,True)
    pano('la',1,(ybr>.93)&(ybr<1.20)&~ehMao&~ehBraco&~ehAnte,.007,2.4); top=lambda an:1.334-.045*np.exp(-(an/.26)**2)+.018*np.exp(-((abs(an)-.55)/.30)**2)+.075*ss(1.5,2.6,abs(an)); EIXO_=V(0,1.15,0); pec('la',1,lambda a,b:(lambda an:T3(top(an)+(.965-top(an))*b,an,.017+.004*np.exp(-(b/.05)**2)))(a*6.2832-np.pi),60,18,pB,bd='t',fecha=True); frente('p2',1,.13,.075,1.235,.965,.024,'l',uv=True); [frente('la',2,.045,.030,1.27,.97,.023,'l',an0=s*.95,nu=4) for s in (-1,1)]
    pano('la',1,(ehBraco|ehAnte)&~ehMao&(np.abs(CV[:,0])>.20)&(ybr<1.44),.010,2.4); mantelete('la',1,.320,.176,1.335,1.265,1.24,abre=1.22,y0=1.480,r0=.150,on=.010,ep=2.0); mantelete('la',2,.262,.160,1.40,1.375,1.34,abre=1.34,y0=1.492,r0=.135,off=.012,fora=.012,on=.004,ep=2.0)
    cinta(1.000,.052,.026); cinta(.945,.034,.034,inc=.020); joia(T3(1.0,0,.040),V(0,0,1),.026,pB); joia(T3(1.215,0,.026),V(0,0,1),.013,PEI); joia(T3(1.36,1.0,.055),nrm(V(.7,.4,.6)),.016,PEI); joia(T3(1.36,-1.0,.055),nrm(V(-.7,.4,.6)),.016,PEI); fivela(.60,1.0,.036,.020,.028); fivela(-.60,1.0,.036,.020,.028)
    [elo([T3(.96,s*a,.050)+V(0,-d*np.sin((a-.12)/1.3*np.pi),.0) for a in np.linspace(.12,1.42,16)],QU,.0068,.0019) for s in (-1,1) for d in (.05,.10)]
    anel('la',2,lambda a,t:(lambda fr:V(np.sin(a)*.0505,1.497-.018*fr+.026*(t-.5),-.004+np.cos(a)*.050+.006*fr))(np.exp(-(a/.7)**2)),28,2,lambda v:fixo(len(v),('Neck',.8),('Spine2',.2)),1,.2); [toro(V(0,1.500+d,.004),V(0,1,-.10),.0525,.0022,fx(('Neck',.8),('Spine2',.2)),nu=28) for d in (-.012,.014)]; joia(V(0,1.468,.062),V(0,.15,1),.010,fx(('Neck',.5),('Spine2',.5)))
    for s in (-1,1): c=V(s*.076,1.645,.012); toro(c,V(s,0,.2),.007,.0018,CAB_,nu=12); tubo([c-V(0,.008,0),c-V(0,.024,0)],.0012,CAB_); joia(c-V(-s*.004,.032,0),V(s,0,.3),.0055,CAB_)
    bracal('couro',3,.60,.96); hv=q['v']; print('cabeca',hv.min(0),hv.max(0)); fios(q,lambda p,n:p[1]>1.60 and n@(p-V(0,1.70,0))>0 and not(p[2]>.055 and p[1]<1.745) and not(p[2]>.01 and p[1]<1.69),lambda p:(p[1]-1.31)*1.0+.07*ss(1.70,1.80,p[1]),lambda p,l,n:(n*.22+V(l*(.62*ss(1.70,1.79,p[1])+.30*ss(.0,.10,p[2])),.08*ss(1.70,1.79,p[1])-.8*(1-ss(1.70,1.79,p[1])),-.75*(.35+ss(.0,.10,p[2]))),V(l*.35,-7.,-.25)),.030,12,.0068,seed=4,solto=.058)
else: # luz: capuz e manto brancos, ouro em tudo
    q=cabeca('a'); pescoco(); luva('couro',8); base_calca(6); bota9(.40); tronco('la',1,.020,1.47,manga=1,am=.010,esc=2.4); capuz9('la',1,'a',.004); pano('la',2,(ybr>1.36)&(ybr<1.515)&~ehMao&~ehBraco&~ehAnte,.013,2.); frente('p3',6,.20,.22,1.45,.99,.030,'',uv=True); [frente('la',1,.075,.080,1.46,.97,.036,'l',an0=s*.80,nu=5) for s in (-1,1)]
    mantelete('la',1,.350,.210,1.215,1.25,1.19,abre=.22,on=.011); mantelete('la',6,.288,.172,1.335,1.37,1.32,abre=.24,y0=1.512,off=.016,fora=.016,on=.005)
    cinta(1.000,.100,.046); cinta(1.002,.040,.054,'couro',8); cinta(.925,.036,.052,inc=.020); joia(T3(1.0,0,.066),V(0,0,1),.026,pB); fivela(.45,1.0,.062,.026,.040); fivela(-.45,1.0,.062,.026,.040); joia(T3(1.36,0,.075),V(0,.3,1),.018,PEI); [joia(T3(1.35,s*.75,.080),nrm(V(s*.6,.35,.75)),.014,PEI) for s in (-1,1)]; bolsa(-1.2,.88,.070,(.046,.054,.028)); bolsa(1.2,.86,.074,(.056,.064,.034))
    elo([T3(.95,a,.078)+V(0,-.06*np.sin((a+1.2)/2.4*np.pi),0) for a in np.linspace(-1.2,1.2,20)],QU,.0072); bracal()
# ===== junta tudo =====
V_=[];N_=[];U_=[];J_=[];W_=[];F_=[];C_=[];E_=[];o=0
for k,q in sorted(partes.items(),key=lambda t:int(t[0].split(':')[0])==I['cabelo']):
    l,s=map(int,k.split(':')); v,n_,u,j,w=[np.concatenate(a) for a in q[:5]]; V_.append(v);N_.append(n_);U_.append(u);J_.append(j);W_.append(w);F_.append(np.concatenate(q[5])+o);C_.append(np.tile([l,s],(len(v),1)));E_.append(np.concatenate(EB[k]));o+=len(v)
v,n_,u,j,w,f,c,e=[np.concatenate(a) for a in (V_,N_,U_,J_,W_,F_,C_,E_)]; T1=cKDTree(v); q=v+n_*.040; d,i=T1.query(q,k=14,distance_upper_bound=.055); d=np.where(np.isfinite(d),d,.055); ao=np.clip(d.mean(1)/.050,0,1); ao=np.clip(.22+.88*ao,0,1); cb=np.isin(c[:,0],(0,1,2,3,4)); ao[cb]=np.maximum(ao[cb],.62); cl=c[:,0]==I['cabelo']; ao[cl]=np.maximum(ao[cl],.6); jo=c[:,1]==7; ao[jo]=1
w8=np.round(w*255).astype(int); w8[np.arange(len(w8)),w8.argmax(1)]+=255-w8.sum(1); assert len(v)<65536,len(v)
np.savez(f'/tmp/mago{W9}.npz',p=v.astype('<f4').ravel(),n=np.round(np.clip(n_,-1,1)*127).astype('i1').ravel(),u=u.astype('<f4').ravel(),j=j.astype(np.uint8).ravel(),w=w8.astype(np.uint8).ravel(),c=np.concatenate([c,np.round(ao*255).astype(int)[:,None],0*c[:,:1]],1).astype(np.uint8).ravel(),e=np.round(e).astype(np.uint8).ravel(),i=f.astype('<u2').ravel())
