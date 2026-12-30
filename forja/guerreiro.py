# armadura, cabelo, barba e gola moldados sobre o corpo escaneado do Kemet
import numpy as np, json, struct
from scipy.spatial import cKDTree
from PIL import Image
from scipy import ndimage as ndi
rng=np.random.default_rng(3); V=lambda *a:np.array(a,float); nrm=lambda a:a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9); ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
raw=open('../kemet/m/homem.glb','rb').read(); n=struct.unpack('<I',raw[12:16])[0]; J=json.loads(raw[20:20+n]); BIN=raw[28+n:]
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def ac(i):
    a=J['accessors'][i]; b=J['bufferViews'][a['bufferView']]; t=CT[a['componentType']]; c=NC[a['type']]; o=b.get('byteOffset',0)+a.get('byteOffset',0); st=b.get('byteStride',0) or t().itemsize*c
    r=np.ndarray((a['count'],c),t,BIN,o,(st,t().itemsize)).astype(float)
    if a.get('normalized'): r/=np.iinfo(t).max
    return r
M={}
for x in J['nodes']:
    if 'mesh' in x: p=J['meshes'][x['mesh']]['primitives'][0]; A=p['attributes']; M[x['name']]=dict(v=ac(A['POSITION']),n=ac(A['NORMAL']),u=ac(A['TEXCOORD_0']),j=ac(A['JOINTS_0']).astype(int),w=ac(A['WEIGHTS_0']),f=ac(p['indices']).astype(int).reshape(-1,3))
SK=J['skins'][0]; OS=[J['nodes'][i]['name'] for i in SK['joints']]; IO={o:i for i,o in enumerate(OS)}; IB=ac(SK['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1); PO={o:np.linalg.inv(IB[i])[:3,3] for o,i in IO.items()}
for o in ('Pelvis','Spine2','Neck','Head','L_Clavicle','L_UpperArm','L_Forearm','L_Hand','L_Thigh','L_Calf','L_Foot'): print(o,np.round(PO[o],3))
C=M['corpo']; dom=np.array(OS)[C['j'][np.arange(len(C['v'])),C['w'].argmax(1)]]; TC=cKDTree(C['v'])
partes={}
def junta(nome,v,n,u,j,w,f):
    q=partes.setdefault(nome,[[],[],[],[],[],[],0]); 
    for k,a in enumerate((v,n,u,j,w)): q[k].append(np.asarray(a,float))
    q[5].append(np.asarray(f)+q[6]); q[6]+=len(v)
def normais(v,f): 
    n=np.zeros_like(v); c=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); [np.add.at(n,f[:,k],c) for k in range(3)]
    # solda pontos iguais (emendas)
    k=np.round(v*1e4).astype(np.int64); _,i=np.unique(k,axis=0,return_inverse=True); i=i.ravel(); s=np.zeros((i.max()+1,3)); np.add.at(s,i,n); return nrm(s[i])
def pesoCorpo(p,k=4):
    d,i=TC.query(p,k=k); W=np.zeros((len(p),len(OS))); g=1/(d+1e-3)**2
    for a in range(k):
        for b in range(4): np.add.at(W,(np.arange(len(p)),C['j'][i[:,a],b]),C['w'][i[:,a],b]*g[:,a])
    o=np.argsort(-W,1)[:,:4]; w=np.take_along_axis(W,o,1); return o,w/w.sum(1,keepdims=True)
def fixo(n_,*ps): j=np.zeros((n_,4),int); w=np.zeros((n_,4)); [(j.__setitem__((slice(None),i),IO[o]),w.__setitem__((slice(None),i),p)) for i,(o,p) in enumerate(ps)]; return j,w
# --- roupa de baixo: pano grosso colado no corpo (calca e mangas)
def casca(nome,cond,d,esc=2.):
    fa=C['f'][np.all(cond[C['f']],1)]; us,inv=np.unique(fa,return_inverse=True); f=inv.reshape(-1,3); v=C['v'][us]; k=np.round(v*1e4).astype(np.int64); n_=normais(C['v'],C['f'])[us]; dd=d(v) if callable(d) else d; p=v+n_*np.reshape(dd,(-1,1)); ang=np.arctan2(v[:,0]-np.sign(v[:,0])*.1,v[:,2]); u=np.stack([v[:,0]*1.0+v[:,2]*.8,v[:,1]],1)*esc*2; junta(nome,p,normais(p,f),u,C['j'][us],C['w'][us],f)
y=C['v'][:,1]; braco=np.char.find(dom,'Arm')>=0; braco|=np.char.find(dom,'Forearm')>=0
mao=(np.char.find(dom,'Hand')>=0)|(np.char.find(dom,'Finger')>=0); casca('pano',(y<1.0)&(~mao),lambda v:.010+.006*np.sin(v[:,1]*38+v[:,0]*9)*ss(.15,.4,v[:,1])); casca('pano',(~mao)&(y>.95)&(y<1.47),lambda v:.009+.004*np.sin(v[:,1]*46+v[:,2]*20)); casca('couro',mao,.0035,3.)
# --- chapas: folha curva parametrica com espessura e borda virada
def folha(nome,fn,nu,nv,jw,eu=1.,ev=1.,esp=.004,borda=.0025,fecha=False):
    uu,vv=np.meshgrid(np.linspace(0,1,nu+1),np.linspace(0,1,nv+1)); P=np.array([fn(a,b) for a,b in zip(uu.ravel(),vv.ravel())]); g=P.reshape(nv+1,nu+1,3); du=np.gradient(g,axis=1); dv=np.gradient(g,axis=0); 
    if fecha: du[:,0]=du[:,-1]=(g[:,1]-g[:,-2])/2
    n_=nrm(np.cross(du,dv)); c=P.mean(0); 
    if (n_.reshape(-1,3)*(P-EIXO_)).sum()<0: n_=-n_
    e=np.minimum(np.minimum(uu,1-uu)*nu if not fecha else 9,np.minimum(vv,1-vv)*nv); rol=np.where(e<.5,borda,0.)[...,None]; out=g+n_*(esp+rol); f=[]; L=nu+1
    for b in range(nv):
        for a in range(nu): i=b*L+a; f+= [(i,i+1,i+L),(i+1,i+L+1,i+L)]
    f=np.array(f); t=np.cross(out.reshape(-1,3)[f[:,1]]-out.reshape(-1,3)[f[:,0]],out.reshape(-1,3)[f[:,2]]-out.reshape(-1,3)[f[:,0]]); 
    if (t*n_.reshape(-1,3)[f[:,0]]).sum()<0: f=f[:,::-1]
    p=out.reshape(-1,3); nn=n_.reshape(-1,3); uv=np.stack([uu.ravel()*eu,vv.ravel()*ev],1); j,w=jw(P); junta(nome,p,nn,uv,j,w,f)
    # aba da borda para dar espessura
    lp=[k for k in range(nu+1)]+[b*L+nu for b in range(1,nv+1)]+[nv*L+a for a in range(nu-1,-1,-1)]+[b*L for b in range(nv-1,-1,-1)] if not fecha else None
    aneis=[lp] if lp else [list(range(L)),[nv*L+a for a in range(L)]]
    gi=(g-n_*.004).reshape(-1,3)
    for r in aneis:
        q=np.r_[p[r],gi[r]]; m=len(r); ff=[(i,i+1,i+m) for i in range(m-1)]+[(i+1,i+m+1,i+m) for i in range(m-1)]; ff=np.array(ff); cn=nrm(p[r]-P.mean(0)); junta(nome,np.r_[q,q],np.r_[cn,cn,cn,cn],np.r_[uv[r],uv[r],uv[r],uv[r]],np.r_[j[r],j[r],j[r],j[r]],np.r_[w[r],w[r],w[r],w[r]],np.r_[ff,ff[:,::-1]+2*m])
def quadro(a,b,cima): e=nrm(b-a); x=nrm(cima-e*(cima@e)); return e,x,np.cross(e,x)
def raioCorpo(o,e,x,z,t,an,mx=.16): # distancia do osso ate a pele naquela direcao
    d=x*np.cos(an)+z*np.sin(an); q=o+e*t; rel=C['v']-q; al=rel@e; m=np.abs(al)<.03; r=rel[m]-np.outer(al[m],e); l=np.linalg.norm(r,axis=1); c=(r@d)/np.maximum(l,1e-6); s=(c>.80)&(l<mx); return np.median(l[s]) if s.sum()>1 else .05
for s,S in ((1,'L'),(-1,'R')):
    if PO['L_UpperArm'][0]<0: s=-s
    ua,fa,ha,cl=[PO[S+'_'+k] for k in ('UpperArm','Forearm','Hand','Clavicle')]; th,ca,fo=[PO[S+'_'+k] for k in ('Thigh','Calf','Foot')]; lado=np.sign(ua[0])
    e,x,z=quadro(ua,fa,V(lado*.55,1,0)); EIXO_=ua
    # ombreira: domo e tres laminas que se cobrem
    for k,(t0,t1,r0,r1,ab,mi) in enumerate(((-.050,.055,.050,.108,2.05,.55),(.030,.100,.096,.104,1.90,.8),(.075,.145,.092,.098,1.75,1.),(.120,.185,.086,.091,1.6,1.))):
        def fn(a,b,t0=t0,t1=t1,r0=r0,r1=r1,ab=ab,k=k):
            an=(a-.5)*2*ab; t=t0+(t1-t0)*b; r=(r0+(r1-r0)*(np.sin(b*np.pi/2) if k==0 else b)) *(1+.05*np.cos(an*2)); q=.020*(1-np.cos(an)*.6)*(k==0); return ua+e*(t+ .014*np.abs(np.sin(an*.5))**2*(k>0))+x*(np.cos(an)*r*1.05+.006)+z*np.sin(an)*(r*1.0)-V(0,q,0)
        folha('aco',fn,16,6 if k==0 else 4,lambda P,mi=mi:fixo(len(P),(S+'_UpperArm',mi),(S+'_Clavicle',1-mi)),.9,.35)
    # rebites
    # cotoveleira
    e2,x2,z2=quadro(fa,ha,V(0,.2,-1)); EIXO_=fa
    folha('aco',lambda a,b:fa+(-e*(.5-b)*.0+e2*(b-.5)*.11)+x2*np.cos((a-.5)*3.0)*(.050+.022*np.sin(b*np.pi))+z2*np.sin((a-.5)*3.0)*(.054+.012*np.sin(b*np.pi)),12,6,lambda P:fixo(len(P),(S+'_Forearm',.6),(S+'_UpperArm',.4)),.4,.3)
    # bracadeira: aco por cima, couro em volta, tres tiras
    lf=np.linalg.norm(ha-fa); rr=lambda t,an:raioCorpo(fa,e2,x2,z2,t*lf,an)
    tab=np.array([[rr(t,an) for an in np.linspace(-np.pi,np.pi,13)] for t in np.linspace(.2,.98,9)]); tab=ndi.gaussian_filter(tab,(1,1),mode=('nearest','wrap')); 
    def R(t,an): a=(t-.2)/.78*8; b=((an+np.pi)%(2*np.pi))/(2*np.pi)*12; return ndi.map_coordinates(tab,[[np.clip(a,0,8)],[b]],order=1)[0]
    EIXO_=(fa+ha)/2
    folha('couro',lambda a,b:fa+e2*lf*(.22+.72*b)+x2*np.cos(a*2*np.pi)*(R(.22+.72*b,a*2*np.pi)+.013)+z2*np.sin(a*2*np.pi)*(R(.22+.72*b,a*2*np.pi)+.013),16,8,lambda P:pesoFix(P,S+'_Forearm',S+'_Hand',fa,ha),.7,.5,fecha=True) if False else None
    pf=lambda P:fixo(len(P),(S+'_Forearm',1.))
    folha('couro',lambda a,b:fa+e2*lf*(.22+.72*b)+x2*np.cos(a*2*np.pi)*(R(.22+.72*b,a*2*np.pi)+.012)+z2*np.sin(a*2*np.pi)*(R(.22+.72*b,a*2*np.pi)+.012),16,8,pf,.7,.5,fecha=True)
    for t0,t1,ex in ((.24,.52,.021),(.46,.72,.018),(.66,.93,.019)): folha('aco',lambda a,b,t0=t0,t1=t1,ex=ex:(lambda an,t:fa+e2*lf*t+x2*np.cos(an)*(R(t,an)+ex+.004*(1-b))+z2*np.sin(an)*(R(t,an)+ex+.004*(1-b)))((a-.5)*3.5,t0+(t1-t0)*b),12,4,pf,.5,.2)
    # coxote, joelheira e greva
    e3,x3,z3=quadro(th,ca,V(lado*.25,0,1)); lt=np.linalg.norm(ca-th); rc=lambda t,an:raioCorpo(th,e3,x3,z3,t*lt,an,.2); EIXO_=(th+ca)/2; T9=np.array([[rc(t,an) for an in np.linspace(-2,2,9)] for t in np.linspace(.35,.95,6)]); T9=ndi.gaussian_filter(T9,1,mode='nearest'); RT=lambda t,an:ndi.map_coordinates(T9,[[np.clip((t-.35)/.6*5,0,5)],[np.clip((an+2)/4*8,0,8)]],order=1)[0]
    for t0,t1 in ((.36,.60),(.56,.84)): folha('aco',lambda a,b,t0=t0,t1=t1:(lambda an,t:th+e3*lt*t+x3*np.cos(an)*(RT(t,an)+.024-.004*b)+z3*np.sin(an)*(RT(t,an)+.024-.004*b))((a-.5)*3.0,t0+(t1-t0)*b),14,5,lambda P:fixo(len(P),(S+'_Thigh',1.)),.6,.3)
    EIXO_=ca; e4,x4,z4=quadro(ca,fo,V(lado*.12,0,1)); lc=np.linalg.norm(fo-ca)
    folha('aco',lambda a,b:ca+e4*(b-.5)*.17+x4*np.cos((a-.5)*2.9)*(.062+.026*np.sin(b*np.pi))+z4*np.sin((a-.5)*2.9)*(.066+.014*np.sin(b*np.pi)),14,8,lambda P:fixo(len(P),(S+'_Calf',.6),(S+'_Thigh',.4)),.5,.35)
    G9=np.array([[raioCorpo(ca,e4,x4,z4,t*lc,an) for an in np.linspace(-np.pi,np.pi,13)] for t in np.linspace(.12,.98,9)]); G9=ndi.gaussian_filter(G9,(1,1),mode=('nearest','wrap')); RG=lambda t,an:ndi.map_coordinates(G9,[[np.clip((t-.12)/.86*8,0,8)],[((an+np.pi)%(2*np.pi))/(2*np.pi)*12]],order=1)[0]; pc=lambda P:fixo(len(P),(S+'_Calf',1.)); EIXO_=(ca+fo)/2
    folha('couro',lambda a,b:(lambda an,t:ca+e4*lc*t+x4*np.cos(an)*(RG(t,an)+.018)+z4*np.sin(an)*(RG(t,an)+.018))(a*2*np.pi,.18+.80*b),16,8,pc,.8,.9,fecha=True)
    folha('aco',lambda a,b:(lambda an,t:ca+e4*lc*t+x4*np.cos(an)*(RG(t,an)+.027+.006*np.exp(-(an/.25)**2))+z4*np.sin(an)*(RG(t,an)+.027))((a-.5)*3.2,.20+.70*b),14,9,pc,.6,.8)
    for t in (.36,.62): folha('ferro',lambda a,b,t=t:(lambda an,q:ca+e4*lc*q+x4*np.cos(an)*(RG(q,an)+.034)+z4*np.sin(an)*(RG(q,an)+.034))(a*2*np.pi,t+.045*b),16,1,pc,1,.1,fecha=True)
    # bota
    pe=(np.isin(dom,(S+'_Foot',S+'_Toe0')))|((dom==S+'_Calf')&(y<.12)); FV=C['v'][pe]; zz=np.linspace(-.085,.150,14); sec=[]
    for z9 in zz:
        m=(np.abs(FV[:,2]-z9)<.022); q=FV[m]; sec.append((q[:,0].min(),q[:,0].max(),q[:,1].max()))
    sec=ndi.gaussian_filter1d(np.array(sec),1.,axis=0); EIXO_=V(fo[0],.05,.03)
    def bota(a,b,S=S):
        t=b*13; g=lambda k:np.interp(np.clip(t,0,13),np.arange(14),sec[:,k]); pon=np.sqrt(max(0,1-max(0,(b-.72)/.28)**2.4)) if b>.72 else (np.sqrt(max(0,1-((.12-b)/.12)**2.2)) if b<.12 else 1); cx=(g(0)+g(1))/2; w=((g(1)-g(0))/2+.013)*max(pon,.02); h=min(g(2),.150)+.014; h=h*(.55+.45*pon) if b>.72 else h; an=a*2*np.pi; c,s9=np.cos(an),np.sin(an); y9=(s9*.5+.5) ; X=np.sign(c)*abs(c)**(.75 if s9<0 else 1.); return V(cx+X*w*(1.06 if s9<0 else 1),-.004+(y9**.85)*h*1.0,-.098+b*.292)
    def pb(P,S=S): t=ss(.07,.12,P[:,2]); k=ss(.10,.17,P[:,1])*.5; j=np.tile([IO[S+'_Foot'],IO[S+'_Toe0'],IO[S+'_Calf'],0],(len(P),1)); return j,np.stack([(1-t)*(1-k),t*(1-k),k,0*t],1)
    folha('couro',bota,18,16,pb,.7,.9,.001,0,fecha=True)
    folha('sola',lambda a,b,f_=bota:(lambda p:V(p[0]+(p[0]-fo[0])*.05,-.006+.020*a,p[2]))(f_(.75,b)) ,1,2,pb) if False else None
# --- peitoral: couro grosso com placas de aco sobrepostas (frente e costas)
tr=np.isin(dom,('Pelvis','Spine','Spine1','Spine2','L_Clavicle','R_Clavicle','L_Thigh','R_Thigh'))
def raioT(yy,an): # torso, medido do eixo
    o=V(0,yy,.01); d=V(np.sin(an),0,np.cos(an)); r=C['v']-o; m=(np.abs(r[:,1])<.028)&tr; l=np.hypot(r[m][:,0],r[m][:,2]); c=(r[m]@d)/np.maximum(l,1e-6); s=c>.93; return np.percentile(l[s],70) if s.sum() else .15
YY=np.linspace(.90,1.46,15); AA=np.linspace(-np.pi,np.pi,25); TT=ndi.gaussian_filter(np.array([[raioT(q,a) for a in AA] for q in YY]),(1.2,1),mode=('nearest','wrap')); RTq=lambda q,an:ndi.map_coordinates(TT,[[np.clip((q-.90)/.56*14,0,14)],[((an+np.pi)%(2*np.pi))/(2*np.pi)*24]],order=1)[0]
pt=lambda P:pesoCorpo(P,6); EIXO_=V(0,1.2,.01); T3=lambda q,an,e:V(np.sin(an)*(RTq(q,an)+e),q,.01+np.cos(an)*(RTq(q,an)+e))
topo=lambda an:1.435-.085*np.exp(-(an/.55)**2)-.10*np.exp(-((abs(an)-1.57)/.42)**2)-.02*np.exp(-((abs(an)-3.14)/.6)**2)
folha('couro',lambda a,b:(lambda an:T3(.90+(topo(an)-.90)*b,an,.016))(a*2*np.pi-np.pi),32,14,pt,1.6,1.,fecha=True)
for c0 in (0,np.pi):
    folha('aco',lambda a,b,c0=c0:(lambda an:T3(1.165+(topo(an+c0)-.012-1.165)*b,an+c0,.027+.012*np.exp(-(an/.16)**2)*(c0==0)))((a-.5)*2.5),18,9,pt,.9,.7)
    for k in range(3): folha('aco',lambda a,b,c0=c0,k=k:(lambda an:T3(1.185-.066*k-.082*b+.012*np.exp(-(an/.3)**2)*0,an+c0,.030-.003*k+.006*b))((a-.5)*2.55),16,3,pt,.9,.2)
folha('couro',lambda a,b:T3(.925+.052*b,a*2*np.pi-np.pi,.036),32,2,pt,3.,.16,fecha=True)
folha('ferro',lambda a,b:T3(.927+.048*b,(a-.5)*.30,.044),4,2,pt,.2,.1)
# saia de tiras de couro com pontas de aco
for i in range(13):
    an=i/13*2*np.pi+.12; L=.27+.04*np.cos(an*3); EIXO_=V(0,.8,.01)
    fnS=lambda a,b,an=an,L=L:(lambda q:T3(.955-L*b,q,.0) if False else V(np.sin(q)*(RTq(.93,q)*1.0+.032+.050*b),.955-L*b,.01+np.cos(q)*(RTq(.93,q)+.032+.050*b)))(an+(a-.5)*.44*(1-.15*b))
    coxa='L_Thigh' if (np.sin(an)>0)==(PO['L_Thigh'][0]>0) else 'R_Thigh'
    def jw(P,cx=coxa): t=ss(.95,.70,P[:,1])*.75; j=np.tile([IO['Pelvis'],IO[cx],0,0],(len(P),1)); w=np.stack([1-t,t,0*t,0*t],1); return j,w
    folha('couro',fnS,2,5,jw,.3,.5,.003); folha('ferro',lambda a,b,f_=fnS:f_(a,.70+.32*b)+(f_(.5,.8)-V(0,f_(.5,.8)[1],0))*.02,2,2,jw,.2,.2,.004)
# bandoleira da aljava
EIXO_=V(0,1.2,.01)
folha('couro',lambda a,b:(lambda an:T3(1.20+.20*np.sin(an+.55)*lado_,an,.046)+V(0,(b-.5)*.045,0))(a*2*np.pi-np.pi),36,1,pt,3.2,.1,fecha=True) if False else None
# ---------- cabelo e barba: mechas em fita ----------
H=M['cabeca.a']; hv,hn=H['v'],nrm(H['n']); cb=V(0,1.70,.02); TH=cKDTree(hv)
print('cabeca',hv.min(0),hv.max(0))
def mecha(nome,p,d,L,wd,cai,seg,lat=None,cor=1.,afasta=.004,colide=True,col=None):
    pts=[p.copy()]; q=p.copy(); d=nrm(d); 
    for k in range(seg):
        d=nrm(d+cai*(1/seg)); q=q+d*L/seg; q0=q.copy()
        if colide:
            for tr_,nv,vv in ((TH,hn,hv),(TC,normC,C['v'])):
                di,i=tr_.query(q); s=(q-vv[i])@nv[i]; folga=afasta if tr_ is TH else .050
                if s<folga: q=q+nv[i]*(folga-s); d=nrm(d-nv[i]*min(0,d@nv[i])*.9)
        pts.append(q.copy())
    pts=np.array(pts); c=np.array([0,1.66,.01]); vs=[];ns=[];us=[]; v0=rng.integers(0,4)/4; dob=rng.normal(0,.25)
    for k,q in enumerate(pts):
        t=nrm(pts[min(k+1,seg)]-pts[max(k-1,0)]); o=nrm((q-c)*V(1,.35,1)); o=nrm(o-t*(o@t)); b=nrm(np.cross(t,o)); b=nrm(b+o*dob); wk=wd*(1-.45*(k/seg)**2)
        for s in (-1,0,1): vs.append(q+b*s*wk/2-o*abs(s)*wk*.16); ns.append(nrm(o+b*s*.55)); us.append((v0+(s+1)/2*.245+.002,1-k/seg))
    f=[]; 
    for k in range(seg):
        for a in (0,1): i=k*3+a; f+=[(i,i+1,i+3),(i+1,i+4,i+3)]
    vs=np.array(vs); yy=vs[:,1]; h=ss(1.44,1.58,yy); j=np.tile([IO['Head'],IO['Neck'],IO['Spine2'],0],(len(vs),1)); w=np.stack([h,(1-h)*.45,(1-h)*.55,0*h],1)
    if nome=='barba': w=np.tile([1.,0,0,0],(len(vs),1))
    junta(nome,vs,np.array(ns),np.array(us),j,w,np.array(f))
normC=normais(C['v'],C['f'])
# couro cabeludo: acima da testa e atras das orelhas
face=lambda p:(p[2]>.045)&(p[1]<1.745)
cand=[i for i in range(len(hv)) if hv[i,1]>1.60 and hn[i]@(hv[i]-cb)>0 and not (hv[i,2]>.075 and hv[i,1]<1.755) and not (hv[i,2]>.02 and hv[i,1]<1.70) and not(hv[i,1]<1.66 and hv[i,2]>-.02)]
cand=np.array(cand); pega=[]
for i in rng.permutation(cand):
    if all(np.linalg.norm(hv[i]-hv[k])>.0125 for k in pega): pega.append(i)
print('mechas',len(pega))
for i in pega:
    p=hv[i]+hn[i]*.001; lat=np.sign(p[0]) if abs(p[0])>.004 else rng.choice([-1,1]); alto=ss(1.70,1.80,p[1]); fr=ss(.0,.10,p[2])
    d=hn[i]*.16+V(lat*(.60*alto+.18*fr),.05*alto-.9*(1-alto),-1.0*(.35+fr)); L=(p[1]-1.36)*1.0+.10*alto+rng.uniform(-.05,.04); mecha('cabelo',p,d,L*1.08,rng.uniform(.030,.046),V(lat*.02,-7.5,-.35),11,afasta=.006+.013*rng.random())
bc=[i for i in range(len(hv)) if 1.535<hv[i,1]<1.655 and hv[i,2]>.035 and hn[i,2]>-.15 and hn[i,1]<.5]
boca=V(0,1.625,.135)
print('barba faixa',len(bc)); pega=[]
for i in rng.permutation(bc):
    q=hv[i]
    if abs(q[0])<.030 and 1.606<q[1]<1.634: continue
    if q[1]>1.632 and abs(q[0])<.055 and q[1]>1.648: continue
    if q[1]>1.628 and .030<abs(q[0])<.074: continue
    if q[1]>1.60 and .034<abs(q[0])<.058 and q[2]>.09: continue
    if all(np.linalg.norm(q-hv[k])>.0085 for k in pega): pega.append(i)
for i in pega:
    p=hv[i]+hn[i]*.0015; qx=ss(.05,.0,abs(p[0])); big=p[1]>1.630; L=(.028 if big and abs(p[0])<.05 else .036+.060*qx*ss(1.62,1.57,p[1])+.012)*rng.uniform(.8,1.2); mecha('barba',p,hn[i]*.55+V(np.sign(p[0])*.35*big,-1,.10),L,rng.uniform(.016,.024),V(-p[0]*2,-1.1,-.05),4,afasta=.0035)
print('barba',len(pega))
# textura dos fios: 4 colunas
W,Hh=512,512; im=np.zeros((Hh,W,4)); 
for c in range(4):
    for k in range(150):
        x0=rng.uniform(5,123); b=rng.uniform(.45,1.); a0,a1=rng.uniform(-9,9),rng.uniform(-8,8); fim=rng.uniform(.70,1.0) if abs(x0-64)<44 else rng.uniform(.45,.85); f0=rng.uniform(0,6); t=np.arange(int(Hh*fim))/Hh; xs=c*128+np.clip(x0+a0*t*t+a1*np.sin(t*4+f0)*.7,1,126); al=np.minimum(1,(fim-t)/.18); wd=rng.uniform(.7,1.5)
        for dx in (-1,0,1,2):
            xi=np.floor(xs).astype(int)+dx; w=np.clip(wd-np.abs(xi+.0-xs),0,1)*al; ok=(xi>=c*128)&(xi<(c+1)*128); r=np.arange(len(t))[ok]; xi=xi[ok]; w=w[ok]; old=im[r,xi,3]; im[r,xi,:3]=im[r,xi,:3]*(1-w[:,None])+b*w[:,None]; im[r,xi,3]=np.maximum(old,w)
cor=im[...,:1]*np.array([.36,.235,.15])*1.15; cor=np.where(im[...,3:]>.02,cor,np.array([.16,.10,.065])); Image.fromarray((np.clip(np.concatenate([cor,im[...,3:]],2),0,1)*255).astype(np.uint8)).save('../dragao/t/fios.webp',quality=88,exact=True)
# ---------- arquivo ----------
blob=b''; idx={}
for nome,q in partes.items():
    v,n_,u,j,w=[np.concatenate(a) for a in q[:5]]; f=np.concatenate(q[5]); w8=np.round(w*255).astype(int); w8[np.arange(len(w8)),w8.argmax(1)]+=255-w8.sum(1); d={}
    for k,a in (('p',v.astype('<f4')),('n',np.round(np.clip(n_,-1,1)*32767).astype('<i2')),('u',u.astype('<f4')),('j',j.astype(np.uint8)),('w',w8.astype(np.uint8)),('i',f.astype('<u2'))): blob+=b'\0'*(-len(blob)%4); d[k]=[len(blob),int(a.size),a.dtype.str[1:]]; blob+=a.tobytes()
    idx[nome]=d; print(nome,len(v),len(f))
hd=json.dumps({'partes':idx}).encode(); hd+=b' '*(-len(hd)%4); open('../dragao/m/guerreiro.bin','wb').write(np.uint32(len(hd)).tobytes()+hd+blob); print(len(blob)//1024,'KB')
