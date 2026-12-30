# espinhos, chifres, garras, dentes, membrana das asas, ossos espelhados e arquivo final
import numpy as np, json
from PIL import Image
from assa import *
rng=np.random.default_rng(11)
nrm=lambda a: a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
bi,bw=pesos(v,parte); kv=cKDTree(v)
def pesoEm(p,o=None):
    if o: return np.array([IO[o],0,0,0]),np.array([1.,0,0,0])
    j=kv.query(p)[1]; return bi[j],bw[j]
EV,EN,EU,EF,EI,EW,EC=[],[],[],[],[],[],[]; nE=0; ESPS=[]
def espinho(p,d,L,r,curva=V(0,0,0),lados=6,seg=4,o=None,cor=0.,chato=1.,esp=True,ref=None):
    """cone curvo que nasce em p, segue d e dobra para 'curva'"""
    global nE; p=np.array(p,float); d=nrm(np.array(d,float)); iw=pesoEm(p if ref is None else ref,o); up=V(0,0,1) if abs(d[2])<.9 else V(1,0,0); a=nrm(np.cross(up,d)); base=[]
    for lado in ((1,-1) if esp else (1,)):
        q=p.copy(); dd=d.copy(); vs=[]; ns=[]; us=[]
        for k in range(seg+1):
            t=k/seg; R=r*(1-t)**.80 if k<seg else 0.; e1=nrm(a-dd*(a@dd)); e2=np.cross(dd,e1)
            for i in range(lados+1):
                an=2*np.pi*i/lados; dir_=e1*np.cos(an)*chato+e2*np.sin(an); vs.append(q+dir_*R); ns.append(nrm(nrm(e1*np.cos(an)/chato+e2*np.sin(an))+dd*r/L)); us.append((i/lados,t))
            q=q+dd*L/seg; dd=nrm(dd+np.array(curva)/seg)
        vs=np.array(vs); ns=np.array(ns); fs=[]
        for k in range(seg):
            for i in range(lados):
                x=k*(lados+1)+i; y=x+lados+1; fs.append((x,x+1,y)); 
                if k<seg-1: fs.append((x+1,y+1,y))
        fs=np.array(fs)
        if lado<0: vs=vs*V(-1,1,1); ns=ns*V(-1,1,1); fs=fs[:,::-1]
        c=np.cross(vs[fs[:,1]]-vs[fs[:,0]],vs[fs[:,2]]-vs[fs[:,0]]); 
        if (c*ns[fs].sum(1)).sum()<0: fs=fs[:,::-1]
        EV.append(vs); EN.append(ns); EU.append(np.array(us)); EF.append(fs+nE); EI.append(np.tile([espI(j,lado) for j in iw[0]],(len(vs),1))); EW.append(np.tile(iw[1],(len(vs),1))); EC.append(np.full(len(vs),cor)); nE+=len(vs)
# ossos espelhados
NOME=[]; POS=[]; PP=[]
for o in OS:
    if B[o][0]!=0: NOME+= [o+'_d',o+'_e']; POS+=[B[o],B[o]*V(-1,1,1)]
    else: NOME.append(o); POS.append(B[o])
INO={n_:i for i,n_ in enumerate(NOME)}
def espI(j,lado): o=OS[j]; return INO[o] if o in INO else INO[o+('_d' if lado>0 else '_e')]
def pai(n_):
    o=n_[:-2] if n_ not in OS else n_; q=PAI[o]
    if q is None: return -1
    return INO[q] if q in INO else INO[q+n_[-2:]]
PP=[pai(n_) for n_ in NOME]
# ---- topo da superficie em volta do eixo
def sai(p0,d,h=.01):
    p=np.array(p0,float); d=nrm(np.array(d,float)); X=p+np.arange(0,2.2,h)[:,None]*d; F=C.pontos(QC,KB,X); k=np.nonzero(F>0)[0]; k=k[0] if len(k) else 0; q=X[k]; return q,C.grad(QC,q[None])[0]
def noS(s): i=min(np.searchsorted(ce,s,'right')-1,len(EIXO)-2); t=(s-ce[i])/(ce[i+1]-ce[i]); d=nrm(EIXO[i+1]-EIXO[i]); return EIXO[i]+t*(EIXO[i+1]-EIXO[i]),d
Ltot=ce[-1]; s=1.25; k=0
def comp(s): # tamanho da crista ao longo do corpo
    return np.interp(s,[1.0,2.2,4.2,5.6,8.0,10,13,17],[.40,.50,.42,.52,.40,.32,.20,.08])
while s<Ltot-.3:
    q,d=noS(s); up=V(0,1,0)-d*d[1]; p,nn_=sai(q,up); L=comp(s)*rng.uniform(.85,1.2); espinho(p-nn_*.05,nn_*.62+d*.85,L,L*.19+.02,d*.55+V(0,-.12,0),6,4,chato=.55,esp=False,cor=.1); s+=max(.11,L*.40); k+=1
for ang,fat,pas in ((20,.62,.55),(40,.50,.62),(62,.36,.8),(86,.26,1.1)):
    s=1.2+rng.random()*.2
    while s<Ltot-1.2:
        q,d=noS(s); up=nrm(V(0,1,0)-d*d[1]); la=np.cross(up,d); la*=np.sign(la[0]) or 1; a=np.radians(ang+rng.uniform(-8,8)); L=comp(s)*fat*rng.uniform(.65,1.3); s+=max(.10,L*pas*1.7)
        if ang>50 and rng.random()<.25: continue
        p,nn_=sai(q,up*np.cos(a)+la*np.sin(a)); 
        if p[0]<.05: continue
        espinho(p-nn_*.04,nn_*.60+d*.95,L,L*.20+.012,d*.5+nn_*-.15,4,3,chato=.7,cor=.2)
# ombros, coxas, cotovelos e braco da asa
pr=nrm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])); cen=v[f].mean(1); are=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1); nomeF=np.array([OS[j] for j in bi[f[:,0],0]]); usados=[]
for alvo,cond,qt,Lm in ((('d_om','t_co'),lambda c,n_:(n_[:,0]>.35)&(n_[:,1]>-.1)&(c[:,1]>1.5),46,.20),(('d_co','t_jo'),lambda c,n_:(n_[:,2]<.1)&(n_[:,0]>-.3),22,.13),(('a_om','a_co'),lambda c,n_:(n_[:,1]>.25)|(n_[:,2]>.7),44,.17)):
    m=np.isin(nomeF,alvo)&cond(cen,pr); i=np.nonzero(m)[0]; 
    for j in rng.choice(i,min(qt*4,len(i)),replace=False,p=are[i]/are[i].sum()):
        if any(np.linalg.norm(cen[j]-u)<.13 for u in usados) or qt<=0: continue
        qt-=1; usados.append(cen[j]); o=nomeF[j]; dr=(V(0,-.6,-1) if o[0]!='a' else nrm((B['a_co']-B['a_om'])if o=='a_om' else (B['a_pu']-B['a_co']))+V(0,0,.1)); L=Lm*rng.uniform(.6,1.45); espinho(cen[j]-pr[j]*.03,pr[j]*.62+nrm(dr)*.7,L,L*.21+.01,nrm(dr)*.4,4,3,cor=.2)
espinho(B['d_co']+V(.02,.1,-.20),V(.1,.35,-1),.42,.08,V(0,.5,0),6,4,o='d_co'); espinho(B['t_to']+V(0,.12,-.22),V(0,.3,-1),.34,.07,V(0,.5,0),6,4,o='t_to')
espinho(B['a_pu']+V(-.02,.03,.12),V(.05,.35,1),.62,.075,V(.1,-1.1,.0),7,6,o='a_pu',cor=.6); espinho(B['a_co']+V(-.05,.05,-.28),V(-.1,.1,-1),.36,.06,V(0,-.4,0),6,4,o='a_co')
for i in TIP: d=nrm(TIP[i]-B[f'f{i}b']); espinho(TIP[i]-d*.08,d,.30,.035,V(0,-.3,-.2),5,3,o=f'f{i}b',cor=.4)
# chifres e coroa
H=Hd; S=HS
def ch(p,d,L,r,cu,seg=6,lad=8,cor=.3,o='cabeca'): espinho(H(*p),d,L*S,r*S,cu,lad,seg,o=o,cor=cor)
ch((.20,4.27,4.55),(.38,.50,-1),1.05,.105,(.10,.75,.1),9,9); ch((.29,4.12,4.48),(.75,.18,-1),.72,.078,(-.3,.55,0),7,8); ch((.30,3.93,4.46),(.85,-.12,-1),.50,.062,(-.35,.35,0),6,7); ch((.25,3.76,4.52),(.75,-.45,-.9),.36,.05,(-.2,.3,-.3),5,6)
ch((.09,4.33,4.60),(.12,.75,-1),.66,.062,(0,.2,-.35),6,7); ch((.0,4.34,4.80),(0,.9,-1),.44,.05,(0,0,-.4),5,6)
for z,L in ((4.86,.24),(5.0,.20),(5.12,.15)): ch((.255-.28*(z-4.86),4.30-.22*(z-4.86),z),(.40,.8,-.75),L,.036,(0,0,-.3),3,5)
for z,L in ((4.98,.20),(5.14,.17),(5.29,.14),(5.43,.12),(5.55,.10)): espinho(H(.0,4.30-.20*(z-4.98),z),(0,1,-.75),L*S*1.15,.042*S,(0,0,-.3),6,3,o='cabeca',esp=False,chato=.6,cor=.3)
for y,z,L in ((4.02,4.58,.30),(3.92,4.66,.26),(4.10,4.66,.24),(3.86,4.80,.17)): ch((.40,y,z),(1,.0,-1),L,.040,(-.2,.1,-.3),4,6)
for z,L in ((4.75,.26),(4.95,.21),(5.15,.17),(5.32,.13)): q=C.J(.20-.10*(z-4.75),3.66,z); ch(tuple(q),(.7,-.5,-.65),L,.036,(0,.1,-.3),3,5,o='mand')
for z,L in ((4.85,.20),(5.05,.18),(5.25,.16),(5.42,.14)): q=C.J(.0,3.585,z); espinho(H(*q),(0,-1,-.6),L*S,.036*S,(0,0,-.4),5,3,o='mand',esp=False,cor=.3)
# dentes
for i in range(11):
    z=5.62-.074*i; x=np.interp(z,[4.8,5.3,5.62],[.275,.235,.125]); y=np.interp(z,[4.8,5.62],[3.855,3.80]); L=(.17 if i in(1,2) else .13 if i==4 else .085)*(1+.3*rng.random()); ch((x,y+.03,z),(.10,-1,.12),L,.026 if L>.1 else .02,(-.1,0,-.35),3,5,cor=1)
for i in range(10):
    z=5.50-.072*i; x=np.interp(z,[4.8,5.2,5.5],[.225,.185,.125]); q=C.J(x,3.845-.02*(i<2),z); L=(.15 if i in(0,1) else .12 if i==4 else .08)*(1+.3*rng.random()); ch(tuple(q),(.14,1,.32),L,.024 if L>.1 else .019,(-.1,0,-.35),3,5,cor=1,o='mand')
for o,p,d,r in C.UNHA: espinho(p-d*.05+V(0,.02,0),d+V(0,.22,0),.30 if r>.1 else .22,r*.80,V(0,-1.0,0),7,5,o=o,cor=.75)
# lingua
def tubo(pts,rs,o,lad=8):
    global nE; pts=np.array(pts); vs=[];ns=[];us=[]
    for k,p in enumerate(pts):
        d=nrm(pts[min(k+1,len(pts)-1)]-pts[max(k-1,0)]); a=V(1,0,0); b=nrm(np.cross(d,a))
        for i in range(lad+1): an=2*np.pi*i/lad; q=a*np.cos(an)*1.0+b*np.sin(an)*.42; vs.append(p+q*rs[k]); ns.append(nrm(q)); us.append((i/lad,k/len(pts)))
    fs=[(k*(lad+1)+i+x,k*(lad+1)+i+y,k*(lad+1)+i+z) for k in range(len(pts)-1) for i in range(lad) for x,y,z in ((0,1,lad+1),(1,lad+2,lad+1))]; vs=np.array(vs);ns=np.array(ns);fs=np.array(fs); c=np.cross(vs[fs[:,1]]-vs[fs[:,0]],vs[fs[:,2]]-vs[fs[:,0]]); fs=fs if (c*ns[fs].sum(1)).sum()>0 else fs[:,::-1]
    EV.append(vs);EN.append(ns);EU.append(np.array(us));EF.append(fs+nE);EI.append(np.tile([INO[o],0,0,0],(len(vs),1)));EW.append(np.tile([1.,0,0,0],(len(vs),1)));EC.append(np.full(len(vs),2.));nE+=len(vs)
tubo([H(*C.J(0,3.86+.03*np.sin(t*3),4.85+.62*t)) for t in np.linspace(0,1,7)],np.array([.10,.11,.11,.10,.085,.06,.012])*S,'ling')
EV,EN,EU,EF,EI,EW,EC=[np.concatenate(a) for a in (EV,EN,EU,EF,EI,EW,EC)]; print('espinhos',len(EV),len(EF))
# ---------- corpo espelhado ----------
def espelha(v,n,u,f,i,w,solda=True):
    v2=v*V(-1,1,1); n2=n*V(-1,1,1); i1=np.vectorize(lambda j:espI(j,1))(i); i2=np.vectorize(lambda j:espI(j,-1))(i); return np.r_[v,v2],np.r_[n,n2],np.r_[u,u],np.r_[f,f[:,::-1]+len(v)],np.r_[i1,i2],np.r_[w,w]
cv=espelha(v,n,uv,f,bi,bw); print('corpo',len(cv[0]),len(cv[3]))
# ---------- membrana ----------
def fin(i,t): # dedo i, 0..1
    a,b_,c_=B[f'f{i}a'],B[f'f{i}b'],TIP[i]; l1=np.linalg.norm(b_-a); l2=np.linalg.norm(c_-b_); x=t*(l1+l2); k=ss(l1-.35,l1+.35,x); p=a+(b_-a)*(x/l1) if x<l1 else b_+(c_-b_)*((x-l1)/l2); return p,{f'f{i}a':1-k,f'f{i}b':k}
def flanco(t): # punho -> cotovelo -> ombro -> costela -> quadril
    pt=[B['a_pu'],V(2.05,3.45,-.50),V(.62,3.0,.0),V(.66,2.75,-.95),V(.56,2.62,-2.0)]; w=[{'a_pu':.5,'a_co':.5},{'a_co':.5,'a_om':.5},{'a_om':.3,'peito':.35,'col2':.35},{'col1':1.},{'quadril':1.}]; x=t*4; i=min(3,int(x)); k=x-i; o={}
    for q,m in ((w[i],1-k),(w[i+1],k)):
        for a,b_ in q.items(): o[a]=o.get(a,0)+b_*m
    return pt[i]*(1-k)+pt[i+1]*k,o
MV,MI,MW,MF,ME=[],[],[],[],[]; nM=0
def painel(fa,fb,NS,NT,rec,arq):
    global nM; base=nM
    for a in range(NT+1):
        for b_ in range(NS+1):
            s_=b_/NS; tm=1-rec*np.sin(np.pi*s_)**.8*(1); t=(a/NT)*tm; p,wa=fa(min(t,1)); q,wb=fb(min(t,1)); k=s_*s_*(3-2*s_)*.5+s_*.5; x=p*(1-s_)+q*s_; x=x+V(0,-arq*np.sin(np.pi*s_)*(a/NT)**.7,0); o={}
            for w_,m in ((wa,1-k),(wb,k)):
                for c_,z in w_.items(): o[c_]=o.get(c_,0)+z*m
            it=sorted(o.items(),key=lambda e:-e[1])[:4]; it+=[('quadril',0)]*(4-len(it)); w=np.array([e[1] for e in it]); MV.append(x); MI.append([IO[e[0]] for e in it]); MW.append(w/w.sum()); ME.append((s_,a/NT)); nM+=1
    L=NS+1
    for a in range(NT):
        for b_ in range(NS): i=base+a*L+b_; MF.extend([(i,i+1,i+L),(i+1,i+L+1,i+L)])
for i in (1,2,3): painel(lambda t,i=i:fin(i,t),lambda t,i=i:fin(i+1,t),9,13,.24 if i<3 else .20,.16)
painel(lambda t:fin(4,t),flanco,10,16,.16,.22)
def frente(t): a=B['a_om']+V(-.05,.0,.30); b_=B['a_pu']+V(0,0,.02); return a+(b_-a)*t+V(0,0,.10*np.sin(np.pi*t)),{'a_om':1-t,'a_co':t}
def braco(t): a,c_,b_=B['a_om'],B['a_co'],B['a_pu']; x=t*2; return (a+(c_-a)*x,{'a_om':1.}) if x<1 else (c_+(b_-c_)*(x-1),{'a_co':1.})
painel(frente,braco,4,10,0,.0)
MV=np.array(MV);MI=np.array(MI);MW=np.array(MW);MF=np.array(MF);ME=np.array(ME)
nm=np.zeros_like(MV); c=np.cross(MV[MF[:,1]]-MV[MF[:,0]],MV[MF[:,2]]-MV[MF[:,0]]); c*=np.sign(c[:,1:2]); 
for k in range(3): np.add.at(nm,MF[:,k],c)
nm=nrm(nm); fl=np.cross(MV[MF[:,1]]-MV[MF[:,0]],MV[MF[:,2]]-MV[MF[:,0]])[:,1]<0; MF[fl]=MF[fl][:,::-1]
X0,X1,Z0,Z1=.3,9.5,-5.2,1.6; MU=np.stack([(MV[:,0]-X0)/(X1-X0),(MV[:,2]-Z0)/(Z1-Z0)],1); mb=espelha(MV,nm,MU,MF,MI,MW); print('membrana',len(mb[0]),len(mb[3]))
# textura da membrana, no plano da asa
def pinta():
    W,Hh=2048,1536; x,z=np.meshgrid(X0+(np.arange(W)+.5)/W*(X1-X0),Z0+(np.arange(Hh)+.5)/Hh*(Z1-Z0)); X=np.stack([x.ravel(),np.zeros(W*Hh),z.ravel()],1); pu=B['a_pu'][[0,2]]; dx=X[:,0]-pu[0]; dz=X[:,2]-pu[1]; an=np.arctan2(dz,dx); ra=np.hypot(dx,dz)
    def linha(a,b_): a=a[[0,2]];b_=b_[[0,2]]; d=b_-a; p=X[:,[0,2]]-a; t=np.clip((p@d)/(d@d),0,1); return np.hypot(*(p-t[:,None]*d).T),t
    dd=np.min([np.minimum(linha(B[f'f{i}a'],B[f'f{i}b'])[0],linha(B[f'f{i}b'],TIP[i])[0]) for i in TIP]+[linha(B['a_om'],B['a_co'])[0],linha(B['a_co'],B['a_pu'])[0]],0)
    # rugas que acompanham os dedos, atravessadas por rugas curtas, como pele de verdade
    fq=np.stack([an*22,ra*1.1,np.zeros(len(X))],1); ru=1-np.abs(fbm(fq,1.,5,4)*2-1); ru2=1-np.abs(fbm(np.stack([an*70,ra*2.6,0*ra],1),1.,15,3)*2-1); tr=1-np.abs(fbm(np.stack([an*8,ra*9,0*ra],1),1.,25,3)*2-1); a9=racha(X+fbm(X,2,35,3)[:,None]*.35,2.1,45); b9=racha(X+fbm(X,5,55,2)[:,None]*.12,6.5,65); po=fbm(X,60,75,2); man=fbm(X,.9,85,4); m2=fbm(X,3.4,95,3)
    ve=ss(.075,.0,a9); v2=ss(.07,.0,b9)*.6; h=ru**2*.020+ru2**2*.008+tr**3*.008+ve*.018+v2*.008+po*.004+ss(.35,.0,dd)*.03
    im=h.reshape(Hh,W); mx_=(X1-X0)/W; gx=ndi.sobel(im,1)/8/mx_; gy=ndi.sobel(im,0)/8/mx_; nn=np.stack([-gx*1.5,-gy*1.5,np.ones_like(gx)],-1); nn=nrm(nn)
    c=lambda *a: np.array(a,float)/255; L=lambda a,b_,t:a+(b_-a)*t[:,None]; cor=L(np.tile(c(104,56,42),(len(X),1)),np.tile(c(134,78,54),(len(X),1)),ss(.35,.7,man)); cor=L(cor,np.tile(c(74,38,30),(len(X),1)),ss(.45,.72,m2)*.65); cor=L(cor,np.tile(c(58,38,34),(len(X),1)),ss(.55,.04,dd)*.85); cor=L(cor,np.tile(c(64,22,20),(len(X),1)),ve*.7+v2*.35); cor*=(.62+.55*ru)[:,None]; cor*=(.84+.3*ru2)[:,None]; cor*=(.86+.28*po)[:,None]
    # cicatrizes claras e rasgos perto da borda
    g=np.random.default_rng(5); bo=np.zeros(len(X)); al=np.ones(len(X))
    for _ in range(26):
        p=V(g.uniform(2,8.5),0,g.uniform(-4,0)); a=np.arctan2(p[2]-pu[1],p[0]-pu[0])+g.normal(0,.5); d=np.array([np.cos(a),np.sin(a)]); l=g.uniform(.25,.8); q=X[:,[0,2]]-p[[0,2]]; u=q@d; w=np.abs(q@np.array([-d[1],d[0]])+.03*np.sin(u*9)); bo=np.maximum(bo,ss(.022,.004,w)*ss(l,l*.6,np.abs(u)))
    cor=L(cor,np.tile(c(188,132,104),(len(X),1)),bo*.5)
    # borda: distancia ao contorno real da membrana
    msk=np.zeros((Hh,W),np.uint8); import cv2; uvp=(MU*[W,Hh]).astype(np.int32)
    for t in MF: cv2.fillConvexPoly(msk,uvp[t],1)
    dm=cv2.distanceTransform(cv2.copyMakeBorder(msk,1,1,1,1,cv2.BORDER_CONSTANT),cv2.DIST_L2,5)[1:-1,1:-1].ravel()*mx_; 
    longe=ss(.45,.8,ra/6.)*ss(.10,.22,dd); ro=fbm(np.stack([an*26,ra*.9,0*ra],1),1.,105,3); cort=dm-(ro-.42)*1.9*longe; al=np.where((dm<.75)&(cort<0),0.,1.); 
    for _ in range(20):
        p=np.array([g.uniform(3,8.2),g.uniform(-4.0,-.4)]); q=X[:,[0,2]]-p; a=np.arctan2(p[1]-pu[1],p[0]-pu[0]); u=q@np.array([np.cos(a),np.sin(a)]); w=q@np.array([-np.sin(a),np.cos(a)]); e=np.hypot(u/g.uniform(.10,.26),w/g.uniform(.025,.06))+ (po-.5)*.7; al=np.where((e<1)&(dd>.12),0,al); cor*= (1-.45*ss(1.9,1.,e))[:,None]
    cor*=(1-.5*ss(.09,.0,dm))[:,None]
    im=np.clip(np.c_[cor,al],0,1).reshape(Hh,W,4); Image.fromarray((im*255).astype(np.uint8)).save('../dragao/t/membrana.webp',quality=82,method=5,exact=True); Image.fromarray(((nn*V(1,-1,1)*.5+.5)*255).astype(np.uint8)).save('../dragao/t/membrana_n.webp',quality=82,method=5)
pinta()
# textura de osso/chifre: u em volta, v da base (0) para a ponta (1)
def chifre():
    W,Hh=256,512; u,t=np.meshgrid((np.arange(W)+.5)/W,(np.arange(Hh)+.5)/Hh); X=np.stack([np.cos(u*2*np.pi).ravel()*1.,np.sin(u*2*np.pi).ravel(),t.ravel()*5],1); fb=fbm(X*[6,6,.7],1.,3,4); an=.5+.5*np.sin((t.ravel()*26+fbm(X,2,8,2)*2.6)*6.283); h=fb*.6+an*.5*ss(.75,.1,t.ravel()); im=h.reshape(Hh,W); gx=(np.roll(im,-1,1)-np.roll(im,1,1))*2.2; gy=(np.roll(im,-1,0)-np.roll(im,1,0))*2.2; nn=nrm(np.stack([-gx,-gy,np.ones_like(gx)],-1))
    c=lambda *a: np.array(a,float)/255; k=t.ravel()[:,None]; cor=c(62,46,38)*(1-k)+c(150,124,96)*k; cor=cor*(1-ss(.86,1,k)*.45)*(.55+.8*fb[:,None])*(.72+.34*an[:,None]); Image.fromarray((np.clip(cor.reshape(Hh,W,3),0,1)*255).astype(np.uint8)).save('../dragao/t/chifre.webp',quality=86); Image.fromarray(((nn*V(1,-1,1)*.5+.5)*255).astype(np.uint8)).save('../dragao/t/chifre_n.webp',quality=86)
chifre()
# ---------- arquivo ----------
ecor=np.stack([EC,EC,EC],1); i4=lambda a:a.astype(np.uint8); partes={}; blob=b''
def poe(nome,v_,n_,u_,f_,i_,w_,x_=None):
    global blob; q={}
    w8=np.round(w_*255).astype(int); w8[:,0]+=255-w8.sum(1)
    for k,a in (('p',v_.astype('<f4')),('n',np.round(np.clip(n_,-1,1)*32767).astype('<i2')),('u',np.stack([u_[:,0],1-u_[:,1]],1).astype('<f4')),('j',i4(i_)),('w',w8.astype(np.uint8)),('x',None if x_ is None else x_.astype('<f4')),('i',f_.astype('<u2') if len(v_)<65536 else f_.astype('<u4'))):
        if a is None: continue
        blob+=b'\0'*(-len(blob)%4); q[k]=[len(blob),int(a.size),a.dtype.str[1:]]; blob+=a.tobytes()
    partes[nome]=q
poe('corpo',*cv); poe('chifre',EV,EN,EU,EF,EI,EW,EC); poe('membrana',*mb)
olho=H(.258,4.118,5.02); boca=H(0,3.80,5.75)
hd=json.dumps({'ossos':[[a,PP[i],*np.round(POS[i],4).tolist()] for i,a in enumerate(NOME)],'partes':partes,'olho':[*olho.tolist(),.064*S],'boca':boca.tolist(),'JA':float(C.JA)}).encode(); hd+=b' '*(-len(hd)%4)
open('../dragao/m/dragao.bin','wb').write(np.uint32(len(hd)).tobytes()+hd+blob); print('bin',(len(hd)+len(blob))//1024,'KB, ossos',len(NOME))
