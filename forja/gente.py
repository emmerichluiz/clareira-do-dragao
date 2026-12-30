# o povo da cidade: aldeoes, aldeas, nobres, soldados e elfos. Roupas moldadas no corpo escaneado, cabecas Rocketbox, uma malha so por pessoa
import numpy as np, json, os, io
from glb import *
from PIL import Image
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
import pyfqmr
src=open('guerreiro.py').read().split('\n'); exec('\n'.join(src[0:60])); exec('\n'.join(src[102:108])) # ferramentas da armadura: folha, casca, raioCorpo, RTq, T3
partes={}; HM_=M; cM=M
LAY=['pele','cabA','cabB','cabC','cabD','fem1','fem2','fem3','la','brocado','couro','aco','malha','pelo','cabelo','tabardo']; I={n:i for i,n in enumerate(LAY)}
# tinta: 0 nenhuma, 1 roupa, 2 roupa de baixo, 3 couro, 4 metal, 5 cabelo, 6 detalhe
def nome(l,s): return f'{I[l]}:{s}'
hR=G('/home/claude/emmerichluiz/zecker/m/heroi.glb')
Akem=np.array([[1.,0,0],[0,0,1],[0,-1,0]]) # Rocketbox bind (z cima, frente -y) -> y cima, frente z
def cabFem(f):
    g=G(f); sk=g.J['skins'][0]; IB9=g.ac(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1); jn=[g.N[i]['name'].replace('Bip01_','') for i in sk['joints']]; mi=next(i for i,m in enumerate(g.J['materials']) if m['name'].endswith('_head')); P=[];U=[];Jj=[];W=[];F=[];o=0
    for m in g.J['meshes']:
        for p in m['primitives']:
            if p.get('material')!=mi: continue
            A=p['attributes']; v=g.ac(A['POSITION']); u=g.ac(A['TEXCOORD_0']); j=g.ac(A['JOINTS_0']).astype(int); w=g.ac(A['WEIGHTS_0']); f_=g.ac(p['indices']).astype(int).reshape(-1,3); P.append(v);U.append(u);Jj.append(j);W.append(w/w.sum(1,keepdims=True));F.append(f_+o);o+=len(v)
    v=np.concatenate(P);u=np.concatenate(U);j=np.concatenate(Jj);w=np.concatenate(W);f_=np.concatenate(F)
    us,inv=np.unique(f_,return_inverse=True); f_=inv.reshape(-1,3); v,u,j,w=v[us],u[us],j[us],w[us]
    BH=[np.linalg.inv(m) for m in IB9]; pos=[b[:3,3] for b in BH]; s=np.linalg.norm(BH[jn.index('Head')][:3,0]); vb=v.copy()
    # posicao de repouso em cm: bind = malha (os inversos ja levam a escala da quantizacao)
    esc=1/np.linalg.norm(IB9[jn.index('Head')][:3,0]); print(f[-6:],'esc',round(esc,4),'cab',np.round(pos[jn.index('Head')],2))
    out=np.zeros_like(v); 
    def alvo(n):
        q=n
        while q not in PO: q='Head' if q not in('Neck',) and ('Head' in PO) else 'Neck'
        return q
    J2=np.zeros((len(v),4),int)
    for k in range(4):
        for b in np.unique(j[:,k]):
            m=j[:,k]==b; n=jn[b]; t=alvo(n); base=jn.index(t) if t in jn else jn.index('Head'); d=(v[m]-pos[base])/esc/100; out[m]+=w[m,k:k+1]*(PO[t]+d@Akem.T); J2[m,k]=IO[t]
    # junta pesos repetidos
    Wm=np.zeros((len(v),len(OS))); [np.add.at(Wm,(np.arange(len(v)),J2[:,k]),w[:,k]) for k in range(4)]; o4=np.argsort(-Wm,1)[:,:4]; w4=np.take_along_axis(Wm,o4,1); u=np.stack([u[:,0],1-u[:,1]],1); return dict(v=out,n=normais(out,f_),u=u,j=o4,w=w4/w4.sum(1,keepdims=True),f=f_)
FEM={k:cabFem(f'/home/claude/emmerichluiz/zecker/c/{s}.glb') for k,s in (('fem1','s1'),('fem2','s2'),('fem3','s3'))}
for k,q in FEM.items(): print(k,len(q['f']),q['v'].min(0).round(2),q['v'].max(0).round(2))
def poe(l,s,q,esc=1.): junta(nome(l,s),q['v'],q['n'],q['u']*esc,q['j'],q['w'],q['f'])
def corta(q,ok):
    fa=q['f'][np.all(ok[q['f']],1)]; us,inv=np.unique(fa,return_inverse=True); return dict(v=q['v'][us],n=q['n'][us],u=q['u'][us],j=q['j'][us],w=q['w'][us],f=inv.reshape(-1,3))
def simp(q,n):
    if len(q['f'])<=n: return q
    s=pyfqmr.Simplify(); s.setMesh(q['v'].astype(np.float64),q['f'].astype(np.int32)); s.simplify_mesh(target_count=int(n),aggressiveness=5,preserve_border=True,verbose=0); v,f_,_=s.getMesh(); d,i=cKDTree(q['v']).query(v); return dict(v=v,n=normais(v,f_),u=q['u'][i],j=q['j'][i],w=q['w'][i],f=f_)
FACE={}
CV=C['v']; CN=normais(CV,C['f']); ybr=CV[:,1]; ehMao=(np.char.find(dom,'Hand')>=0)|(np.char.find(dom,'Finger')>=0); ehBraco=np.char.find(dom,'Arm')>=0; ehAnte=np.char.find(dom,'Forearm')>=0
def pano(l,s,cond,d,esc=1.6,n=None): # roupa colada: a pele afastada, com dobras
    fa=C['f'][np.all(cond[C['f']],1)]; us,inv=np.unique(fa,return_inverse=True); f_=inv.reshape(-1,3); v=CV[us]; dd=d(v) if callable(d) else d; p=v+CN[us]*np.reshape(dd,(-1,1)); u=np.stack([v[:,0]+v[:,2]*.8,v[:,1]],1)*esc; q=dict(v=p,n=normais(p,f_),u=u,j=C['j'][us],w=C['w'][us],f=f_); poe(l,s,simp(q,n) if n else q)
def anel(l,s,fn,nu,nv,peso,eu=1.,ev=1.,dentro=False): # superficie fechada em volta do corpo: fn(angulo, 0..1)
    A=np.linspace(-np.pi,np.pi,nu+1); T=np.linspace(0,1,nv+1); P=np.array([[fn(a,t) for a in A] for t in T]); v=P.reshape(-1,3); L=nu+1; f_=np.array([q for b in range(nv) for a in range(nu) for i in [b*L+a] for q in ((i,i+L,i+1),(i+1,i+L,i+L+1))]); u=np.array([[a/nu*eu,(1-t)*ev] for t in T for a in range(nu+1)]); n=np.cross(v[f_[:,1]]-v[f_[:,0]],v[f_[:,2]]-v[f_[:,0]]); 
    c=v.mean(0)*[1,0,1]; 
    if ((v[f_].mean(1)-c)*n*[1,0,1]).sum()<0: f_=f_[:,::-1]
    j,w=peso(v); junta(nome(l,s),v,normais(v,f_),u,j,w,f_)
TX=PO['L_Thigh'][0]
def pesoSaia(y0,y1,forca=.8): # da cintura para baixo o pano segue as duas pernas
    def g(v):
        t=ss(y0,y1,v[:,1])*forca; e=ss(-.10,.10,v[:,0]*np.sign(TX)); b=ss(.60,.25,v[:,1])*.75; j=np.tile([IO['Pelvis'],IO['L_Thigh'],IO['R_Thigh'],0],(len(v),1)); w=np.stack([1-t,t*e,t*(1-e),0*t],1); j2=np.zeros((len(v),4),int); w2=np.zeros((len(v),4))
        # quatro ossos: quadril, coxa do lado, a outra coxa e a canela do lado
        L_=e>=.5; j2[:,0]=IO['Pelvis']; j2[:,1]=np.where(L_,IO['L_Thigh'],IO['R_Thigh']); j2[:,2]=np.where(L_,IO['R_Thigh'],IO['L_Thigh']); j2[:,3]=np.where(L_,IO['L_Calf'],IO['R_Calf']); ma=np.where(L_,e,1-e); w2[:,0]=1-t; w2[:,1]=t*ma*(1-b*ma); w2[:,2]=t*(1-ma); w2[:,3]=t*ma*b*ma; return j2,w2/w2.sum(1,keepdims=True)
    return g
pTr=lambda v:pesoCorpo(v,6)
def saia(l,s,y0,y1,r1,dob=11,am=.022,off=.02,nu=40,nv=10,eu=4,ev=2,frente=0.,fase=0.):
    def fn(a,t):
        y=y0+(y1-y0)*t; r=RTq(max(y0,.93),a)+off; w=ss(0,.45,t); alvo=r1*(1+.10*np.cos(2*a)); r=r+(alvo-r)*t**.82+am*w*t**.5*np.sin(a*dob+fase+np.sin(a*3)*1.3)+am*.5*w*np.sin(a*dob*1.7+2); return V(np.sin(a)*r,y+.012*np.sin(a*5)*t,.01+np.cos(a)*r*.92)
    anel(l,s,fn,nu,nv,pesoSaia(y0,max(y1,.30)),eu,ev)
def cinto(l,s,y=.955,h=.05,off=.034,lay=None): anel(l,s,lambda a,t:T3(y+h*(.5-t),a,off+.004*np.sin(t*np.pi)),32,2,pTr,3,.2)
def tronco(l,s,off,topo=1.46,n=None,am=.006,manga=0.,esc=1.6): # tunica: tronco e, se quiser, bracos
    c=(ybr>.90)&(ybr<topo)&(~ehMao)&(~ehBraco&~ehAnte if manga==0 else True); pano(l,s,c,lambda v:off+am*np.sin(v[:,1]*44+v[:,2]*19)*np.sin(v[:,0]*23+v[:,1]*9),esc,n)
def manga(l,s,r0,r1,t1=.95,am=.008,sob=False): # manga solta no antebraco
    for S in 'LR':
        fa_,ha_=PO[S+'_Forearm'],PO[S+'_Hand']; e,x,z=quadro(fa_,ha_,V(0,1,0)); lf=np.linalg.norm(ha_-fa_); 
        def fn(a,t): k=-.18+(t1+.18)*t; r=(r0+(r1-r0)*t)+am*np.sin(a*5+t*7); q=fa_+e*lf*k+x*np.cos(a)*r+z*np.sin(a)*r; return q-V(0,(r1-r0)*.7*t*(1-np.cos(a))*.5,0)
        anel(l,s,fn,14,5,lambda v,S=S:(lambda k:(np.tile([IO[S+'_Forearm'],IO[S+'_UpperArm'],0,0],(len(v),1)),np.stack([k,1-k,0*k,0*k],1)))(ss(-.25,.12,((v-fa_)@e)/lf)),1.2,1)
def bota(alt=.36,l='couro',s=3):
    global EIXO_
    for S in 'LR':
        ca,fo=PO[S+'_Calf'],PO[S+'_Foot']; pe=(np.isin(dom,(S+'_Foot',S+'_Toe0')))|((dom==S+'_Calf')&(ybr<.12)); FV=CV[pe]; zz=np.linspace(-.085,.150,14); sec=np.array([(q[:,0].min(),q[:,0].max(),q[:,1].max()) for z9 in zz for q in [FV[np.abs(FV[:,2]-z9)<.022]]]); sec=ndi.gaussian_filter1d(sec,1.,axis=0); EIXO_=V(fo[0],.05,.03)
        def bt(a,b):
            t=b*13; g=lambda k:np.interp(np.clip(t,0,13),np.arange(14),sec[:,k]); pon=np.sqrt(max(0,1-max(0,(b-.72)/.28)**2.4)) if b>.72 else (np.sqrt(max(0,1-((.12-b)/.12)**2.2)) if b<.12 else 1); cx=(g(0)+g(1))/2; w=((g(1)-g(0))/2+.013)*max(pon,.02); h=min(g(2),.150)+.014; h=h*(.55+.45*pon) if b>.72 else h; an=a*2*np.pi; c,s9=np.cos(an),np.sin(an); y9=s9*.5+.5; X=np.sign(c)*abs(c)**(.75 if s9<0 else 1.); return V(cx+X*w*(1.06 if s9<0 else 1),-.004+(y9**.85)*h,-.098+b*.292)
        def pb(P,S=S): t=ss(.07,.12,P[:,2]); k=ss(.10,.17,P[:,1])*.5; j=np.tile([IO[S+'_Foot'],IO[S+'_Toe0'],IO[S+'_Calf'],0],(len(P),1)); return j,np.stack([(1-t)*(1-k),t*(1-k),k,0*t],1)
        folha(nome(l,s),bt,12,10,pb,.7,.9,.001,0,fecha=True)
        pano(l,s,(dom==S+'_Calf')&(ybr>.08)&(ybr<alt+.03),lambda v:.016+.005*np.sin(v[:,1]*60),2.4)
def luva(l='pele',s=0): 
    q=corta(C,ehMao|((ehAnte)&(np.abs(CV[:,0])>.50))); q=dict(q); 
    if l!='pele': q['v']=q['v']+q['n']*.004; q['u']=np.stack([q['v'][:,0],q['v'][:,1]],1)*3
    poe(l,s,q)
def capuzUp(l,s,c='a',n=2600,off=0.): q=simp(M['capuz.'+c],n); q=dict(q); q['v']=q['v']+q['n']*off; q['u']=np.stack([np.arctan2(q['v'][:,0],q['v'][:,2]-.0)*.35,q['v'][:,1]*1.6],1)*1.3; poe(l,s,q)
def capuzCaido(l,s): # dobra do capuz nos ombros
    def fn(a,t):
        fr=np.exp(-(a/.8)**2); tr=np.exp(-((abs(a)-np.pi)/.9)**2); k=t*np.pi*1.25; r=.100+.030*np.sin(k)*(1-.35*fr)+.050*t+.012*tr; y=1.512-.085*t-.065*fr+.018*np.cos(k)+.020*tr*np.sin(k); return V(np.sin(a)*r*1.12,y+.006*np.sin(a*7+t*6),-.012+np.cos(a)*r*.95-.045*tr*np.sin(k))
    anel(l,s,fn,24,7,pTr,1.4,.5)
def manto(l,s,y1=.28,larg=2.0,off=.05,nu=22,nv=14): # capa nas costas, presa nos ombros
    def fn(a,b):
        an=(a-.5)*2*larg; t=b; y=1.475+(y1-1.475)*t; r=RTq(min(max(y,.93),1.44),np.pi-abs(an) if False else np.pi+an)+off; ombro=ss(1.30,1.47,y); r=r*(1-.50*ombro)+.10*t+.05*ss(.3,.0,ombro)*t+.016*t*np.sin(an*7+t*2); r=max(r,.21*(1-ombro)+.075); q=np.pi+an*(1-.10*t); w=1+.10*(1-abs(ombro*2-1))+.06*(1-ombro); return V(np.sin(q)*r*w,y-.03*abs(an)**2*ombro,-.005+np.cos(q)*r)
    def pw(v): t=ss(1.05,.45,v[:,1]); e=ss(-.12,.12,v[:,0]*np.sign(TX)); j,w=pesoCorpo(v,6); k=ss(1.05,1.30,v[:,1]); j2=np.tile([IO['Spine2'],IO['Pelvis'],IO['L_Thigh'],IO['R_Thigh']],(len(v),1)); w2=np.stack([k,(1-k)*(1-t*.55),(1-k)*t*.55*e,(1-k)*t*.55*(1-e)],1); return j2,w2/w2.sum(1,keepdims=True)
    global EIXO_; EIXO_=V(0,1.,.02); folha(nome(l,s),lambda a,b:fn(a,b),nu,nv,pw,3,2.4,.003,0)
def cabeca(k,s=0,n=None): q=M['cabeca.'+k] if len(k)==1 else FEM[k]; poe({'a':'cabA','b':'cabB','c':'cabC','d':'cabD'}.get(k,k),0,simp(q,n) if n else q); return q
def pescoco(): poe('cabA',0,M['pescoco'])
def fios(q,cond,L,cai,wd,seg,passo,l='cabelo',s=5,seed=1,solto=.03,peso=None,colV=None):
    r9=np.random.default_rng(seed); hv,hn=q['v'],nrm(q['n']); T1=cKDTree(hv); cand=np.array([i for i in range(len(hv)) if cond(hv[i],hn[i])]); pg=[]
    for i in r9.permutation(cand):
        if all(np.linalg.norm(hv[i]-hv[k])>passo for k in pg): pg.append(i)
    for i in pg:
        p=hv[i]+hn[i]*.002; lat=np.sign(p[0]) if abs(p[0])>.006 else r9.choice([-1,1]); d,g=cai(p,lat,hn[i]); d=nrm(d); Lm=L(p)*r9.uniform(.88,1.06); pts=[p.copy()]; x=p.copy(); fo=.007+.010*r9.random()
        for k in range(seg):
            d=nrm(d+g/seg); x=x+d*Lm/seg
            for tr_,nv,vv,fl in ((T1,hn,hv,fo),(TC,CN,CV,solto)): _,m=tr_.query(x); a=(x-vv[m])@nv[m]; 
            for tr_,nv,vv,fl in ((T1,hn,hv,fo),(TC,CN,CV,solto)):
                _,m=tr_.query(x); a=(x-vv[m])@nv[m]
                if a<fl: x=x+nv[m]*(fl-a); d=nrm(d-nv[m]*min(0,d@nv[m])*.9)
            pts.append(x.copy())
        pts=np.array(pts); vs=[];ns=[];us=[]; v0=r9.integers(0,4)/4; w0=wd*r9.uniform(.8,1.2); ce=V(0,1.64,.0)
        for k,x in enumerate(pts):
            t=nrm(pts[min(k+1,seg)]-pts[max(k-1,0)]); o=nrm((x-ce)*V(1,.35,1)); o=nrm(o-t*(o@t)); b=nrm(np.cross(t,o)); wk=w0*(1-.5*(k/seg)**2)
            for s9 in (-1,0,1): vs.append(x+b*s9*wk/2-o*abs(s9)*wk*.15); ns.append(nrm(o+b*s9*.5)); us.append((v0+(s9+1)/2*.245+.002,1-k/seg))
        f_=[t for k in range(seg) for a in (0,1) for e in [k*3+a] for t in ((e,e+1,e+3),(e+1,e+4,e+3))]; vs=np.array(vs); h=ss(1.42,1.56,vs[:,1]); j=np.tile([IO['Head'],IO['Neck'],IO['Spine2'],0],(len(vs),1)); w=np.stack([h,(1-h)*.4,(1-h)*.6,0*h],1); junta(nome(l,s),vs,np.array(ns),np.array(us),j,w,np.array(f_))
    print('   fios',len(pg))
def tampa(q,off=.004,l='cabelo',s=5): # couro cabeludo pintado de cabelo por baixo das mechas
    pass
couroCab=lambda f0,yl:(lambda p,n:p[1]>1.585 and n@(p-V(0,1.70,.0))>0 and not(p[2]>f0 and p[1]<yl) and not(p[2]>.015 and p[1]<1.70))
def longo(p,lat,n): al=ss(1.70,1.79,p[1]); fr=ss(.0,.10,p[2]); return n*.16+V(lat*(.55*al+.22*fr),.05*al-.9*(1-al),-1.0*(.35+fr)),V(lat*.02,-7.5,-.45)
def coque(p,lat,n): return n*.1+V(-p[0]*2,.05,-1.),V(-p[0]*4,-.4,-1.2)
def armas(): pass
def ombreiras(k=1.,l='aco',s=4,laminas=4):
    global EIXO_
    for S in 'LR':
        ua,fa_=PO[S+'_UpperArm'],PO[S+'_Forearm']; ld=np.sign(ua[0]); e,x,z=quadro(ua,fa_,V(ld*.55,1,0)); EIXO_=ua
        for i,(t0,t1,r0,r1,ab,mi) in enumerate(((-.050,.055,.050,.108,2.05,.55),(.030,.100,.096,.104,1.90,.8),(.075,.145,.092,.098,1.75,1.),(.120,.185,.086,.091,1.6,1.))[:laminas]):
            def fn(a,b,t0=t0,t1=t1,r0=r0,r1=r1,ab=ab,k9=i): an=(a-.5)*2*ab; t=t0+(t1-t0)*b; r=(r0+(r1-r0)*(np.sin(b*np.pi/2) if k9==0 else b))*k*(1+.05*np.cos(an*2)); q=.020*(1-np.cos(an)*.6)*(k9==0); return ua+e*(t+.014*np.abs(np.sin(an*.5))**2*(k9>0))+x*(np.cos(an)*r*1.05+.006)+z*np.sin(an)*r-V(0,q,0)
            folha(nome(l,s),fn,12,4 if i==0 else 2,lambda P,mi=mi,S=S:fixo(len(P),(S+'_UpperArm',mi),(S+'_Clavicle',1-mi)),.9,.35)
def bracadeiras(l='aco',s=4):
    global EIXO_
    for S in 'LR':
        fa_,ha_=PO[S+'_Forearm'],PO[S+'_Hand']; e,x,z=quadro(fa_,ha_,V(0,.2,-1)); lf=np.linalg.norm(ha_-fa_); EIXO_=(fa_+ha_)/2; anel(l,s,lambda a,t:fa_+e*lf*(.18+.78*t)+(x*np.cos(a)+z*np.sin(a))*(raioCorpo(fa_,e,x,z,lf*(.18+.78*t),a)+.016+.007*ss(.8,1.,t)),12,5,lambda P,S=S:fixo(len(P),(S+'_Forearm',1.)),.8,.5)
def grevas():
    global EIXO_
    for S in 'LR':
        ca,fo,th=PO[S+'_Calf'],PO[S+'_Foot'],PO[S+'_Thigh']; ld=np.sign(ca[0]); e,x,z=quadro(ca,fo,V(ld*.12,0,1)); lc=np.linalg.norm(fo-ca); EIXO_=ca; folha(nome('aco',4),lambda a,b:ca+e*(b-.5)*.17+x*np.cos((a-.5)*2.9)*(.062+.026*np.sin(b*np.pi))+z*np.sin((a-.5)*2.9)*(.066+.014*np.sin(b*np.pi)),10,5,lambda P,S=S:fixo(len(P),(S+'_Calf',.6),(S+'_Thigh',.4)),.5,.35); EIXO_=(ca+fo)/2
        folha(nome('aco',4),lambda a,b:(lambda an,t:ca+e*lc*t+(x*np.cos(an)+z*np.sin(an))*(raioCorpo(ca,e,x,z,t*lc,an)+.024))((a-.5)*3.6,.18+.72*b),10,6,lambda P,S=S:fixo(len(P),(S+'_Calf',1.)),.6,.8)
def elmo(cl=1.): # cone com nasal, aba e cota de malha caindo nos ombros
    ce=V(0,1.70,.022); global EIXO_; EIXO_=ce; pH=lambda P:fixo(len(P),('Head',1.)); R=lambda a:(.104+.019*np.cos(a)**2)
    anel('aco',4,lambda a,t:ce+V(np.sin(a)*R(a)*np.cos(t*np.pi/2)**.62,.028+.165*t**1.15*(1+.12*t),np.cos(a)*R(a)*1.04*np.cos(t*np.pi/2)**.62),24,8,pH,1.4,.8)
    anel('aco',4,lambda a,t:ce+V(np.sin(a)*(R(a)+.006),.022+.026*t,np.cos(a)*(R(a)+.006)*1.04),24,1,pH,1.4,.1)
    folha(nome('aco',4),lambda a,b:ce+V((a-.5)*.030*(1-.25*b),.034-.092*b,.128+.016*np.sin(b*1.4)-.05*(a-.5)**2),2,4,pH,.1,.3,.004)
    for q in (0,np.pi/2,np.pi,-np.pi/2): folha(nome('aco',4),lambda a,b,q=q:(lambda an,t:ce+V(np.sin(an)*(R(an)+.004)*np.cos(t*np.pi/2)**.62,.030+.165*t**1.15*(1+.12*t)+.002,np.cos(an)*(R(an)+.004)*1.04*np.cos(t*np.pi/2)**.62))(q+(a-.5)*.17*(1+b*2),b*.97),1,7,pH,.1,.8,.003)
    def av(a,t):
        ab=.86; an=np.sign(a)*(ab+(np.pi-ab)*abs(a)/np.pi) if abs(a)>1e-6 else ab; y=1.725-.33*t; r=(.108+.012*np.cos(an)**2)*(1-ss(.0,.45,t)*.05)+ss(.38,1.,t)*.125; return V(np.sin(an)*r*(1+.35*ss(.45,1.,t)),y+.012*np.sin(an*6)*t,.014+np.cos(an)*r*(1.02-.10*ss(.5,1,t)))
    A=np.r_[np.linspace(-1,-.0,13),np.linspace(.0,1,13)]*np.pi; T_=np.linspace(0,1,9); v=[];u=[]; 
    for t in T_:
        for k,a in enumerate(A): ab=.80; an=(-1 if k<13 else 1)*(ab+(np.pi-ab)*abs(a)/np.pi); y=1.725-.33*t; r=(.110+.012*np.cos(an)**2)+ss(.38,1.,t)*.115; v.append(V(np.sin(an)*r*(1+.42*ss(.42,1.,t)),y+.010*np.sin(an*6)*t,.014+np.cos(an)*r*(1.02-.12*ss(.5,1,t)))); u.append((an*.55,-y*3.2))
    f_=[]; 
    for b in range(8):
        for a in range(25):
            i=b*26+a; 
            if a==12 and b<3: continue
            f_+=[(i,i+26,i+1),(i+1,i+26,i+27)]
    v=np.array(v); f_=np.array(f_); n=np.cross(v[f_[:,1]]-v[f_[:,0]],v[f_[:,2]]-v[f_[:,0]]); 
    if ((v[f_].mean(1)-V(0,1.6,.014))*n*[1,0,1]).sum()<0: f_=f_[:,::-1]
    h=ss(1.46,1.60,v[:,1]); j,w=pesoCorpo(v,6); j=np.where((h>.5)[:,None],np.tile([IO['Head'],IO['Neck'],IO['Spine2'],0],(len(v),1)),j); w=np.where((h>.5)[:,None],np.stack([h,(1-h)*.6,(1-h)*.4,0*h],1),w); junta(nome('malha',4),v,normais(v,f_),np.array(u),j,w,f_)
def aljava():
    global EIXO_; c,d=V(.115,1.27,-.235),nrm(V(-.42,.88,-.10)); x=nrm(np.cross(d,V(0,0,1))); z=np.cross(x,d); EIXO_=c; pf=lambda P:fixo(len(P),('Spine2',1.)); anel('couro',3,lambda a,t:c+d*(-.30+.53*t)+(x*np.cos(a)+z*np.sin(a))*(.046+.022*t),12,4,pf,.6,.9)
    r9=np.random.default_rng(3)
    for i in range(8):
        a=i*2.4; r=.010+.034*np.sqrt(i/8); o=c+x*np.cos(a)*r+z*np.sin(a)*r+d*.12; h=.24+r9.uniform(-.03,.04); EIXO_=o; anel('couro',3,lambda q,t:o+d*h*t+(x*np.cos(q)+z*np.sin(q))*.004,4,1,pf,.1,.3)
        for g in range(3): b=g*2.09+i; e=x*np.cos(b)+z*np.sin(b); p=np.array([o+d*(h-.10),o+d*(h-.09)+e*.019,o+d*h+e*.019,o+d*h]); junta(nome('la',6),np.r_[p,p],np.tile(nrm(np.cross(d,e)),(8,1)),np.tile([[0,0],[.1,0],[.1,.2],[0,.2]],(2,1)),*pf(np.r_[p,p]),np.array([(0,1,2),(0,2,3),(6,5,4),(7,6,4)]))
def orelhas(q,lay): # pontas longas de elfo
    hv=q['v']; 
    for s in (-1,1):
        c=hv[(hv[:,0]*s>.060)&(np.abs(hv[:,1]-1.685)<.045)&(np.abs(hv[:,2]-.005)<.035)]; o=c[np.argmax(c[:,0]*s)] if len(c) else V(s*.08,1.69,0); o=o+V(-s*.010,0,0); d=nrm(V(s*.55,.62,-.62)); a=nrm(np.cross(d,V(s,0,.3))); b=np.cross(a,d); L=.085; vs=[];
        for t,wa,wb in ((0,.024,.008),(.35,.021,.007),(.7,.011,.005),(1,.001,.001)): c0=o+d*L*t+V(0,.012*t*t,0); vs+=[c0+a*wa,c0+b*wb,c0-a*wa,c0-b*wb]
        vs=np.array(vs); f_=np.array([t for k in range(3) for e in range(4) for i,j in [(k*4+e,k*4+(e+1)%4)] for t in ((i,j,i+4),(j,j+4,i+4))]); n=np.cross(vs[f_[:,1]]-vs[f_[:,0]],vs[f_[:,2]]-vs[f_[:,0]]); cc=vs.mean(0)
        if ((vs[f_].mean(1)-cc)*n).sum()<0: f_=f_[:,::-1]
        uv=np.tile([[.30,.30],[.31,.31],[.32,.32],[.31,.33]],(4,1)); iu=np.argmin(np.linalg.norm(hv-V(s*.052,1.655,.075),axis=1)); junta(nome(lay,0),vs,normais(vs,f_),np.tile(q['u'][iu]+np.array([[0,0],[.008,.004],[.012,0],[.004,-.006]]),(4,1)),*fixo(16,('Head',1.)),f_)
def barrete(l='la',s=6): # gorro de pano caido
    ce=V(0,1.735,.012); anel(l,s,lambda a,t:ce+V(np.sin(a)*(.108+.012*np.cos(a)**2)*(1.03-.25*t)*np.cos(max(0,t-.55)/.45*np.pi/2)**.7,-.012+.120*t+.006*np.sin(a*4),np.cos(a)*(.114)*(1.03-.25*t)*np.cos(max(0,t-.55)/.45*np.pi/2)**.7-.05*t*t),18,7,lambda P:fixo(len(P),('Head',1.)),1.2,.6); anel(l,s,lambda a,t:ce+V(np.sin(a)*(.114+.012*np.cos(a)**2+.012*np.sin(t*np.pi)),-.022+.034*t,np.cos(a)*(.121+.012*np.sin(t*np.pi))),18,3,lambda P:fixo(len(P),('Head',1.)),1.2,.2)
def lenco(): # lenco de aldea: cobre o cabelo e cai na nuca
    ce=V(0,1.695,.0); 
    def fn(a,t): an=a; op=.0; y=ce[1]+.118*np.cos(t*np.pi*.62)+.0; r=.118*np.sin(max(.02,t)*np.pi*.62)**.72; fr=ss(1.25,.45,abs(an)); y=y+fr*t**2*.120; r=r*(1+.04*np.cos(an)**2); tr=ss(1.9,3.0,abs(an)); return V(np.sin(an)*r*(1+.06*np.sin(an*9)*t*tr),y-.13*tr*t**2,.012+np.cos(an)*r*1.10-.02*tr*t)
    anel('la',6,fn,26,8,lambda P:(lambda h:(np.tile([IO['Head'],IO['Neck'],IO['Spine2'],0],(len(P),1)),np.stack([h,(1-h)*.7,(1-h)*.3,0*h],1)))(ss(1.50,1.60,P[:,1])),1.6,.9)
def chapeu(): # chapeu de nobre com aba virada e pena
    ce=V(0,1.752,.004); pH=lambda P:fixo(len(P),('Head',1.)); anel('brocado',6,lambda a,t:ce+V(np.sin(a)*(.110+.01*np.cos(a)**2+.030*np.sin(t*np.pi*.9))*np.cos(max(0,t-.5)*np.pi)**.6 if t<1 else 0,.105*t,np.cos(a)*(.118+.030*np.sin(t*np.pi*.9))*np.cos(max(0,t-.5)*np.pi)**.6 if t<1 else 0),20,7,pH,2,.5); anel('pelo',6,lambda a,t:ce+V(np.sin(a)*(.118+.024*np.sin(t*np.pi)),-.018+.046*t,np.cos(a)*(.126+.024*np.sin(t*np.pi))),20,4,pH,3,.3); global EIXO_; EIXO_=ce
    folha(nome('la',5),lambda a,b:ce+V(-.128-.05*np.sin(b*2.2),.02+.19*np.sin(b*1.5),-.02-.24*b*b)+V(0,(a-.5)*.045*np.sin(min(1,b*1.6+.1)*np.pi)**.5,(a-.5)*.02),2,7,pH,.2,.8,.001)
def golaPele(): anel('pelo',6,lambda a,t:(lambda k,fr:V(np.sin(a)*(.122+.034*np.cos(k)+.05*(1-fr)*.8),1.470-.075*fr*1.2-.02+.024*np.sin(k)-.020*np.cos(k),-.010+np.cos(a)*(.112+.034*np.cos(k))))(t*2*np.pi,np.exp(-(a/.7)**2)),24,7,pTr,4,.4)
def fecha(nm,esc=1.): # junta tudo da pessoa numa malha
    global partes; V_=[];N_=[];U_=[];J_=[];W_=[];F_=[];C_=[];o=0
    for k,q in sorted(partes.items(),key=lambda t:t[0].startswith(str(I['cabelo'])+':')):
        l,s=map(int,k.split(':')); v,n_,u,j,w=[np.concatenate(a) for a in q[:5]]; V_.append(v);N_.append(n_);U_.append(u);J_.append(j);W_.append(w);F_.append(np.concatenate(q[5])+o);C_.append(np.tile([l,s],(len(v),1)));o+=len(v)
    r=dict(v=np.concatenate(V_),n=np.concatenate(N_),u=np.concatenate(U_),j=np.concatenate(J_).astype(int),w=np.concatenate(W_),f=np.concatenate(F_).astype(int),c=np.concatenate(C_)); partes={}
    # sombra de contato por ponto: raios curtos contra os proprios vertices
    T1=cKDTree(r['v']); q=r['v']+r['n']*.045; ao=np.zeros(len(q)); d,i=T1.query(q,k=12,distance_upper_bound=.055); d=np.where(np.isfinite(d),d,.055); ao=np.clip(d.mean(1)/.050,0,1); r['ao']=np.clip(.34+.75*ao,0,1); pl=r['c'][:,0]==I['pele']; r['ao'][pl]=np.maximum(r['ao'][pl],.86); cb=(r['c'][:,0]>=1)&(r['c'][:,0]<=7); r['ao'][cb]=np.maximum(r['ao'][cb],.74); cl=r['c'][:,0]==I['cabelo']; r['ao'][cl]=.62+.38*ao[cl]; lv=(r['c'][:,1]==3)&(np.abs(r['v'][:,0])>.55); r['ao'][lv]=.9
    return r
def leve(r,n): # versao de longe
    s=pyfqmr.Simplify(); ok=r['c'][:,0]!=I['cabelo']; f_=r['f'][ok[r['f'][:,0]]]; vv=r['v']; 
    ks,inv=np.unique(np.round(vv*2e3).astype(np.int64),axis=0,return_inverse=True); inv=inv.ravel(); pv=np.zeros((len(ks),3)); ct=np.bincount(inv,minlength=len(ks))[:,None]; np.add.at(pv,inv,vv); pv/=ct; g=inv[f_]; g=g[(g[:,0]!=g[:,1])&(g[:,1]!=g[:,2])&(g[:,0]!=g[:,2])]
    s.setMesh(pv,g.astype(np.int32)); s.simplify_mesh(target_count=n,aggressiveness=7,verbose=0); v,f2,_=s.getMesh(); idx=np.where(ok)[0]; T1=cKDTree(vv[idx]); fc=v[f2].mean(1); fn=nrm(np.cross(v[f2[:,1]]-v[f2[:,0]],v[f2[:,2]]-v[f2[:,0]])); out={k:[] for k in ('v','n','u','j','w','c','ao')}; nn=normais(v,f2)
    d,i0=T1.query(fc,k=8); al=(r['n'][idx][i0]*fn[:,None]).sum(2); pick=idx[i0[np.arange(len(fc)),np.argmin(d-al*.02,1)]]; lay=r['c'][pick] # cada triangulo pega a camada do vizinho mais proximo
    for k in range(3):
        p=v[f2[:,k]]; dd,ii=T1.query(p,k=10); m=(r['c'][idx][ii]==lay[:,None]).all(2); du=np.linalg.norm(r['u'][idx][ii]-r['u'][pick][:,None],axis=2); sc=dd+np.where(m,0,9)+np.minimum(du,.6)*.04; q=idx[ii[np.arange(len(p)),sc.argmin(1)]]; bad=~m.any(1); q=np.where(bad,pick,q); out['v'].append(p);out['n'].append(nn[f2[:,k]])
        for a in ('u','j','w','ao'): out[a].append(r[a][q])
        out['c'].append(lay)
    R9={k:np.stack(a,1).reshape((-1,)+a[0].shape[1:]) for k,a in out.items()}; key=np.concatenate([np.round(R9['v']*1e4),np.round(R9['u']*1e3),R9['c']],1).astype(np.int64); _,ia,ib=np.unique(key,axis=0,return_index=True,return_inverse=True); return {**{k:a[ia] for k,a in R9.items()},'f':ib.ravel().reshape(-1,3)}
G9={}
def base_calca(s=2): pano('la',s,(ybr<1.0)&(ybr>.30),lambda v:.011+.007*np.sin(v[:,1]*38+v[:,0]*9),1.6)
perna=lambda n=0:None
# ---------- aldeao: tunica, calca, gorro ----------
cabeca('b'); pescoco(); luva(); base_calca(); bota(.34); tronco('la',1,.020,manga=1); saia('la',1,1.0,.60,.245,9,.020,.022); cinto('couro',3); capuzCaido('la',6); barrete('la',6); manga('la',1,.062,.056,.80); G9['aldeao']=fecha('aldeao')
# ---------- aldeao de capuz e manto comprido ----------
cabeca('c'); luva(); bota(.2); tronco('la',2,.018,manga=1); saia('la',2,1.0,.16,.30,10,.026); cinto('couro',3); capuzUp('la',1,'c'); manto('la',1,.14,1.95,.050); manga('la',2,.066,.088,.94); G9['viajante']=fecha('viajante')
# ---------- aldea: vestido, avental, lenco ----------
q=cabeca('fem1'); luva(); bota(.18); tronco('la',1,.016,1.44,manga=1); saia('la',1,1.03,.07,.34,12,.030,.018,48,12); EIXO_=V(0,.7,.01); folha(nome('la',2),lambda a,b:(lambda an,y:V(np.sin(an)*(RTq(.93,an)+.032+(.33-RTq(.93,an))*(b**.82)*.96+.012*b),y,.01+np.cos(an)*(RTq(.93,an)+.036+(.33-RTq(.93,an))*(b**.82)*.98+.02*b)*.94))((a-.5)*1.25,1.02-.72*b),8,9,pesoSaia(1.03,.30),.8,1.2,.003,0); cinto('la',2,.99,.045,.030); lenco(); manga('la',1,.060,.054,.62); capuzCaido('la',2); G9['aldea']=fecha('aldea')
# ---------- nobre: casaco brocado comprido, gola de pele, chapeu ----------
cabeca('a'); luva('couro',3); base_calca(2); bota(.42); tronco('brocado',1,.024,manga=1,esc=2.6); saia('brocado',1,1.0,.34,.30,8,.022,.030,44,10,8,3); golaPele(); anel('pelo',6,lambda a,t:(lambda q,k:V(np.sin(a)*(.302+.022*np.cos(k))*(1+.10*np.cos(2*a)),.345+.024*np.sin(k),.01+np.cos(a)*(.302+.022*np.cos(k))*(1+.10*np.cos(2*a))*.92))(0,t*2*np.pi),36,5,pesoSaia(1.0,.34),6,.4); cinto('couro',3,.965,.055,.042); anel('aco',4,lambda a,t:(lambda fr:V(np.sin(a)*(.150+.006*np.cos(t*6.28)),1.475-.175*fr+.007*np.sin(t*6.28),.0+np.cos(a)*(.150+.006*np.cos(t*6.28)+.012*fr)))(np.exp(-(a/.62)**2)),40,4,pTr,6,.1); chapeu(); manga('brocado',1,.070,.110,.80); manto('la',6,.30,1.55,.075); G9['nobre']=fecha('nobre')
# ---------- dama: vestido de brocado, cabelo preso, veu e diadema ----------
q=cabeca('fem2'); luva(); bota(.15); tronco('brocado',1,.015,1.40,manga=1,esc=2.6); saia('brocado',1,1.05,.03,.42,13,.036,.014,54,13,10,4); EIXO_=V(0,.7,.01); folha(nome('la',6),lambda a,b:(lambda an,y:V(np.sin(an)*(RTq(.93,an)+.024+(.42-RTq(.93,an))*(b**.82)*.98),y,.01+np.cos(an)*(RTq(.93,an)+.030+(.42-RTq(.93,an))*(b**.82)*1.0+.01)*.94))((a-.5)*.62*(1+b*.4),1.04-.98*b),5,11,pesoSaia(1.05,.30),.5,1.6,.003,0); cinto('aco',4,1.0,.030,.026); manga('brocado',1,.062,.120,.92,.012); anel('aco',4,lambda a,t:V(np.sin(a)*(.112+.004*np.cos(t*6.28)),1.765+.012*np.cos(a)+.006*np.sin(t*6.28),.008+np.cos(a)*(.121+.004*np.cos(t*6.28))),28,4,lambda P:fixo(len(P),('Head',1.)),3,.1); manto('la',6,.62,1.0,.060,14,9); golaPele(); G9['dama']=fecha('dama')
# ---------- soldado: elmo, cota de malha, tabardo com a arvore, ombreiras, grevas ----------
cabeca('b'); luva('couro',3); base_calca(2); bota(.40); pano('malha',4,(ybr>.95)&(ybr<1.47)&(~ehMao),lambda v:.016+.004*np.sin(v[:,1]*40),3.2); saia('malha',4,1.0,.60,.232,7,.012,.018,36,6,9,3.4); EIXO_=V(0,1.2,.01)
for c0,l in ((0,1),(np.pi,1)):
    folha(nome('tabardo',1),lambda a,b,c0=c0:(lambda an:T3(1.445-.10*np.exp(-(an/.5)**2)*(c0==0)-(.485)*b,an+c0,.030+.004*np.sin(b*22+an*3)))((a-.5)*1.95),12,12,pTr,.98,1.,.003,0)
    folha(nome('la',1),lambda a,b,c0=c0:(lambda an:V(np.sin(an+c0)*(RTq(.94,an+c0)+.060+.085*b+.012*np.sin(an*8)*b),.965-.47*b,.01+np.cos(an+c0)*(RTq(.94,an+c0)+.060+.085*b+.012*np.sin(an*8)*b)))((a-.5)*2.5),12,8,pesoSaia(1.0,.45),1.6,.8,.003,0)
cinto('couro',3,.955,.055,.050); ombreiras(1.02); bracadeiras(); grevas(); elmo(); G9['soldado']=fecha('soldado')
# ---------- elfo e elfa: cabelo prateado, orelhas, couro verde, manto e aljava ----------
for nm,cb in (('elfo','a'),('elfa','fem3')):
    q=cabeca(cb); luva(); base_calca(2); bota(.46); tronco('la',2,.013,manga=1); pano('couro',1,(ybr>.95)&(ybr<1.43)&(~ehMao)&(~ehBraco)&(~ehAnte),lambda v:.026+.0*v[:,0],2.2); saia('la',1,1.0,.42,.27,9,.020,.026,40,9); cinto('couro',3,.96,.05,.044); bracadeiras('couro',3); ombreiras(.94,'couro',1,2); capuzCaido('la',6); manto('la',6,.20,2.0,.060); fios(q,couroCab(.070,1.755),lambda p:(p[1]-1.33)*1.0+.08*ss(1.70,1.80,p[1]),longo,.044,9,.0135,seed=4,solto=.055); orelhas(q,'cabA' if cb=='a' else cb); aljava(); G9[nm]=fecha(nm)
# ---------- texturas ----------
N=512; rg=np.random.default_rng(8); Z='/home/claude/emmerichluiz/zecker/'
def ru(f,o=4,sd=0,s=N):
    r=np.random.default_rng(sd+50); a=1;t=0;q=np.zeros((s,s))
    for _ in range(o): g=r.random((f,f)); y,x=np.mgrid[0:s,0:s]*f/s; q+=a*ndi.map_coordinates(g,[y,x],order=3,mode='grid-wrap'); t+=a; a*=.5; f*=2
    q/=t; return (q-q.min())/(q.max()-q.min())
def nor(h,f): gx=(np.roll(h,-1,1)-np.roll(h,1,1))*f; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*f; l=1/np.sqrt(gx*gx+gy*gy+1); return np.stack([-gx*l*.5+.5,gy*l*.5+.5],-1)
ab=lambda f:np.asarray(Image.open(f).convert('RGB').resize((N,N),3)).astype(float)/255
def imgGlb(f,k): g=G(f); b=g.J['bufferViews'][g.J['images'][k]['bufferView']]; return np.asarray(Image.open(io.BytesIO(g.B[b.get('byteOffset',0):b.get('byteOffset',0)+b['byteLength']])).convert('RGB').resize((N,N),3)).astype(float)/255
K9='/home/claude/kemet/t/'; T9={}; y,x=np.mgrid[0:N,0:N]
def fot(n,c,nm,r): T9[n]=(np.dstack([c,np.ones((N,N))]),np.dstack([nm[...,:2],np.full((N,N),r)]))
fot('pele',ab(K9+'corpo_h.webp'),ab(K9+'corpo_h_n.webp'),.62)
for n,k in (('cabA','a'),('cabB','b'),('cabC','c'),('cabD','d')): fot(n,ab(K9+f'cab_h{k}.webp'),ab(K9+f'cab_h{k}_n.webp'),.60)
for n,s in (('fem1','s1'),('fem2','s2'),('fem3','s3')): c=imgGlb(Z+f'c/{s}.glb',2); fot(n,c,imgGlb(Z+f'c/{s}.glb',3),.58)
fi=((x//2+y//2)%2)*.16+.5*np.abs(np.sin(x*np.pi/4))*.25+.5*np.abs(np.sin(y*np.pi/4))*.25; g=ru(5,5,1); d=ru(3,4,2); c=(.50+.38*fi+.16*(ru(120,2,3)-.5))*(.62+.55*g); c=np.clip(c,0,1); T9['la']=(np.dstack([c*1.02,c,c*.97,np.ones((N,N))]),np.dstack([nor(fi*.35+d*7+ru(9,3,4)*2.2,1.6),.86+.1*g]))
u=(x/N*4)%1-.5; v=(y/N*4)%1-.5; off=((y//(N//4))%2)*.5; u=((x/N*4+off)%1)-.5; r=np.hypot(u,v*.8); a=np.arctan2(v,u); fl=(r<.20+.10*np.abs(np.cos(a*3)))&(r>.07)|(r<.045)|((np.abs(r-.40)<.018)&(np.abs(np.cos(a*2))>.35)); fl=ndi.gaussian_filter(fl.astype(float),1.3); c0=(.40+.22*fi)*(.7+.4*g); our=np.array([.80,.60,.27]); c=c0[...,None]*(1-fl[...,None])+our*(.55+.5*fi)[...,None]*fl[...,None]; T9['brocado']=(np.dstack([c,np.ones((N,N))]),np.dstack([nor(fi*.3+fl*.6+d*6,1.4),.82-.26*fl]))
g2=np.abs(ru(12,4,11)-.5)*2; g3=ru(4,5,12); c=(.42+.45*g2*g3+.3*g3); T9['couro']=(np.dstack([c,c*.97,c*.93,np.ones((N,N))]),np.dstack([nor(g2*.9+ru(60,2,13)*.35,1.3),.46+.25*g3]))
ri=np.zeros((N,N)); r9=np.random.default_rng(2)
for _ in range(420): X,Y=r9.random(2)*N; an=r9.uniform(0,6.28); t=np.arange(int(r9.uniform(20,130))); ri[(Y+np.sin(an)*t).astype(int)%N,(X+np.cos(an)*t).astype(int)%N]=r9.uniform(.3,1)
am=ru(9,4,21); c=(.56+.25*ru(4,5,22))*(.72+.36*am)+ndi.gaussian_filter(ri,.6)*.25; fe=ss(.62,.80,ru(7,5,23)); c=np.dstack([c,c,c*1.02]); c=c*(1-fe[...,None]*.7)+np.array([.30,.20,.13])*fe[...,None]*.7; T9['aco']=(np.dstack([np.clip(c,0,1),np.ones((N,N))]),np.dstack([nor(am*1.1+ndi.gaussian_filter(ri,.8)*.5,1.2),.28+.24*ru(20,3,24)+.35*fe]))
ms=np.zeros((N,N)); pz=N//24
for oy in range(2):
    U=((x+oy*pz/2)%pz)/pz-.5; W=((y+oy*pz/2)%pz)/pz-.5; q=np.hypot(U,W*1.1); ms=np.maximum(ms,np.exp(-((q-.36)/.10)**2)*(.75+.25*np.sin(np.arctan2(W,U)+oy*3)))
c=.10+.62*ms*(.7+.4*g); T9['malha']=(np.dstack([c,c,c*1.02,np.ones((N,N))]),np.dstack([nor(ndi.gaussian_filter(ms,.7),3.2),.62-.28*ms]))
pl=ndi.gaussian_filter(np.random.default_rng(5).random((N,N)),(7,1.0),mode='wrap'); pl=(pl-pl.min())/(pl.max()-pl.min()); tu=ru(14,3,31); c=(.30+.75*ss(.30,.72,pl))*(.55+.6*tu); T9['pelo']=(np.dstack([c,c*.96,c*.90,np.ones((N,N))]),np.dstack([nor(pl*3+tu*3,2.4),np.full((N,N),.95)]))
fz=np.asarray(Image.open('/home/claude/dragao/t/fios.webp').convert('RGBA').resize((N,N),3)).astype(float)/255; l=fz[...,:3].max(-1); l=l/max(.01,np.percentile(l[fz[...,3]>.4],90)); T9['cabelo']=(np.dstack([l,l,l,fz[...,3]]),np.dstack([np.full((N,N,2),.5),np.full((N,N),.46)]))
at=np.asarray(Image.open('/home/claude/dragao/t/c_atlas.webp').convert('RGB')).astype(float)/255; em=at[512:,:512]; ouM=ss(.25,.42,em[...,1]); ouM[:, :60]=0; ouM[:, 452:]=0; c0=(.52+.3*fi)*(.66+.5*g); c=c0[...,None]*(1-ouM[...,None])+np.array([.78,.58,.27])*(.6+.5*fi)[...,None]*ouM[...,None]; bd=((x<16)|(x>N-17)|(y>N-20)); c[bd]=np.array([.70,.52,.24])*(.6+.5*fi[bd])[:,None]; T9['tabardo']=(np.dstack([c,np.ones((N,N))]),np.dstack([nor(fi*.35+ouM*.8+d*6,1.6),.86-.25*ouM]))
for t,k in (('gente',0),('gente_n',1)):
    im=np.concatenate([np.clip(T9[n][k],0,1) for n in LAY],0); Image.fromarray((im*255).astype(np.uint8)).save(f'/home/claude/dragao/t/{t}.webp',quality=88 if k==0 else 90,exact=True)
# ---------- arquivo: cm, z para cima, como o corpo dos zumbis do Zecker (para as feridas servirem sem mudança) ----------
blob=b''; idx={}
for nm,r in G9.items():
    idx[nm]=[]
    for q in (r,leve(r,2600)):
        v=np.stack([q['v'][:,0],-q['v'][:,2],q['v'][:,1]],1)*100; n_=np.stack([q['n'][:,0],-q['n'][:,2],q['n'][:,1]],1); w8=np.round(q['w']*255).astype(int); w8[np.arange(len(w8)),w8.argmax(1)]+=255-w8.sum(1); c4=np.concatenate([q['c'],np.round(q['ao']*255).astype(int)[:,None],np.zeros((len(v),1),int)],1); d={}; f=q['f'][:,::1]
        for k,a in (('p',v.astype('<f4')),('n',np.round(np.clip(n_,-1,1)*127).astype('i1')),('u',q['u'].astype('<f4')),('j',q['j'].astype(np.uint8)),('w',w8.astype(np.uint8)),('c',c4.astype(np.uint8)),('i',f.astype('<u2') if len(v)<65536 else 1/0)): blob+=b'\0'*(-len(blob)%4); d[k]=[len(blob),int(a.size),a.dtype.str[1:]]; blob+=a.tobytes()
        idx[nm].append(d); print(nm,len(v),len(f))
hd=json.dumps({'gente':idx,'camadas':LAY}).encode(); hd+=b' '*(-len(hd)%4); open('/home/claude/dragao/m/gente.bin','wb').write(np.uint32(len(hd)).tobytes()+hd+blob); print(len(blob)//1024,'KB')
