# texturas da cidade: cada pedra recebe um recorte proprio de rocha fotografada; relevo vira normal
import numpy as np, os
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi
from numba import njit
N=1024; rng=np.random.default_rng(11); Z='/home/claude/emmerichluiz/zecker/t/'
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def foto(n,s=N): return (np.asarray(Image.open(Z+n+'.webp').convert('RGB').resize((s,s),3)).astype(np.float32)/255)**2.2
def lum(a): return a@np.array([.3,.59,.11],np.float32)
def ruido(f,oct=4,s=N,p=.5,sd=0):
    r=np.random.default_rng(sd+900); o=np.zeros((s,s),np.float32); a=1;t=0
    for k in range(oct):
        g=r.random((f,f)).astype(np.float32); y,x=np.mgrid[0:s,0:s]*f/s; o+=a*ndi.map_coordinates(g,[y,x],order=3,mode='grid-wrap'); t+=a; a*=p; f*=2
    o/=t; return (o-o.min())/(o.max()-o.min())
rocha=(np.asarray(Image.open('/home/claude/dragao/t/rocha.webp').convert('RGB').resize((N,N),3)).astype(np.float32)/255)**2.2
rl=lum(rocha); rl=rl/ndi.gaussian_filter(rl,60,mode='wrap')
def recorte(idn,n,base,esc=1.):  # fotografia com deslocamento por pedra
    off=rng.integers(0,N,(n,2)); y,x=np.mgrid[0:N,0:N]; sg=rng.choice([-1,1],(n,2)); return base[(y*sg[idn,0]+off[idn,0])%N,(x*sg[idn,1]+off[idn,1])%N]
@njit
def vor(P,I,wx,wy,N,ax,ay):
    n=len(P); d1=np.empty((N,N),np.float32); d2=np.empty((N,N),np.float32); id_=np.empty((N,N),np.int32)
    G=24; cel=[[0]*0 for _ in range(1)]
    for y in range(N):
        for x in range(N):
            px=(x+wx[y,x])/N; py=(y+wy[y,x])/N; a=9.;b=9.;k=0
            for i in range(n):
                dx=px-P[i,0]; dx-=np.round(dx); dy=py-P[i,1]; dy-=np.round(dy); d=np.sqrt((dx*ax)**2+(dy*ay)**2)
                if d<a: b=a;a=d;k=i
                elif d<b: b=d
            d1[y,x]=a;d2[y,x]=b;id_[y,x]=k
    return d1,d2,id_
def dist_borda(idn): # distancia (px) ate outra pedra
    b=(idn!=np.roll(idn,1,0))|(idn!=np.roll(idn,1,1))|(idn!=np.roll(idn,-1,0))|(idn!=np.roll(idn,-1,1)); t=np.tile(~b,(3,3)); return ndi.distance_transform_edt(t)[N:2*N,N:2*N].astype(np.float32)
def fiadas(hs,wmin,wmax,wob): # alvenaria em fiadas irregulares
    hs=np.array(hs,float); ys=np.r_[0,np.cumsum(hs/hs.sum())]*N; wx=(ruido(9,3,sd=1)-.5)*wob+(ruido(40,2,sd=5)-.5)*wob*.5; wy=(ruido(9,3,sd=2)-.5)*wob+(ruido(40,2,sd=6)-.5)*wob*.5
    y,x=np.mgrid[0:N,0:N]; Y=(y+wy)%N; X=(x+wx)%N; L=np.searchsorted(ys,Y,side='right')-1; idn=np.zeros((N,N),int); n=0
    for j in range(len(hs)):
        w=[]; 
        while sum(w)<1: w.append(rng.uniform(wmin,wmax))
        w=np.array(w)/sum(w); c=np.r_[0,np.cumsum(w)]*N; o=rng.uniform(0,N); m=L==j; idn[m]=n+np.clip(np.searchsorted(c,(X[m]+o)%N,side='right')-1,0,len(w)-1); n+=len(w)
    return idn,n
def pedras(idn,n,junta,arred,cor,var,fundo,rel=1.,sujo=.5,musgo=.3):
    d=dist_borda(idn); d=d+(ruido(60,3,sd=8)-.5)*5; dom=ss(junta*.6,junta+arred,d); tom=rng.normal(1,var,n)[idn]; mat=rng.normal(0,.012,(n,3))[idn]; f=recorte(idn,n,rl); f=np.clip(f,.25,2.6)
    incl=rng.normal(0,.35,(n,2)); y,x=np.mgrid[0:N,0:N]; alt=rng.uniform(.75,1.,n)[idn]; h=dom*alt*(.80+.20*np.clip(f,.4,1.6)/1.6); h=h*rel+(1-dom)*.10*ruido(90,2,sd=4)
    c=np.array(cor)*tom[...,None]*(1+mat)*(.42+.58*f[...,None]); c*=(.55+.45*ss(0,junta+arred*2.2,d))[...,None]; g=ruido(5,5,sd=3); c*=(1-sujo*.55*ss(.45,.8,g))[...,None]; fc=np.array(fundo)*(.6+.8*ruido(120,3,sd=9))[...,None]; c=fc*(1-dom[...,None])+c*dom[...,None]
    mg=ss(.55,.75,ruido(6,5,sd=14)*.75+.35*(1-dom))*musgo; c=c*(1-mg[...,None])+np.array([.050,.062,.022])*(.5+ruido(200,2,sd=15))[...,None]*mg[...,None]; return c,h,.62+.33*ruido(30,3,sd=16)
def normal(h,f):
    gx=(np.roll(h,-1,1)-np.roll(h,1,1))*f; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*f; l=1/np.sqrt(gx*gx+gy*gy+1); return np.stack([-gx*l*.5+.5,gy*l*.5+.5],-1)  # v cresce para cima
saida={}
def grava(n,c,h,r,f=9.):
    h=(h-h.min())/(h.max()-h.min()+1e-6); c=np.clip(c,0,1)**(1/2.2); a=Image.fromarray((np.dstack([c])*255).astype(np.uint8)); a.save(f'../dragao/t/c_{n}.webp',quality=86); nn=normal(ndi.gaussian_filter(h,.7,mode='wrap'),f); m=np.dstack([nn[...,0],nn[...,1],h]); Image.fromarray((np.clip(m,0,1)*255).astype(np.uint8)).resize((512,512),3).save(f'../dragao/t/c_{n}_n.webp',quality=90); saida[n]=a
# 0 muro irregular
i,n=fiadas(rng.uniform(.7,1.5,11),.10,.27,26); c,h,r=pedras(i,n,1.5,9,(.235,.215,.185),.20,(.030,.027,.023),musgo=.14); grava('muro',c,h,r,11)
# 1 cantaria da muralha
i,n=fiadas(rng.uniform(.85,1.2,8),.15,.30,12); c,h,r=pedras(i,n,1,7,(.225,.215,.195),.15,(.034,.031,.027),sujo=.7,musgo=.12); grava('canto',c,h,r,9)
# 2 pedra lisa
g=ruido(6,5,sd=21); c=np.array([.25,.235,.21])*(.4+.6*rl[...,None])*(.65+.55*g[...,None]); grava('pedra',c,rl*.5+g*.5,g,5)
# 3 reboco velho: manchas, trincas, falhas que mostram a alvenaria
cm=foto('cimento'); l=lum(cm); l/=l.mean(); g=ruido(4,6,sd=31); i,n=fiadas(rng.uniform(.7,1.4,12),.10,.24,24); c0,h0,_=pedras(i,n,2,9,(.21,.18,.145),.17,(.035,.031,.025),musgo=0); fa=ss(.63,.67,g+.10*ruido(50,3,sd=33)-.05); tr=np.abs(ruido(7,5,sd=34)-.5); tr=ss(.010,.002,tr)*ss(.45,.6,ruido(5,3,sd=35)); esc=ruido(3,5,sd=36); y=np.mgrid[0:N,0:N][0]; esq=ruido(40,3,sd=37)
c=np.array([.36,.29,.205])*(.55+.45*l[...,None])*(.55+.65*esc[...,None])*(.86+.28*esq[...,None]); c*=(1-.6*tr)[...,None]; c*=(1-.45*ss(.55,.63,g)*(1-fa))[...,None]; c=c*(1-fa[...,None])+c0*fa[...,None]*.9; h=(.80+.08*l+.05*esq-.25*tr)*(1-fa)+h0*.62*fa; grava('reboco',c,h,None,8)
# 4 viga, 5 tabua
t=foto('tronco'); l=lum(t); m=ndi.gaussian_filter(l,40,mode='wrap'); k=l/m; c=np.array([.092,.066,.045])*np.clip(k,.2,2.2)[...,None]*(.7+.6*ruido(5,4,sd=41))[...,None]; grava('viga',c,np.clip(k,.2,1.7),None,7)
t=foto('madeira'); l=lum(t); k=l/ndi.gaussian_filter(l,50,mode='wrap'); x=np.mgrid[0:N,0:N][1]; pr=x//(N//7); tom=rng.uniform(.6,1.25,9)[pr]; fr=np.minimum(x%(N//7),(N//7)-x%(N//7)); jt=ss(1,7,fr); c=np.array([.150,.108,.072])*np.clip(k,.25,2.)[...,None]*tom[...,None]*(.2+.8*jt)[...,None]*(.65+.6*ruido(6,4,sd=43))[...,None]; grava('tabua',c,np.clip(k,.3,1.6)*.35+jt*.6,None,8)
# 6 telhado: telhas de madeira/ardosia em fiadas, pontas gastas
nf=12; c=np.zeros((N,N,3)); h=np.zeros((N,N)); y,x=np.mgrid[0:N,0:N]; fw=N/nf; wob=(ruido(12,3,sd=51)-.5)*14; Y=(y+wob*.6)%N; L=(Y//fw).astype(int)%nf; idn=np.zeros((N,N),int); n0=0; ex=np.zeros((N,N))
for j in range(nf):
    w=rng.uniform(.6,1.4,15); w/=w.sum(); cc=np.r_[0,np.cumsum(w)]*N; o=rng.uniform(0,N); m=L==j; X=(x[m]+o+wob[m]*.3)%N; q=np.clip(np.searchsorted(cc,X,side='right')-1,0,14); idn[m]=n0+q; ex[m]=np.minimum(X-cc[q],cc[q+1]-X); n0+=15
v=(Y%fw)/fw; cor=np.array([[.105,.098,.090],[.080,.076,.074],[.135,.115,.092],[.090,.090,.092],[.120,.095,.070]])[rng.integers(0,5,n0)][idn]; pt=rng.uniform(-.10,.0,n0)[idn]; f=np.clip(recorte(idn,n0,rl),.3,2.2); jt=ss(.5,4.5,ex); esc=ss(1.0,.90,v-pt*.5)*1.; som=ss(.0,.16,v)
fib=np.clip(recorte(idn,n0,(lambda l:l/ndi.gaussian_filter(l,40,mode='wrap'))(lum(foto('tronco')))),.3,2.); c=cor*rng.uniform(.65,1.35,n0)[idn][...,None]*(.35+.65*fib)[...,None]*(.25+.75*jt)[...,None]*(.30+.70*som)[...,None]*(1.0+.35*ss(.75,.95,v))[...,None]; mg=ss(.60,.80,ruido(5,5,sd=55))*.42; c=c*(1-mg[...,None])+np.array([.058,.070,.026])*(.5+ruido(220,2,sd=56))[...,None]*mg[...,None]; h=(.25+.75*v)*jt*(.85+.15*fib/2)+rng.uniform(0,.16,n0)[idn]; grava('telha',c,h,None,8)
# 7 calcamento: lajes irregulares
P=[]; 
while len(P)<92:
    q=rng.random(2); r=.076
    if all(np.hypot(*(lambda d:d-np.round(d))(q-p))>r for p in P): P.append(q)
    elif rng.random()<.0006: break
P=np.array(P,np.float64); wx=((ruido(8,4,sd=61)-.5)*56).astype(np.float32); wy=((ruido(8,4,sd=62)-.5)*56).astype(np.float32); _,_,i=vor(P,None,wx,wy,N,1.,1.18); c,h,r=pedras(i,len(P),2.5,12,(.215,.200,.178),.19,(.030,.026,.021),sujo=.45,musgo=.22); grava('laje',c,h,r,11)
# 8 atlas: vidro com chumbo, porta, estandarte da arvore, estandarte da torre (2x2)
M=512; at=np.zeros((N,N,3)); ah=np.zeros((N,N)); 
def bloco(fx,fy,c,h): at[fy*M:fy*M+M,fx*M:fx*M+M]=c; ah[fy*M:fy*M+M,fx*M:fx*M+M]=h
yy,xx=np.mgrid[0:M,0:M]; a=((xx+yy)%64); b=((xx-yy)%64); ch=np.minimum(np.minimum(a,64-a),np.minimum(b,64-b)); ce=((xx+yy)//64)*31+((xx-yy)//64)*17; tv=np.random.default_rng(5).uniform(.45,1.3,4001)[ce%4001]; vd=np.array([.035,.045,.048])*tv[...,None]; vd[ch<3.2]=(.018,.017,.016); bloco(0,0,vd,np.where(ch<3.2,1.,.5+.1*tv))
pt=np.asarray(saida['tabua']).astype(float)/255; pt=(pt**2.2)[::2,::2]*.85; hp=np.asarray(Image.open('../dragao/t/c_tabua_n.webp')).astype(float)[...,2]/255*.6; fe=np.zeros((M,M),bool)
for q in (70,250,430): fe|=(np.abs(yy-q)<17)&(xx<470-0.0*q)
pt[fe]=np.array([.030,.028,.027])*(.6+.8*ruido(60,3,M,sd=71)[fe])[:,None]; hp[fe]=.9
for q in (70,250,430):
    for k in range(9): m=np.hypot(yy-q,xx-(24+k*54))<6; pt[m]=(.065,.060,.055); hp[m]=1.
m=(np.hypot(yy-290,xx-440)<26)&(np.hypot(yy-290,xx-440)>19); pt[m]=(.08,.07,.055); hp[m]=1; bloco(1,0,pt,hp)
def pano(cor,des,fx,fy):
    im=Image.new('L',(M,M),0); des(ImageDraw.Draw(im)); d=np.asarray(im.filter(ImageFilter.GaussianBlur(1.2))).astype(float)/255; fio=.80+.12*((xx//2+yy//2)%2)+.25*(ruido(30,3,M,sd=81)-.5); g=ruido(5,4,M,sd=82); c=np.array(cor)*fio[...,None]*(.55+.7*g)[...,None]; o=np.array([.38,.255,.085])*fio[...,None]*(.6+.6*ruido(18,3,M,sd=83))[...,None]; ds=d*ss(.18,.42,ruido(26,4,M,sd=84)+.12); c=c*(1-ds[...,None])+o*ds[...,None]; bloco(fx,fy,c,.5+.2*fio+.3*d)
def arvore(D):
    D.rectangle((22,14,34,498),fill=255); D.rectangle((478,14,490,498),fill=255)
    def r(x,y,a,l,w,n):
        x2=x+np.cos(a)*l; y2=y-np.sin(a)*l; D.line((x,y,x2,y2),fill=255,width=max(2,int(w)))
        if n: [r(x2,y2,a+d,l*.74,w*.66,n-1) for d in (.52,-.48,.05)[:3 if n>2 else 2]]
        else: D.ellipse((x2-6,y2-6,x2+6,y2+6),fill=255)
    r(256,400,np.pi/2,96,20,4)
    for d in (-.9,-.45,.45,.9): D.line((256,392,256+np.sin(d)*92,430+np.cos(d)*26),fill=255,width=9)
def torre(D):
    D.rectangle((22,14,34,498),fill=255); D.rectangle((478,14,490,498),fill=255); D.polygon([(196,390),(206,200),(306,200),(316,390)],fill=255); D.rectangle((190,160,322,204),fill=255)
    for k in range(4): D.rectangle((190+k*37,130,190+k*37+22,164),fill=255)
    D.ellipse((238,250,274,286),fill=0); D.rectangle((238,268,274,316),fill=0); D.pieslice((226,330,286,400),180,360,fill=0); D.rectangle((226,364,286,392),fill=0)
    for k in range(3): D.arc((120+k*0,60-k*18,392,232-k*18),200+k*6,340-k*6,fill=255,width=7)
pano((.150,.018,.014),arvore,0,1); pano((.120,.014,.014),torre,1,1); grava('atlas',at,ah,None,7)
# 9 lona, 10 palha
y,x=np.mgrid[0:N,0:N]; fio=((x//3+y//3)%2)*.10+.85+.18*(ruido(200,2,sd=91)-.5); g=ruido(4,6,sd=92); dob=ruido(3,3,sd=93); mc=ss(.55,.75,ruido(5,5,sd=94)); c=np.array([.31,.225,.135])*fio[...,None]*(.5+.75*g)[...,None]*(1-.45*mc)[...,None]; grava('lona',c,fio*.2+dob*.8,None,10)
c=np.zeros((N,N),np.float32); im=Image.new('L',(N*1,N),20); D=ImageDraw.Draw(im); r9=np.random.default_rng(4)
for k in range(9000):
    X,Y=r9.random(2)*N; a=r9.normal(.5,.8); l=r9.uniform(30,110); v=int(r9.uniform(50,255)); 
    for ox in (-N,0,N):
        for oy in (-N,0,N): 
            if -120<X+ox<N+120 and -120<Y+oy<N+120: D.line((X+ox,Y+oy,X+ox+np.cos(a)*l,Y+oy+np.sin(a)*l),fill=v,width=int(r9.integers(2,5)))
p=np.asarray(im).astype(float)/255; c=np.array([.34,.25,.115])*(p[...,None]**1.1)*(.6+.6*ruido(6,4,sd=95))[...,None]; grava('palha',c,p,None,6)
im=Image.new('RGB',(6*340,2*340)); [im.paste(a.resize((336,336)),(k%6*340,k//6*340)) for k,a in enumerate(saida.values())]; im.save('/tmp/tc.png'); print(list(saida), sum(os.path.getsize('../dragao/t/'+f) for f in os.listdir('../dragao/t') if f.startswith('c_'))//1024)
