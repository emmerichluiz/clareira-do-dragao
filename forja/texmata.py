# pilha de texturas da floresta: cor com sombra das frestas embutida; relevo xy + altura
import numpy as np, glob
from PIL import Image
from scipy import ndimage as ndi
R='/home/claude/fora/game-forge/assets/textures/'; N=1024; T='/home/claude/dragao/t/'
def ab(p): return np.asarray(Image.open(p).convert('RGB').resize((N,N),3)).astype(float)/255
def pega(n):
    fs=glob.glob(R+n+'/*'); c=[f for f in fs if 'diff' in f.lower() or 'color' in f.lower()][0]; k=[f for f in fs if 'nor' in f.lower()][0]; return ab(c),ab(k)
def altura(nm): # integra o relevo por Fourier
    x=nm[...,0]*2-1; y=nm[...,1]*2-1; z=np.maximum(nm[...,2]*2-1,.25); p=-x/z; q=y/z; u=np.fft.fftfreq(N)[None,:]*2*np.pi; v=np.fft.fftfreq(N)[:,None]*2*np.pi; d=u*u+v*v; d[0,0]=1; H=(-1j*u*np.fft.fft2(p)-1j*v*np.fft.fft2(q))/d; H[0,0]=0; H*=(1-np.exp(-(d/(2*np.pi*2.2/N)**2))); h=np.real(np.fft.ifft2(H)); a,b=np.percentile(h,[1,99]); return np.clip((h-a)/(b-a),0,1)
def cav(h,s): g=ndi.gaussian_filter(h,s,mode='wrap'); d=h-g; return np.clip(.5+d/(2.6*d.std()+1e-6)*.5,0,1)
lum=lambda c:c@np.array([.3,.59,.11])
def faz(c,nm,sat=1.,ct=1.,oc=.6,med=None,forca=1.,h=None):
    h=altura(nm) if h is None else h; o=cav(h,5)*.5+cav(h,18)*.5; o=1-oc*(1-np.clip(o*1.7,0,1)); l=lum(c); m=ndi.gaussian_filter(l,90,mode='wrap'); l2=np.clip(l/np.maximum(m,.05)*l.mean(),0,1.5); k=l.mean(); l3=np.clip(k*np.power(np.maximum(l2/k,1e-3),ct),0,1.4)*o; cc=np.maximum(0,l3[...,None]+(c-l[...,None])/np.maximum(l,.05)[...,None]*l3[...,None]*sat)
    if med: cc*=med/lum(cc).mean()
    n=nm.copy(); xy=(n[...,:2]*2-1)*forca; n2=np.clip(xy*.5+.5,0,1); return np.clip(cc,0,1),np.dstack([n2,h])
def geada(): # samambaias de gelo, repetem nas bordas
    r=np.random.default_rng(7); im=np.zeros((N,N))
    def risco(x,y,a,L,w,nv):
        n=int(L); t=np.arange(n); cur=r.normal(0,.0022); xs=x+np.cumsum(np.cos(a+cur*t)); ys=y+np.cumsum(np.sin(a+cur*t)); f=w*(1-t/n)**.7; np.maximum.at(im,(ys.astype(int)%N,xs.astype(int)%N),f)
        if nv<3:
            pas=(17,9,99)[nv-1] if nv>0 else 24; k=int(r.integers(4,12))
            while k<n-3:
                for s in (-1,1):
                    if r.random()<.86: risco(xs[k],ys[k],a+cur*k+s*(1.0+r.normal(0,.06)),min(L*(.42 if nv==0 else .30),200)*(1-k/n)**.8*r.uniform(.6,1.1)+3,w*.72,nv+1)
                k+=int(pas*r.uniform(.6,1.4))
    for i in range(16): risco(r.random()*N,r.random()*N,r.random()*6.28,r.uniform(260,520),1.,0)
    g=np.maximum(ndi.gaussian_filter(im,.7,mode='wrap')*1.9,ndi.gaussian_filter(im,3,mode='wrap')*1.6); ru=ndi.gaussian_filter(r.random((N,N)),1.2,mode='wrap'); ru=(ru-ru.min())/(ru.max()-ru.min()); return np.clip(g+ru*.12,0,1)
L=[]
c,n=pega('forest_leaves_02'); L.append(faz(c,n,.80,1.35,.72,.20,1.2))
c,n=pega('Ground068'); L.append(faz(c,n,.75,1.3,.6,.17,1.2))
c,n=pega('forest_ground_04'); L.append(faz(c,n,.85,1.5,.75,.16,1.35))
c=ab(T+'lama.webp'); n=ab(T+'lama_n.webp'); L.append(faz(c,n,1.,1.35,.7,.15,1.25))
c,n=pega('mossy_cobblestone'); L.append(faz(c,n,.65,1.35,.75,.26,1.2))
c,n=pega('bark_brown_02'); L.append(faz(c,n,.80,1.75,.90,.26,1.5))
c,n=pega('rock_boulder_dry'); L.append(faz(c,n,.35,1.7,.80,.34,1.4))
c,n=pega('Rock063'); L.append(faz(c,n,.62,1.5,.85,.24,1.35))
g=geada(); L.append((np.dstack([g]*3),np.dstack([np.full((N,N,2),.5),g])))
Image.fromarray((np.concatenate([a for a,_ in L])*255).astype(np.uint8)).save(T+'mata.webp',quality=86); Image.fromarray((np.concatenate([b for _,b in L])*255).astype(np.uint8)).save(T+'mata_n.webp',quality=88)
W=Image.new('RGB',(9*220,440)); [W.paste(Image.fromarray((q*255).astype(np.uint8)).resize((218,218)),(i*220,j*220)) for i,p in enumerate(L) for j,q in enumerate(p)]; W.save('/tmp/tx.png')
