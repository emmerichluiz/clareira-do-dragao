# tecidos, bordados, couro, ouro e rostos dos quatro magos
import numpy as np, io, sys
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
sys.path.insert(0,'.'); from glb import *
N=1024; K='/home/claude/kemet/t/'; Z='/home/claude/emmerichluiz/zecker/'; GF='/home/claude/fora/game-forge/assets/textures/'
LAY=['pele','cabC','cabD','fem2','cabA','la','p0','p1','p2','p3','couro','ouro','cabelo']
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); y,x=np.mgrid[0:N,0:N]
def ru(f,o=4,sd=0,s=N):
    r=np.random.default_rng(sd+50); a=1;t=0;q=np.zeros((s,s))
    for _ in range(o): g=r.random((f,f)); yy,xx=np.mgrid[0:s,0:s]*f/s; q+=a*ndi.map_coordinates(g,[yy,xx],order=3,mode='grid-wrap'); t+=a; a*=.5; f*=2
    q/=t; return (q-q.min())/(q.max()-q.min())
def nor(h,f): gx=(np.roll(h,-1,1)-np.roll(h,1,1))*f; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*f; l=1/np.sqrt(gx*gx+gy*gy+1); return np.stack([-gx*l*.5+.5,gy*l*.5+.5],-1)
ab=lambda f,n=N:np.asarray(Image.open(f).convert('RGB').resize((n,n),Image.LANCZOS)).astype(float)/255
def imgGlb(f,k): g=G(f); b=g.J['bufferViews'][g.J['images'][k]['bufferView']]; o=b.get('byteOffset',0); return np.asarray(Image.open(io.BytesIO(g.B[o:o+b['byteLength']])).convert('RGB').resize((N,N),Image.LANCZOS)).astype(float)/255
def nitida(c,k=.8,s=2.): return np.clip(c+(c-ndi.gaussian_filter(c,(s,s,0)))*k,0,1)
T9={}
def rosto(n,c,nm): l=c@np.array([.3,.59,.11]); c=nitida(c,1.0,2.2); g=ndi.gaussian_filter(l,14); c=c*np.clip(1+(l-g)*1.6,.5,1.5)[...,None]; T9[n]=(np.clip(c,0,1),np.dstack([np.clip((nm[...,:2]-.5)*1.35+.5,0,1),np.full((N,N),.55)]))
rosto('pele',ab(K+'corpo_h.webp'),ab(K+'corpo_h_n.webp'))
for n,k in (('cabA','a'),('cabC','c'),('cabD','d')): rosto(n,ab(K+f'cab_h{k}.webp'),ab(K+f'cab_h{k}_n.webp'))
rosto('fem2',imgGlb(Z+'c/s2.glb',2),imgGlb(Z+'c/s2.glb',3))
# pano: trama cruzada, fios puxados, manchas e desgaste
tr=((x//2+y//2)%2)*.35+.35*np.abs(np.sin(x*np.pi/4))+.30*np.abs(np.sin(y*np.pi/4)); fx=ndi.gaussian_filter1d(np.random.default_rng(1).random((N,N)),14,axis=1,mode='wrap'); fy=ndi.gaussian_filter1d(np.random.default_rng(2).random((N,N)),14,axis=0,mode='wrap'); fx=(fx-fx.mean())/fx.std(); fy=(fy-fy.mean())/fy.std(); man=ru(4,6,1); vin=1-np.abs(2*ru(5,5,7)-1); vin=vin**5
base=np.clip((.40+.42*tr+.055*fx+.055*fy)*(.52+.72*man)*(1-.30*vin),0,1.2); T9['la']=(np.dstack([base*1.02,base,base*.98]),np.dstack([nor(tr*.42+fx*.10+fy*.10+man*9-vin*1.1,1.5),.90-.12*tr]))
# painel bordado: desenhado em metros, largura w e altura h
def painel(w,h,f):
    S=2600; im=Image.new('L',(int(w*S),int(h*S)),0); d=ImageDraw.Draw(im)
    def li(P,e=.0045): Q=[(p[0]*S,p[1]*S) for p in P]; d.line(Q,fill=255,width=max(2,int(e*S)),joint='curve'); [d.ellipse([a-e*S/2,b-e*S/2,a+e*S/2,b+e*S/2],fill=255) for a,b in (Q[0],Q[-1])]
    def esp(P,e=.0045): li(P,e); li([(w-a,b) for a,b in P],e)
    def arc(cx,cy,r,a0,a1,e=.0045,k=None,ry=None): t=np.linspace(a0,a1,40); q=[(cx+np.cos(a)*r*(1 if k is None else 1-k*i/39),cy+np.sin(a)*(ry or r)*(1 if k is None else 1-k*i/39)) for i,a in enumerate(t)]; return q
    def losa(cx,cy,a,b,cheio=False,e=.004): 
        P=[(cx,cy-b),(cx+a,cy),(cx,cy+b),(cx-a,cy)]; d.polygon([(p*S,q*S) for p,q in P],fill=255) if cheio else li(P+[P[0]],e)
    f(li,esp,arc,losa,d,S,w,h); m=np.asarray(im.resize((N,N),Image.LANCZOS)).astype(float)/255; return m
def moldura(li,w,h,ponta=0): 
    for o,e in ((.010,.0085),(.0235,.003)): li([(o,0),(o,h-o-ponta),(w/2,h-o),(w-o,h-o-ponta),(w-o,0)] if ponta else [(o,0),(o,h-o),(w-o,h-o),(w-o,0)],e)
def azul(li,esp,arc,losa,d,S,w,h):
    moldura(li,w,h); c=w/2; b=h-.20
    # rosa dos ventos
    for k,(r1,r2) in enumerate(((.105,.018),(.060,.016))):
        for i in range(4):
            a=i*np.pi/2+k*np.pi/4; p=(c+np.cos(a)*r1,b+np.sin(a)*r1*1.05); q0=(c+np.cos(a-.785)*r2,b+np.sin(a-.785)*r2); q1=(c+np.cos(a+.785)*r2,b+np.sin(a+.785)*r2); li([q0,p,q1],.0042); 
            if k==0: d.polygon([(t[0]*S,t[1]*S) for t in (q0,p,(c,b))],fill=255)
    li(arc(c,b,.052,0,6.29),.003); li(arc(c,b,.074,0,6.29),.0025); li(arc(c,b,.092,.35,1.22),.0035); li(arc(c,b,.092,1.92,2.8),.0035); li(arc(c,b,.092,-1.22,-.35),.0035); li(arc(c,b,.092,-2.8,-1.92),.0035)
    li([(c,b-.12),(c,.05)],.0045)
    for i in range(5): t=b-.165-i*.095; esp([(c,t),(c-.030,t-.030),(c-.030,t-.055),(c-.012,t-.075)],.0038); losa(c,t-.045,.010,.018,True)
    esp([(c-.045,b-.12),(c-.070,b-.16),(c-.070,.30),(c-.050,.27),(c-.050,.10)],.0035); esp(arc(c-.070,h-.045,.030,3.6,6.0),.0035); losa(c,h-.055,.012,.020,True); esp([(c-.02,h-.055),(c-.06,h-.075),(c-.085,h-.055)],.0035)
def rubro(li,esp,arc,losa,d,S,w,h):
    moldura(li,w,h,.05); c=w/2; b=h-.19; li([(c,h-.075),(c,.06)],.0055)
    # tridente em chama
    esp([(c,b+.05),(c-.045,b+.005),(c-.062,b-.05),(c-.040,b-.115),(c-.052,b-.165)],.0055); esp([(c-.062,b-.05),(c-.085,b-.085),(c-.078,b-.135)],.004); esp([(c,b-.02),(c-.026,b-.055),(c-.022,b-.105),(c-.034,b-.14)],.0042); d.polygon([(p*S,q*S) for p,q in ((c,b-.21),(c+.016,b-.15),(c,b-.115),(c-.016,b-.15))],fill=255)
    esp([(c-.052,b-.165),(c-.044,b-.190),(c-.058,b-.215)],.003); li(arc(c,b+.055,.022,0,6.29),.0035); losa(c,b+.055,.008,.012,True); esp([(c-.025,h-.09),(c-.055,h-.11),(c-.09,h-.105)],.004)
    for i in range(4): t=b-.27-i*.105; esp([(c,t),(c-.028,t-.022),(c-.040,t-.060),(c-.026,t-.080)],.0042); esp([(c-.028,t-.022),(c-.046,t-.012)],.003); losa(c,t-.055,.008,.020)
    esp([(c-.075,b-.20),(c-.090,b-.25),(c-.090,.08)],.003)
def roxo(li,esp,arc,losa,d,S,w,h):
    moldura(li,w,h,.06); c=w/2; b=h-.22
    for k,(a,q) in enumerate(((.050,.130),(.036,.098),(.018,.052))): losa(c,b,a,q,k==2,.0042)
    esp([(c-.05,b),(c-.082,b-.03),(c-.082,b-.10),(c-.052,b-.14),(c,b-.17)],.0045); esp([(c-.05,b),(c-.082,b+.03),(c-.075,b+.09),(c-.03,b+.13)],.0045); esp(arc(c-.066,b-.065,.018,0,5.2,k=.6),.003); esp(arc(c-.060,b+.062,.016,0,5.2,k=.6),.003)
    li([(c,b-.17),(c,.05)],.004)
    for i in range(5): t=b-.225-i*.095; losa(c,t,.014,.032,i%2==0); esp([(c-.014,t),(c-.040,t-.022),(c-.046,t-.055),(c-.030,t-.062)],.0036)
    esp([(c-.07,b-.19),(c-.07,.06)],.0028)
def branco(li,esp,arc,losa,d,S,w,h):
    moldura(li,w,h); c=w/2; b=h-.17; li([(c,h-.05),(c,.05)],.004)
    def vol(cx,cy,r,s,a0,g=1): esp([(cx+s*np.cos(a)*r*(1-.13*i/3),cy+np.sin(a)*r*(1-.13*i/3)) for i,a in enumerate(np.linspace(a0,a0+g*7.6,34))] if False else [(cx+np.cos(a)*r*np.exp(-.20*k),cy+np.sin(a)*r*np.exp(-.20*k)) for k,a in enumerate(np.linspace(a0,a0+g*8.2,40)) for k in [k*.22]],.0042)
    for t,r in ((b+.05,.040),(b-.055,.050),(b-.175,.040),(b-.285,.036),(b-.385,.032),(b-.475,.028)): vol(c-.052,t,r,1,.2,-1); esp([(c,t+.075),(c-.022,t+.048),(c-.016,t+.012)],.004); losa(c,t+.02,.007,.016,True)
    for t in (b-.005,b-.115,b-.235,b-.34): esp([(c,t),(c-.030,t-.026),(c-.075,t-.018)],.0032); esp([(c-.078,t-.018),(c-.090,t-.034),(c-.084,t-.010),(c-.078,t-.018)],.003)
    li(arc(c,b-.02,.014,0,6.29),.0035)
fios=np.abs(np.sin((x+y*.35)*np.pi/3.)); our=np.array([.92,.66,.29])
for i,f in enumerate((azul,rubro,roxo,branco)):
    m=painel(.26,.86,f); ms=ndi.gaussian_filter(m,1.0); rel=np.minimum(1,ndi.gaussian_filter(m,2.2)*1.5)*(m>.2); lz=(.42+.58*rel)*(.62+.46*fios)*(.70+.5*man); som=1-.55*np.clip(ndi.gaussian_filter(m,6)-m*.9,0,1); c=base[...,None]*som[...,None]*(1-ms[...,None])+our*lz[...,None]*ms[...,None]; T9[f'p{i}']=(np.clip(c,0,1),np.dstack([nor(tr*.35+man*7+rel*3.2+fios*m*.5,1.5),.90-.50*ms]))
c=ab(GF+'Leather037/diff.jpg') if False else None
g2=np.abs(ru(16,5,11)-.5)*2; g3=ru(5,6,12); risc=ndi.gaussian_filter(np.random.default_rng(4).random((N,N)),(.8,9),mode='wrap'); risc=np.clip((risc-risc.mean())/risc.std()-1.6,0,2); cr=1-np.exp(-g2*7); l=np.clip((.20+.62*cr*(.4+.6*g3)+.22*g3)*(.75+.35*ru(30,3,9))+risc*.12,0,1); T9['couro']=(np.dstack([l,l*.97,l*.93]),np.dstack([nor(cr*2.6+ru(90,2,13)*.7-risc*.8,1.3),.40+.30*g3+.1*(1-cr)]))
# ouro gravado: volutas em baixo relevo e fundo escuro
u=(x/N*6)%1-.5; v=(y/N*6)%1-.5; r=np.hypot(u,v); a=np.arctan2(v,u); esp=np.abs(((a*np.sign(u*v+1e-9)/(2*np.pi)+np.log(r+.02)*.62)%1)-.5)*2; gv=ss(.42,.62,esp)*ss(.50,.42,r); ex=ru(26,3,24); fund=1-.62*gv; arr=ndi.gaussian_filter(np.random.default_rng(8).random((N,N)),(.6,5),mode='wrap'); arr=(arr-arr.mean())/arr.std(); l=np.clip(fund*(.60+.42*ex)+arr*.05,0,1.1); T9['ouro']=(np.clip(np.dstack([l*.97,l*.72,l*.36]),0,1),np.dstack([nor(-gv*2.2+ex*1.3+arr*.14,1.4),.24+.26*ex+.22*gv]))
fz=np.asarray(Image.open('/home/claude/dragao/t/fios.webp').convert('RGBA').resize((N,N),Image.LANCZOS)).astype(float)/255; l=fz[...,:3].max(-1); l=np.clip(l/max(.01,np.percentile(l[fz[...,3]>.4],92)),0,1)**1.35
T9['cabelo']=(np.dstack([l,l,l]),np.dstack([np.full((N,N),.5),fz[...,3],np.full((N,N),.42)])) # recorte dos fios vai no verde do relevo
for t,k in (('mago',0),('mago_n',1)): Image.fromarray((np.concatenate([np.clip(T9[n][k],0,1) for n in LAY],0)*255).astype(np.uint8)).save(f'/home/claude/dragao/t/{t}.webp',quality=88 if k==0 else 90)
W=Image.new('RGB',(13*150,300)); [W.paste(Image.fromarray((np.clip(T9[n][j],0,1)*255).astype(np.uint8)).resize((148,148)),(i*150,j*150)) for i,n in enumerate(LAY) for j in (0,1)]; W.save('/tmp/tm.png'); P=Image.new('RGB',(4*330,1000)); [P.paste(Image.fromarray((T9[f'p{i}'][0]*255).astype(np.uint8)).resize((302,1000)),(i*330,0)) for i in range(4)]; P.save('/tmp/tp.png')
