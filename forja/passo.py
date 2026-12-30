# passa a caminhada e a corrida do Zecker (esqueleto Rocketbox) para o corpo do guerreiro
import numpy as np,json; from glb import *
Z='/home/claude/emmerichluiz/zecker/m/'; h=G(Z+'heroi.glb'); a=G(Z+'anims.glb'); k=G('/home/claude/dragao/m/homem.glb'); ka=G('/home/claude/dragao/m/anims.glb')
sk=h.J['skins'][0]; IB=h.ac(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1); jn=[h.N[i]['name'] for i in sk['joints']]; BH={n:np.linalg.inv(IB[i]) for i,n in enumerate(jn)}
kk=k.J['skins'][0]; KI=k.ac(kk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1); kn=[k.N[i]['name'] for i in kk['joints']]; BK={n:np.linalg.inv(KI[i]) for i,n in enumerate(kn)}
def rot(m): r=m[:3,:3]; return r/np.linalg.norm(r,axis=0)
print('ordem raiz',[h.N[i].get('name') for i in h.J['scenes'][0]['nodes']])
print({n:np.round(BH['Bip01_'+n][:3,3],1) for n in('Pelvis','Head','L_UpperArm','L_Hand','L_Foot','L_Toe0')}); print({n:np.round(BK[n][:3,3],2) for n in('Pelvis','Head','L_UpperArm','L_Hand','L_Foot','L_Toe0')})
# eixo do bind do Rocketbox -> mundo y para cima, frente z
cab=BH['Bip01_Head'][:3,3]-BH['Bip01_Pelvis'][:3,3]; fr=BH['Bip01_L_Toe0'][:3,3]-BH['Bip01_L_Foot'][:3,3]; esq=BH['Bip01_L_Thigh'][:3,3]-BH['Bip01_R_Thigh'][:3,3]
def cols(u,f): u=u/np.linalg.norm(u); f=f-u*(f@u); f/=np.linalg.norm(f); return np.stack([np.cross(u,f),u,f],1)
ax=lambda v:np.sign(v)*(np.abs(v)==np.abs(v).max()); A=cols(ax(cab),ax(fr)); print('A',A.T.round(1).tolist())
FILHO={'Pelvis':None,'Spine':'Spine1','Spine1':'Spine2','Spine2':'Neck','Neck':'Head','Head':None}
for s in 'LR': FILHO.update({s+'_Clavicle':s+'_UpperArm',s+'_UpperArm':s+'_Forearm',s+'_Forearm':s+'_Hand',s+'_Hand':s+'_Finger2',s+'_Thigh':s+'_Calf',s+'_Calf':s+'_Foot',s+'_Foot':s+'_Toe0',s+'_Toe0':None})
OR=list(FILHO); PAIK={b:k.N[k.pai[k.nome[b]]].get('name') for b in OR}; 
def fk(anim,t):
    loc={}; 
    for c in anim['channels']:
        s=anim['samplers'][c['sampler']]; T=a.ac(s['input'])[:,0]; v=a.ac(s['output']); i=np.clip(np.searchsorted(T,t)-1,0,len(T)-2) if len(T)>1 else 0; f=np.clip((t-T[i])/(T[i+1]-T[i]),0,1) if len(T)>1 else 0; x=v[i]; y=v[i+1] if len(T)>1 else x
        if c['target']['path']=='rotation' and x@y<0: y=-y
        loc.setdefault(a.N[c['target']['node']]['name'],{})[c['target']['path']]=x*(1-f)+y*f
    W={}
    def w(i):
        if i in W: return W[i]
        n=h.N[i]; l=loc.get(n.get('name'),{}); m=np.eye(4); m[:3,:3]=R(np.array(l.get('rotation',n.get('rotation',[0,0,0,1])),float)); m[:3,3]=l.get('translation',n.get('translation',[0,0,0])); 
        if i in h.pai: m=w(h.pai[i])@m
        W[i]=m; return m
    return w
saida={}
for nome,al in (('walk-fast','zAnda'),('run-fast','zCorre'),('idle','zPara')):
    an=next(x for x in a.J['animations'] if x['name']==nome); dur=max(a.J['accessors'][s['input']]['max'][0] for s in an['samplers']); 
    if nome=='idle': dur=min(dur,8)
    n=int(round(dur*30))+1 if dur<2 else 80; tr={b:[] for b in OR}; pos=[]; w=fk(an,0)
    # mundo do Rocketbox animado: qual rotacao leva o bind ao mundo da cena?
    for i in range(n):
        w=fk(an,dur*i/(n-1)); KW={}
        for b in OR:
            Rw=rot(w(h.nome['Bip01_'+b])); D=Rw@rot(BH['Bip01_'+b]).T@A  # leva vetor em eixos y-cima do repouso para a cena
            f=FILHO[b]; dK=dR=None
            if f and f in BK and 'Bip01_'+f in BH and b not in('Spine','Spine1','Spine2','Neck'): dK=BK[f][:3,3]-BK[b][:3,3]; dR=A.T@(BH['Bip01_'+f][:3,3]-BH['Bip01_'+b][:3,3])
            KW[b]=D@(arco(dK,dR) if dK is not None else np.eye(3))
        KW={b:KW[b]@rot(BK[b]) for b in OR}
        for b in OR: p=PAIK[b]; tr[b].append(Q((KW[p].T if p in KW else np.eye(3))@KW[b]))
        pos.append(w(h.nome['Bip01_Pelvis'])[:3,3]/100)
    pos=np.array(pos); esc=BK['Pelvis'][1,3]/ (np.abs((A.T@BH['Bip01_Pelvis'][:3,3])[1])/100); d=pos[-1]-pos[0]; print(al,'dur',round(dur,2),'pelve',pos.min(0).round(3),pos.max(0).round(3),'esc',round(esc,3),'delta',d.round(2)); pos=pos-np.outer(np.linspace(0,1,n),d*[1,0,1]); pos*=esc; pos[:,[0,2]]-=pos[:,[0,2]].mean(0)
    # fecha o laco e mantem o sinal continuo
    for b in OR:
        q=np.array(tr[b]); 
        for i in range(1,n):
            if q[i]@q[i-1]<0: q[i]=-q[i]
        tr[b]=q.round(4).tolist()
    saida[al]=dict(dur=round(dur,4),n=n,pos=pos.round(4).ravel().tolist(),tr={b:np.ravel(v).tolist() for b,v in tr.items()})
json.dump(saida,open('/home/claude/dragao/m/passo.json','w'),separators=(',',':')); import os; print(os.path.getsize('/home/claude/dragao/m/passo.json')//1024,'KB')
an=next(x for x in ka.J['animations'] if x['name']=='corre'); 
for c in an['channels']:
    if c['target']['path']=='translation': v=ka.ac(an['samplers'][c['sampler']]['output']); print('corre atual, sobe e desce',v.min(0).round(3),v.max(0).round(3))
an=next(x for x in ka.J['animations'] if x['name']=='dispara')
for c in an['channels']:
    if c['target']['path']=='translation': v=ka.ac(an['samplers'][c['sampler']]['output']); print('dispara',v.min(0).round(3),v.max(0).round(3))
from scipy.spatial.transform import Rotation as S
for k9 in saida: 
    t=saida[k9]['tr']; print(k9,{b:np.round(S.from_quat(t[b][0:4]).as_euler('xyz',degrees=True)).tolist() for b in('Pelvis','Spine','Spine2','L_UpperArm','L_Thigh','L_Calf','Head')})
i=a.nome.get('Bip01'); print([ (x.get('name'),x.get('rotation'),x.get('translation'),x.get('scale')) for x in a.N[:4]]); print([ (x.get('name'),x.get('rotation'),x.get('translation'),x.get('scale')) for x in h.N if not str(x.get('name')).startswith('Bip01_')][:6])
