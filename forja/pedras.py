# tira das pedras escaneadas so a forma, bem leve; a textura e projetada no jogo
import numpy as np,json,struct,pyfqmr
G='/home/claude/fora/game-forge/assets/models/polyhaven/'; blob=b'';idx={}
CT={5121:np.uint8,5123:np.uint16,5125:np.uint32,5126:np.float32}
for nome,alvo in (('boulder_01',900),('namaqualand_cliff_02',2600),('namaqualand_boulder_02',1100),('namaqualand_boulder_05',1100),('rock_09',700)):
    b=open(G+nome+'.glb','rb').read(); n=struct.unpack('<I',b[12:16])[0]; J=json.loads(b[20:20+n]); B=b[28+n:]; vs=[];fs=[];o=0
    for m in J['meshes'][:1]:
        for p in m['primitives']:
            def ac(i): a=J['accessors'][i];v=J['bufferViews'][a['bufferView']];t=CT[a['componentType']];c={'SCALAR':1,'VEC3':3}[a['type']];st=v.get('byteStride') or t().itemsize*c; return np.ndarray((a['count'],c),t,B,v.get('byteOffset',0)+a.get('byteOffset',0),(st,t().itemsize)).copy()
            v=ac(p['attributes']['POSITION']).astype(float);f=ac(p['indices']).reshape(-1,3).astype(int);vs.append(v);fs.append(f+o);o+=len(v)
    v=np.concatenate(vs);f=np.concatenate(fs);_,a,i=np.unique(np.round(v*1e4).astype(np.int64),axis=0,return_index=True,return_inverse=True);v=v[a];f=i.ravel()[f];s=pyfqmr.Simplify();s.setMesh(v,f);s.simplify_mesh(target_count=alvo,aggressiveness=5,preserve_border=False,verbose=False);v,f,_=s.getMesh();v=np.array(v);f=np.array(f)
    c=(v.max(0)+v.min(0))/2;v=v-[c[0],v.min(0)[1],c[2]];e=max(v.max(0)-v.min(0));v/=e;N=np.zeros_like(v);k=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]);[np.add.at(N,f[:,q],k) for q in range(3)];N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9);print(nome,len(v),len(f),np.round(v.max(0)-v.min(0),2))
    d={}
    for q,a in (('p',v.astype('<f4')),('n',np.round(N*32767).astype('<i2')),('i',f.astype('<u2'))): blob+=b'\0'*(-len(blob)%4);d[q]=[len(blob),int(a.size)];blob+=a.tobytes()
    idx[nome]=d
h=json.dumps(idx).encode();h+=b' '*(-len(h)%4);open('../dragao/m/pedras.bin','wb').write(np.uint32(len(h)).tobytes()+h+blob);print(len(blob)//1024,'KB')
