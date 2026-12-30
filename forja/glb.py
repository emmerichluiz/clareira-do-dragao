import json,struct,numpy as np
CT={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
class G:
    def __init__(s,f):
        b=open(f,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; s.J=json.loads(b[20:20+n]); s.B=b[28+n:]; s.N=s.J['nodes']; s.pai={c:i for i,x in enumerate(s.N) for c in x.get('children',[])}; s.nome={x.get('name'):i for i,x in enumerate(s.N)}
    def ac(s,i):
        a=s.J['accessors'][i]; b=s.J['bufferViews'][a['bufferView']]; t=CT[a['componentType']]; c=NC[a['type']]; o=b.get('byteOffset',0)+a.get('byteOffset',0); st=b.get('byteStride',0) or t().itemsize*c; r=np.ndarray((a['count'],c),t,s.B,o,(st,t().itemsize)).astype(float)
        if a.get('normalized'): r/=np.iinfo(t).max
        return r
def R(q): x,y,z,w=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def Q(m):
    from scipy.spatial.transform import Rotation as S; return S.from_matrix(m).as_quat()
def arco(a,b):
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); v=np.cross(a,b); c=a@b
    if c>.99999: return np.eye(3)
    k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+k+k@k/(1+c)
