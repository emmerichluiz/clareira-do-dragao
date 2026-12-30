# monta a versao instalavel (GitHub Pages) a partir de /home/claude/dragao
import os,sys,shutil,json,hashlib,re,numpy as np
from PIL import Image
S='/home/claude/dragao'; D=sys.argv[1]; Z='/home/claude/emmerichluiz/zecker'; os.makedirs(D,exist_ok=True)
for n in ('js','lib','m','s','t','tl'): shutil.rmtree(f'{D}/{n}',ignore_errors=True); shutil.copytree(f'{S}/{n}',f'{D}/{n}')
for n in ('creditos.txt','rocketbox-license.txt'): shutil.copy(f'{S}/{n}',D)
os.makedirs(f'{D}/forja',exist_ok=True)
for n in ('corpo','assa','monta','guerreiro','pedras','publica','texcid','gente','passo','glb','texmata','texmago','magos'): shutil.copy(f'/home/claude/forja/{n}.py',f'{D}/forja')
im=Image.open('/home/claude/forja/ic0.png').convert('RGB').crop((190,140,830,780)); a=np.clip((np.asarray(im)/255.)**.72*1.12,0,1); im=Image.fromarray((a*255).astype(np.uint8))
for t in (180,512): im.resize((t,t),Image.LANCZOS).save(f'{D}/icone{t}.png')
Image.open('/home/claude/forja/j0b.png').convert('RGB').resize((1200,675)).crop((0,22,1200,652)).save(f'{D}/divulga.jpg',quality=86)
json.dump({"name":"A clareira do dragão","short_name":"Dragão","id":"./","start_url":"./","scope":"./","display":"fullscreen","orientation":"landscape","background_color":"#0b0d0f","theme_color":"#0b0d0f","icons":[{"src":f"icone{t}.png","sizes":f"{t}x{t}","type":"image/png"} for t in (180,512)]},open(f'{D}/manifest.webmanifest','w'),ensure_ascii=False)
s=open(f'{Z}/sw.js').read().replace("'zecker-v1'","'clareira-dragao-v1'").replace("Promise.all([self.clients.claim(), caches.delete('mata-fechada-v1')])","self.clients.claim()").replace("(divulga|creditos|rocketbox)","(divulga|creditos|rocketbox|forja)"); assert 'mata-fechada' not in s and 'zecker' not in s; open(f'{D}/sw.js','w').write(s)
h=open(f'{S}/index.html').read(); u='https://emmerichluiz.github.io/clareira-do-dragao/'
h=h.replace('<link rel="stylesheet"',f'<meta name="apple-mobile-web-app-title" content="Dragão"><link rel="manifest" href="manifest.webmanifest"><link rel="apple-touch-icon" href="icone180.png"><link rel="icon" href="icone180.png"><meta property="og:title" content="A clareira do dragão"><meta property="og:image" content="{u}divulga.jpg">\n<link rel="stylesheet"',1)
z=open(f'{Z}/index.html').read(); r=re.search(r'<script>performance\.setResourceTimingBufferSize.*?</script>',z,re.S).group(0); h=h.replace('</body>',r+'\n</body>'); open(f'{D}/index.html','w').write(h)
open(f'{D}/README.md','w').write(f'# A clareira do dragão\n\nJogo 3D de navegador, em construção: uma cidade murada com povo, guardas e elfos, um dragão na clareira da floresta e um bosque chuvoso com quatro magos e dezesseis poderes.\n\nJogar: {u}\n\nA pasta `forja` guarda as receitas que esculpem o dragão, a armadura, o povo, os magos e as pedras.\n'); open(f'{D}/.nojekyll','w').close()
L={}
for r,ds,f in os.walk(D):
    ds[:]=[d for d in ds if d not in('.git','forja')]
    for n in f:
        p=os.path.relpath(os.path.join(r,n),D)
        if p in('lista.json','sw.js','README.md','.nojekyll'): continue
        L[p]=hashlib.sha256(open(os.path.join(r,n),'rb').read()).hexdigest()[:16]
json.dump(dict(sorted(L.items())),open(f'{D}/lista.json','w'),separators=(',',':'),ensure_ascii=False); print(len(L),'arquivos')
