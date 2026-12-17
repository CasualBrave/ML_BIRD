from pathlib import Path
import os,sys,json,hashlib, time,collections
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
import numpy as np
from PIL import Image
root=Path("D:/data/ML_BIRD_V2")
D=root/'run/feature_512_a'
H=D/'six_512'
A=Path('output/v2_final_1216')
def read(path):return json.loads(path.read_text("utf8"))
md=read(D/'dataset.json')
r=read(D/'manifest.json')
don=read(D/'background_donors.json')
z=np.load(H/'results/predictions.npz')
ii=z['index']; y=z['labels']; area=z['area']; views=list(z['views'])
assert list(z['models'])[0]=='resnet50' and list(z['methods'])[:2]==['ERM','GroupDRO']
pred=z['prediction'][0,:2];ok=pred==y
def v(view):return ok[:,:,views.index(view)]
cross=v('cross');same=v('same');orig=v('original');gray=v('gray')
good=(~cross[0]).all(0)&cross[1].all(0)&same.all((0,1))&orig.all((0,1))
better=good & gray.all((0,1))
def rgb(p):return np.array(Image.open(p).convert("RGB"))
def readim(j):
 t=r[ii[j]];x=rgb(root/t['crop']);mk=np.array(Image.open(root/t['mask']).convert("L"))>0
 assert x.shape==(512,512,3) and abs(area[j]-mk.mean())<.00001
 return x,mk

import gzip
bank=np.load(D/'bank512.npy',mmap_mode='r')
with gzip.open('ML_BIRD/frozen/manifest.json.gz','rt',encoding='utf8') as f:
 origin={q['photo']:{k:q.get(k) for k in ('author','license','obs','species','observation_url')} for q in json.load(f) if q['split']=='test'}
with gzip.open('ML_BIRD/frozen/background_donors.json.gz','rt',encoding='utf8') as f:
 for q in json.load(f):
  if q['split']=='test':origin[q['photo']]={k:q.get(k) for k in ('author','license','obs','species','observation_url')}
from matplotlib.colors import LinearSegmentedColormap
CM=LinearSegmentedColormap.from_list("signed",[(0,"#c1fbff"),(.13,"#10ceff"),(.285,"#1750fd"),(.405,"#342598"),(.5,"#0b1023"),(.58,"#73206a"),(.68,"#ed1844"),(.79,"#ff701b"),(.9,"#ffe03f"),(1.,"#fffed1")],N=1024)
import cv2
cv2.setNumThreads(1)
mats=read(A/'matches.json')
for i in [26886,27264,26100,28410,28264]:
 elem=next(q for q in mats if q['i']==i)
 j=elem['j'];ob=r[i]
 x,mk=readim(j)
 q=np.load(A/(str(i)+'.npz'))
 im=q['image']
 names=[ob,don[ob['same']],don[ob['cross']]]
 print(i,elem['truth'],[(d['obs'],origin[d['photo']]['author'],origin[d['photo']]['license'],origin[d['photo']]['species']) for d in names])
 print('sources',ob['crop'],ob['cross_y'])
 dr=A/str(i);dr.mkdir(exist_ok=True)
 (dr/'credit.json').write_text(json.dumps([origin[t['photo']] for t in names],ensure_ascii=False),encoding='utf8')
 sameim=np.where(mk[:,:,None],x,bank[ob['same']])
 assert np.array_equal(im,np.where(mk[:,:,None],x,bank[ob['cross']]))
 for name,arr in [('original',x),('same',sameim),('cross',im),('mask',mk.astype('uint8')*255),('donor',bank[ob['cross']]),('donorsame',bank[ob['same']])]:Image.fromarray(arr).save(dr/(name+'.png'))
 hm=q['heat'][:2]
 scale=np.abs(hm).max()
 out=[]
 for k,h in enumerate(hm):
  field=cv2.resize(h,(512,512),interpolation=cv2.INTER_LINEAR)
  val=np.arcsinh(9*field/scale)/np.arcsinh(9)
  alpha=(.43+.45*np.minimum(1,abs(val)*2.1))[:,:,None]
  rgbmix=CM((val+1)/2)[:,:,:3]*255*alpha+im*(1-alpha)
  rgbmix=np.clip(rgbmix,0,255).astype('uint8')
  cont,_=cv2.findContours(mk.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
  cv2.drawContours(rgbmix,cont,-1,(5,18,37),3,cv2.LINE_AA)
  cv2.drawContours(rgbmix,cont,-1,(246,255,255),1,cv2.LINE_AA)
  Image.fromarray(rgbmix).save(dr/('base.png' if k==0 else 'group.png'))
  out.append(rgbmix)
 preview=np.concatenate([x,sameim,im]+out,axis=1)
 Image.fromarray(cv2.resize(preview,(1450,290),interpolation=cv2.INTER_AREA)).save(dr/'compare.png')
