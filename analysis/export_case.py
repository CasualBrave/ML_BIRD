"""Export the measured RGB inputs for the same published test case. Same CLI as interventions.py."""
from interventions import build, rows, ids, a, cv2, np, load, f
assert ids[877]==26886
original,same,cross=build(877,True)
conditions=build(877)
def rgbwrite(key,arr):
    (a.out/(key+'.png')).write_bytes(cv2.imencode('.png',cv2.cvtColor(arr,cv2.COLOR_RGB2BGR))[1].tobytes())
for k,(ss,cc) in enumerate([(same,cross),*[(conditions[j],conditions[j+1]) for j in (0,2,4)]]):
    rgbwrite('color%d_s'%k,ss)
    rgbwrite('color%d_c'%k,cc)
for k,view in zip([512,256,128],[original,conditions[6],conditions[9]]):
    rgbwrite('detail%d'%k,view[100:244,178:322])
