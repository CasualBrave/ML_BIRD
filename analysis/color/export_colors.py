"""Export measured conditions on the published example (test row 877). CLI as color_test.py."""
from color_test import build, ids, rows, vnames, a, cv2
assert ids[877]==26886
def put(key,pix):
    (a.out/(key+'.png')).write_bytes(cv2.imencode('.png',cv2.cvtColor(pix,cv2.COLOR_RGB2BGR))[1].tobytes())
for name,x in zip(['Full_same','Full_cross'],build(877,True)[1:]):put(name,x)
for name,x in zip(vnames,build(877)):put(name,x)
print('Test 877 labels',rows[877]['y'],rows[877]['cross_y'])