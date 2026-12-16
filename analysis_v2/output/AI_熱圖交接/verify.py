"""Offline verification using only Python + NumPy. Run python verify.py."""
import csv
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def csv_rows(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def enlarge(h):
    # 8 -> 256 bilinear, pixel centers aligned as in align_corners=False.
    x=np.clip((np.arange(256)+.5)/32-.5,0,7)
    a=x.astype(int)
    b=np.minimum(a+1,7)
    w=x-a
    cols=h[:,a]*(1-w)+h[:,b]*w
    return cols[a]*(1-w[:,None])+cols[b]*w[:,None]


def verify_maps():
    summary={(int(r["index"]),r["method"]):r for r in csv_rows("scores.csv")}
    cells={(int(r["index"]),r["method"],int(r["row1"]),int(r["col1"])):r
           for r in csv_rows("cells.csv")}
    with np.load(ROOT/"features.npz",allow_pickle=False) as d:
        x={k:d[k] for k in d}
    assert len(cells)==len(x["ids"])*2*64==1408
    for n,i in enumerate(x["ids"]):
        a=x["features"][n].astype(np.float64)
        mask=x["mask"][n]
        y=x["target"][n]
        pooled=a.mean((1,2))
        v=np.vstack([pooled,pooled-a.reshape(2048,64).T/64])
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        for k,m in enumerate(x["methods"]):
            u=(v-x["mean"][k])/x["std"][k]
            z=u@x["weight"][k].astype(float).T+x["bias"][k]
            np.testing.assert_allclose(z,x["logits"][n,k],atol=1e-8)
            s=z[:,y]-np.logaddexp.reduce(np.delete(z,y,axis=1),axis=1)
            p=100/(1+np.exp(-s))
            h=(s[0]-s[1:]).reshape(8,8)
            np.testing.assert_allclose(h,x["heatmap"][n,k],atol=1e-8)
            for q,(row,col) in enumerate(np.ndindex(8,8),1):
                r=cells[i,m,row+1,col+1]
                np.testing.assert_allclose([h[row,col],p[q]],[float(r["heat"]),float(r["disabled_pct"])],atol=1e-8)
                assert x["names"][z[q].argmax()]==r["disabled_prediction"]
            f=enlarge(h)
            bg=f[~mask]
            vals=[p[0],np.maximum(-bg,0).mean(),np.maximum(bg,0).mean(),
                  np.abs(bg).mean(),np.maximum(f[mask],0).mean()]
            r=summary[i,m]
            np.testing.assert_allclose(vals,[float(r[key]) for key in
                ("target_pct","blue","warm","absolute","foreground_positive")],atol=1e-8)
            assert x["names"][z[0].argmax()]==r["prediction"]
        blue=[float(summary[i,m]["blue"]) for m in x["methods"]]
        print(int(i),"blue drop %.1f%%"%(100*(1-blue[1]/blue[0])))


def verify_swaps():
    with np.load(ROOT/"swap.npz",allow_pickle=False) as d:
        ids=d["bank_ids"]
        assert len(set(ids.tolist()))==350
        assert ids.tolist()==[int(r["bank_id"]) for r in csv_rows("backgrounds.csv")]
        slot=ids.tolist().index(1041)
        pred=d["logits"].argmax(-1)
        errors=(pred!=d["targets"][:,None,None,None]).sum(-1)
        np.testing.assert_array_equal(errors,[[[1,1,4],[0,0,0]],[[30,53,10],[0,0,0]]])
        assert (pred[:,0,:,slot]!=d["targets"][:,None]).all()
        assert not np.isin(d["empty"][1,:,slot].argmax(-1),d["targets"]).any()
        print("350 backgrounds, three seeds. Errors for ERM and GroupDRO",errors.tolist())


def verify_paired():
    with np.load(ROOT/"paired.npz",allow_pickle=False) as f:
        d={k:f[k] for k in f}
    assert d["bank_ids"].tolist()==[int(r["bank_id"]) for r in csv_rows("backgrounds.csv")]
    assert len(set(d["bank_ids"].tolist()))==350
    q=d["bank_ids"].tolist().index(int(d["bank"]))
    assert int(d["bank"])==856
    summary={(int(r["index"]),int(r["seed"]),r["method"]):r for r in csv_rows("paired_scores.csv")}
    errors=(d["swaps"].argmax(-1)!=d["targets"][:,None,None,None]).sum(-1)
    np.testing.assert_array_equal(errors,[[[19,24,54],[0,0,0]],[[4,8,15],[0,0,0]]])
    for n,i in enumerate(d["ids"]):
        target=d["targets"][n]
        assert (d["controls"][n,:,:,[0,-1]].argmax(-1)==target).all()
        assert (d["empty"][1].argmax(-1)!=target).all()
        mask=d["mask"][n]
        np.testing.assert_array_equal(d["image"][n][~mask],d["background_rgb"][~mask])
        a=d["features"][n].astype(float)
        v=a.mean((1,2))
        x=np.vstack([v,v-a.reshape(2048,64).T/64])
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        for s,seed in enumerate(d["seeds"]):
            diff=[]
            for k,m in enumerate(d["methods"]):
                head=2*s+k
                z=(x-d["mean"][head])/d["std"][head]@d["weight"][head].astype(float).T+d["bias"][head]
                np.testing.assert_allclose(z,d["cell_logits"][n,s,k],atol=1e-8)
                np.testing.assert_allclose(z[0],d["swaps"][n,k,s,q],atol=.001,rtol=.0001)
                score=z[:,target]-np.logaddexp.reduce(np.delete(z,target,axis=1),axis=1)
                h=(score[0]-score[1:]).reshape(8,8)
                np.testing.assert_allclose(h,d["maps"][n,s,k],atol=1e-8)
                full=enlarge(h)
                bg=full[~mask]
                vals=[np.maximum(-bg,0).mean(),np.maximum(bg,0).mean(),np.abs(bg).mean(),
                      np.maximum(full[mask],0).mean(),100/(1+np.exp(-score[0]))]
                r=summary[i,seed,m]
                np.testing.assert_allclose(vals,[float(r[key]) for key in
                     ("blue","warm","absolute","fg_positive","after_pct")],atol=1e-8)
                assert int(r["errors"])==errors[n,k,s]
                assert d["names"][z[0].argmax()]==r["after"]
                assert (z[0].argmax()==target)==(k==1)
                diff.append(vals)
            drop=100*(1-diff[1][0]/diff[0][0])
            np.testing.assert_allclose(drop,float(r["blue_drop_pct"]),atol=1e-8)
            assert drop>30 and diff[1][2]<diff[0][2]
            print(i,seed,"blue drop %.1f%%"%drop,"errors",errors[n,:,s].tolist())


if __name__=="__main__":
    for r in csv_rows("inventory.csv"):
        if r["package_path"]:
            path=ROOT/r["package_path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
    verify_maps()
    verify_swaps()
    verify_paired()
    print("PASS")
