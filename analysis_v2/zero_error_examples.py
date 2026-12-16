"""Present the two fixed-bird tests in the handoff and audit selected F cases."""
import csv
from pathlib import Path
import numpy as np
from spatial_cases import Interventions, RUN, read_json
from all_backgrounds import DEST, active_test
from show_cases import BG, TEXT, FAINT, MINT, COOL, panel, plt, rule, write

BASE=Path(__file__).resolve().parent/'output'
DESTINATION=BASE/'F_多類別熱圖'/'零誤判案例'
TAGS={41617:'S1',42838:'S2',176:'S3 / F1',27597:'S4',33660:'S5',43618:'F2',
      19481:'F3',5544:'F4',41778:'F5',7396:'F6',46163:'F7',21314:'T1'}


def audit(active):
    result={}
    for source in (DEST,DEST/'extra',DEST/'selected_F'):
        with np.load(source/'scores.npz') as f:
            np.testing.assert_array_equal(active,f['bg_ids'])
            assert list(f['methods'])==['ERM','GroupDRO']
            for j,idx in enumerate(f['ids']):
                if idx not in TAGS:
                    continue
                assert idx not in result
                err=(f['logits'][j].argmax(-1)!=f['targets'][j]).sum(-1)
                result[idx]=dict(tag=TAGS[idx],index=idx,backgrounds=len(active),seeds=len(f['seeds']),
                                 erm_total=err[0].sum(),groupdro_total=err[1].sum(),
                                 **{str(m)+'_'+str(s):err[k,a] for k,m in enumerate(f['methods'])
                                    for a,s in enumerate(f['seeds'])})
    assert set(result)==set(TAGS)
    with (DESTINATION/'selected_errors.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result[42838]))
        writer.writeheader()
        writer.writerows(result[i] for i in TAGS)
    return result


def main():
    DESTINATION.mkdir(exist_ok=True)
    if not (DEST/'selected_F'/'scores.npz').is_file():
        from all_backgrounds import main as evaluate_remaining
        needed=set(TAGS)
        for source in (DEST,DEST/'extra'):
            with np.load(source/'scores.npz') as previous:
                needed.difference_update(previous['ids'])
        if needed:
            evaluate_remaining(selected=sorted(needed))
    d=Interventions(RUN)
    active=active_test(d)
    summary=audit(active)
    donors=read_json(RUN/'background_donors.json')
    with np.load(BASE/'AI_熱圖交接'/'swap.npz') as f:
        np.testing.assert_array_equal(f['bank_ids'],active)
        z=f['logits']
        names=f['names']
        ids=list(f['ids'])
        targets=f['targets']
    slot=list(active).index(1041)
    fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    write(fig,68,70,'只換背景，答案會變嗎？',48,TEXT,True)
    write(fig,1852,72,'ResNet-50    /    350 張背景 × 3 個訓練種子',26,FAINT,True,'right')
    rule(fig,68,132,1784)
    for x,t in [(242,'同種鳥來源背景'),(626,'水面背景 1041'),(1228,'預測鳥種'),(1712,'總誤判次數')]:
        write(fig,x,183,t,28,FAINT,True,'center')
    for y,i in zip((227,618),(21314,42838)):
        j=ids.index(i)
        mask=np.unpackbits(d.masks[i],axis=1).astype(bool)
        before=d.rows[i]['same']
        for x,b in [(68,before),(452,1041)]:
            img=np.where(mask[...,None],d.images[i],d.real[b])
            ax=panel(fig,x,y,348,348)
            ax.imshow(img)
            ax.set_axis_off()
        a=z[j,:,:,list(active).index(before)].argmax(-1)
        b=z[j,:,:,slot].argmax(-1)
        assert (a==targets[j]).all() and (b==b[:,0:1]).all()
        assert b[0,0]!=targets[j] and b[1,0]==targets[j]
        write(fig,857,y+46,names[targets[j]],39,TEXT,True)
        for k,m in enumerate(['ERM','GroupDRO']):
            row=y+153+k*103
            color=MINT if k else '#ffab95'
            write(fig,857,row,m,30,FAINT,True)
            write(fig,1080,row,names[a[k,0]],33,TEXT,True)
            write(fig,1250,row,'→',34,FAINT,True)
            write(fig,1320,row,names[b[k,0]],33,color,True)
            errors=int((z[j,k].argmax(-1)!=targets[j]).sum())
            assert summary[i][m.lower()+'_total']==errors
            write(fig,1712,row,f'{errors} / 1,050',37,color,True,'center')
        if i==21314:
            rule(fig,68,597,1784)
        for src in (d.rows[i],donors[before],donors[1041]):
            assert '/by-nc/4.0/' in src['license']
    rule(fig,68,1000,1784)
    write(fig,68,1040,'iNaturalist   /   Jeff Giddins、曾乙洪、alexsu、moushoe wu、Kinmatsu Lin   /   CC BY-NC 4.0   /   遮罩合成',19,FAINT)
    write(fig,1852,1040,'T2',21,MINT,True,'right')
    fig.savefig(DESTINATION/'T2.png',dpi=100,facecolor=BG)
    plt.close(fig)


if __name__=='__main__':
    main()
