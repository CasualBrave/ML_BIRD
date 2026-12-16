"""Offline comparisons of feature ablation and local pixel occlusion."""
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from spatial_cases import RUN, OUT, METHODS, NAMES, read_json
from show_cases import (BG, TEXT, FAINT, WARM, COOL, MINT, CM, CHOSEN, F_interp,
                        panel, plt, rule, write)
from local_occlusion import describe

EXPORT = Path(__file__).resolve().parent/'output'/'G_局部遮擋'
FIGURES = EXPORT/'figures'


def photo(fig,x,y,size,img,mask=None,h=None,scale=None):
    ax = panel(fig,x,y,size,size)
    ax.set_axis_off()
    ax.imshow(img,interpolation='bilinear')
    if h is not None:
        value=np.arcsinh(9*F_interp(h)/scale)/np.arcsinh(9)
        ax.imshow(CM((value+1)/2)[:,:,:3],interpolation="bilinear",
                  alpha=.43+.45*np.minimum(1,abs(value)*2.1))
    if mask is not None:
        lines=ax.contour(mask.astype(float),[.5],colors=["#f6ffff"],linewidths=1.05)
        lines.set_path_effects([patheffects.Stroke(linewidth=2.15,foreground="#051225"),
                                patheffects.Normal()])


def legend(fig,x,y):
    write(fig,x,y,'降低支持',24,COOL,True)
    ax=panel(fig,x+116,y-10,280,20)
    ax.imshow(np.linspace(0,1,512)[None,:],aspect="auto",cmap=CM)
    ax.set_axis_off()
    write(fig,x+416,y,'提高支持',24,WARM,True)


def draw(n,idx,d,author,v,compare):
    name=NAMES[int(d['target'])]
    img,mask=d['image'],d['mask']
    new=d['heatmaps'][:,v]
    grids=[d['feature'],new]
    labels=['停用特徵格','局部模糊' if v==0 else '灰色遮擋']
    z=d['logits'][:,0]
    preds=[NAMES[i] for i in z.argmax(1)]
    tag=f'G{n}'+('_gray' if v else '')+('_compare' if compare else '')
    fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    write(fig,66,48,f'ML_BIRD    /    ResNet-50    /    G{n}     •     {idx}',22,MINT,True)
    if compare:
        write(fig,66,126,f'{name}  ｜  暖色落在哪裡？',39,TEXT,True)
        photo(fig,66,193,514,img)
        legend(fig,66,764)
        write(fig,66,836,'白線標出鳥身輪廓',26,TEXT,True)
        write(fig,66,887,'百分比為輪廓內的正向熱度占比',24,FAINT)
        write(fig,66,937,'同欄共用色階，跨欄看位置與占比',24,FAINT)
        for col,(grid,x) in enumerate(zip(grids,[885,1398])):
            write(fig,x+202,58,labels[col]+('   8 × 8' if not col else '   64 × 64'),31,TEXT,True,'center')
            for j,y in enumerate([104,573]):
                photo(fig,x,y,404,img,mask,grid[j],abs(grid).max())
                share=describe(grid[j],mask)['fg_positive_pct']
                write(fig,x+202,y+432,f'輪廓內   {share:.1f}%',26,WARM,True,'center')
                if not col:
                    write(fig,843,y+178,METHODS[j],32,TEXT,True,'right')
                    ok=preds[j]==name
                    write(fig,843,y+229,('答對' if ok else '誤判')+'   '+preds[j],24,
                          MINT if ok else '#ffab95',True,'right')
        rule(fig,642,45,1,945)
    else:
        write(fig,66,127,f'{name}  ｜  哪些位置影響正確分類？',46,TEXT,True)
        write(fig,1854,126,labels[1]+'   /   4,096 個位置',28,FAINT,True,'right')
        rule(fig,66,180,1788)
        photo(fig,66,265,570,img)
        write(fig,66,224,'換景後的輸入',28,TEXT,True)
        write(fig,66,890,'白線標出鳥身輪廓',26,FAINT)
        for j,x in enumerate([675,1284]):
            ok=preds[j]==name
            write(fig,x,224,METHODS[j],31,TEXT,True)
            write(fig,x+570,224,('答對' if ok else '誤判')+'   '+preds[j],28,
                  MINT if ok else '#ffab95',True,'right')
            photo(fig,x,265,570,img,mask,new[j],abs(new).max())
            share=describe(new[j],mask)['fg_positive_pct']
            write(fig,x,890,'輪廓內正向熱度占比',26,FAINT)
            write(fig,x+570,890,f'{share:.1f}%',38,WARM,True,'right')
        rule(fig,66,936,1788)
        legend(fig,66,982)
        write(fig,1854,982,'正確鳥種對其餘 19 類   /   同圖共用色階',24,FAINT,align='right')
    write(fig,66,1050,author,17,FAINT)
    fig.savefig(FIGURES/(tag+'.png'),dpi=100,facecolor=BG)
    plt.close(fig)


def credit(r):
    lic={'by-nc':'CC BY-NC 4.0','by':'CC BY 4.0'}[r['license'].split('/')[-3]]
    return r['author']+' ('+lic+')'


if __name__=='__main__':
    FIGURES.mkdir(parents=True,exist_ok=True)
    rows=read_json(RUN/'manifest.json')
    donors=read_json(RUN/'background_donors.json')
    for n,idx in enumerate(CHOSEN,1):
        row=rows[idx]
        line='iNaturalist    /    鳥身  '+credit(row)+'     /     背景  '+credit(donors[row['cross']])+'     /     遮罩合成與熱圖疊加'
        with np.load(OUT/f'occlusion_{idx}.npz') as d:
            assert d['variants'].tolist()==['blur','gray']
            for v,compare in [(0,True),(0,False),(1,False),(1,True)]:
                draw(n,idx,d,line,v,compare)
