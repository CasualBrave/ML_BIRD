"""Build offline slides for three selected ResNet-50 successes; no training."""
from pathlib import Path
from html import escape
import io,base64,csv,json
import numpy as np
import torch
from PIL import Image
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib import patheffects
from spatial_cases import RUN, OUT, SEED, METHODS, Interventions, candidates, extract, read_json

EXPORT=Path(__file__).resolve().parent/"output"/"E_成功案例熱圖"
CHOSEN={
176: ("水邊的麻雀，為什麼被認成夜鷺？",
      "這隻麻雀只占畫面約 9%。看右圖，麻雀身上的暖色變強，水面大片偏向夜鷺的冷色減弱。從灰底換成水邊時，ERM 的麻雀領先分數從 +10.54 降到 -0.42，GroupDRO 則從 +11.78 降到 +9.40。"),
43618: ("同一張黑冠麻鷺，兩個分類器看到了什麼？",
        "看頭部和頸部。鳥身內的淨分數從負轉正，鳥身外的正負分數幾乎抵消。拿掉鳥身後，黑冠麻鷺的分數又落到大冠鷲之下。"),
19481: ("白腰鵲鴝認對了，背景還有影響嗎？",
        "右圖鳥身內外都有暖色。把背景換成灰底，白腰鵲鴝的領先分數還會變大。答對這一張，仍不能說分類器已經忽略背景。")}
BG="#07121f"
TEXT="#f4f8ff"
FAINT="#b4c9dc"
WARM="#ffcb65"
COOL="#67d5ff"
MINT="#56e6c3"
DIVIDER="#2a4155"
CM=LinearSegmentedColormap.from_list("signed",[(0,"#c1fbff"),(.13,"#10ceff"),(.285,"#1750fd"),(.405,"#342598"),(.5,"#0b1023"),(.58,"#73206a"),(.68,"#ed1844"),(.79,"#ff701b"),(.9,"#ffe03f"),(1.,"#fffed1")],N=1024)
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False})

def fmt(v):
    return f"{v:+.2f}"

def write(fig,x,y,s,size=24,c=TEXT,b=False,align="left"):
    return fig.text(x/1920,1-y/1080,s,va="center",ha=align,fontsize=size*.72,color=c,
                    fontweight="bold" if b else "normal")

def rule(fig,x,y,w,h=1,c=DIVIDER):
    fig.add_artist(Rectangle((x/1920,1-(y+h)/1080),w/1920,h/1080,transform=fig.transFigure,fc=c,ec="none"))

def panel(fig,x,y,w,h):
    return fig.add_axes([x/1920,1-(y+h)/1080,w/1920,h/1080])

def slide(pair,n,head,sources):
    fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    e,g=pair
    truth,rival=e["true"],e["rival"]
    write(fig,72,47,f"ML_BIRD   /   ResNet-50   /   案例  0{n}",22,MINT,True)
    write(fig,935,47,sources,17,FAINT,align="center")
    write(fig,1848,47,f"測試索引  {e['index']}      /      種子  {SEED}",21,FAINT,align="right")
    write(fig,72,119,head,49,TEXT,True)
    write(fig,1848,103,"兩類分數差",20,FAINT,align="right")
    write(fig,1848,141,f"{truth}  -  {rival}",30,TEXT,True,"right")
    rule(fig,72,177,1776)
    scale=max(abs(r["map"]).max() for r in pair)
    for col,x in enumerate((72,676,1280)):
        size=568
        record=pair[col-1]
        ax=panel(fig,x,256,size,size)
        ax.set_axis_off()
        if not col:
            write(fig,x,217,"測試照片",26,FAINT,True)
            write(fig,x+size,217,"真實鳥種　"+truth,29,TEXT,True,"right")
            ax.imshow(e["images"][3],interpolation="bilinear")
        else:
            write(fig,x,217,"ERM" if col==1 else "GroupDRO",30,TEXT,True)
            write(fig,x+size,217,("誤判　" if col==1 else "答對　")+record["pred"],29,
                  COOL if col==1 else WARM,True,"right")
            field=F_interp(record["map"])
            # Same signed scale on both sides. Nonlinear colour mapping only affects display.
            val=np.arcsinh(9*field/scale)/np.arcsinh(9)
            ax.imshow(e["images"][3],interpolation="bilinear")
            alpha=.46+.42*np.minimum(1,abs(val)*2.1)
            ax.imshow(CM((val+1)/2)[:,:,:3],interpolation="bilinear",alpha=alpha)
            outline=ax.contour(e["mask"].astype(float),[.5],colors=["#f6ffff"],linewidths=1.15)
            outline.set_path_effects([patheffects.Stroke(linewidth=2.3,foreground="#051225"),patheffects.Normal()])
            for j,(label,k) in enumerate([("鳥身內","mask_in"),("鳥身外","mask_out"),("常數項","bias"),("分數差","full")]):
                pos=x+[0,142,284,423][j]
                write(fig,pos,859,label,21,FAINT)
                v=record[k]
                write(fig,pos,907,fmt(v),36 if j==3 else 31, (WARM if v>0 else COOL) if j!=2 else TEXT,True)
                if j in (1,2):rule(fig,pos-22,853,1,66)
                elif j==3:write(fig,pos-38,907,"=",25,FAINT)
        if col==0:
            write(fig,x,860,"同一張合成圖，兩個分類器共用特徵",24,TEXT,True)
            write(fig,x,904,f"鳥身占畫面 {e['area']:.1%}   /   白線標出鳥身遮罩",23,FAINT)
    rule(fig,72,950,1776)
    write(fig,72,1004,"偏向"+rival,24,COOL,True)
    ax=panel(fig,255,992,375,21)
    ax.imshow(np.linspace(0,1,512)[None,:],aspect="auto",cmap=CM)
    ax.set_axis_off()
    write(fig,651,1004,"偏向"+truth,24,WARM,True)
    write(fig,1848,988,"分數差大於零，表示真實鳥種在這兩類中領先。預測則取全部 20 類的最高分。",21,TEXT,align="right")
    write(fig,1848,1029,"熱圖共用色階。依遮罩面積拆分 8 × 8 特徵格，亮度只用來定位。數字因四捨五入可能有尾差。",19,FAINT,align="right")
    path=EXPORT/f"E{n}_{truth}.png"
    fig.savefig(path,dpi=100,facecolor=BG)
    plt.close(fig)
    return path

def F_interp(x):
    return torch.nn.functional.interpolate(torch.tensor(x)[None,None],size=(256,256),mode="bilinear",align_corners=False)[0,0].numpy()

def uri(blob):
    return "data:image/png;base64,"+base64.b64encode(blob).decode()

def original(rgb):
    buf=io.BytesIO()
    Image.fromarray(rgb).save(buf,format="PNG")
    return uri(buf.getvalue())
STYLE="""
*{box-sizing:border-box}body{margin:0 auto;max-width:1420px;padding:20px;background:#07121f;color:#f4f8ff;font:17px/1.65 "Microsoft JhengHei",sans-serif;font-variant-numeric:tabular-nums}
header,section,details{margin:0 auto 22px}h1,h2,p{margin:.45em 0}h1{font-size:clamp(25px,3vw,40px)}small,.source{color:#b4c9dc;font-size:14px}
nav{display:flex;gap:9px;flex-wrap:wrap;margin:16px 0}a,summary{color:#72e6d0}button{cursor:pointer;background:#15293e;color:white;font:inherit;font-weight:bold;border:1px solid #365168;border-radius:9px;padding:7px 16px}
button[aria-pressed=true]{background:#54e5c2;color:#07121f}button:hover{border-color:white}summary{cursor:pointer;font-weight:bold}
.hero{width:100%;display:block}.grid{display:grid;grid-template-columns:250px auto;gap:25px;align-items:center;padding:20px;background:#0f2032;border-radius:12px}
.photo{width:100%;border-radius:6px}b{color:#61ebcd}strong{color:#ffcb65}.note{max-width:1050px;margin:16px auto 25px}
table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}th,td{padding:8px;border-bottom:1px solid #2c4157}th:first-child,td:first-child{text-align:left}th{font-size:14px;color:#b4c9dc}td{font-size:19px}.tbl{overflow:auto}.wrap{min-width:0}
details{padding:22px;background:#0f2032;border-radius:12px}details li{padding:4px}header small{letter-spacing:.1em}.pos{color:#ffcb65}.neg{color:#67d5ff}
@media(max-width:760px){body{padding:10px;font-size:15px}.grid{grid-template-columns:1fr;padding:14px;gap:8px}.photo{max-width:245px;margin:auto}td{font-size:15px}button{padding:6px 10px}}
@media print{.choose{display:none}section[hidden]{display:block}section{break-before:page}}
"""

def run():
    EXPORT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    data=Interventions(RUN)
    donors=read_json(RUN/"background_donors.json")
    torch.set_num_threads(3)
    subset=[k for k in candidates(data) if k[0] in CHOSEN]
    extracted={a["index"]:(a,b) for a,b in extract(data,subset)}
    rows=[]
    doc=f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>鳥身和背景，誰改變了答案？</title>
<style>{STYLE}</style><header><small>ML_BIRD　/　特徵圖與分類器　/　成功案例</small>
<h1>鳥身和背景，誰改變了答案？</h1>
<p>先看原圖，再對照兩張熱圖。<strong>暖色</strong>支持正確鳥種，<span class="neg">冷色</span>支持 ERM 猜錯的鳥種。下方可切換輸入，查看模型重新判斷的結果。</p>
<nav class="choose">"""
    for n,idx in enumerate(CHOSEN,1):
        doc+=f'<button aria-pressed="{str(n==1).lower()}" onclick="selectCase({n})">0{n}　{extracted[idx][0]["true"]}</button>'
    doc+='</nav></header>'
    for n,(idx,(headline,note)) in enumerate(CHOSEN.items(),1):
        pair=extracted[idx]
        a,b=pair
        bgsrc=donors[data.rows[idx]["cross"]]
        def credit(s):
            tag={"by":"BY","by-nc":"BY-NC","zero":"CC0"}[s["license"].split("/")[-3]]
            return s["author"]+" ("+tag+" 4.0)"
        authors=" / ".join(credit(s) for s in [data.rows[idx],bgsrc])
        path=slide(pair,n,headline,"iNaturalist   ·   CC   ·   "+authors)
        np.savez_compressed(OUT/f"spatial_{idx}.npz",mask=a["mask"],inside_fraction=a["frac"],
                            signed_maps=np.stack([a["map"],b["map"]]),methods=METHODS)
        for r in pair:
            rows.append({k:v for k,v in r.items() if not isinstance(v,np.ndarray)})
        doc+=f"""<section id="case{n}" {'' if n==1 else 'hidden'}><img class="hero" src="{uri(path.read_bytes())}" alt="{headline}"/>
        <p class="note"><b>讀圖　</b>{note}</p>
        <div class="grid"><img class="photo" src="{original(a['images'][3])}" alt="測試輸入">
        <div class="wrap"><h2>把鳥拿掉，還會猜{a['true']}嗎？</h2><nav class="modes">"""
        states=[]
        for j,(label,ix,k,pk) in enumerate((("鳥＋異種背景",3,"full","pred"),("只留背景",1,"bg","bg_pred"),("只留鳥身",2,"bird","gray_pred"),("鳥＋同種背景",4,"same","same_pred"))):
            doc+=f'<button aria-pressed="{str(j==0).lower()}" onclick="switchView({n},{j})">{label}</button>'
            body=""
            for r in pair:
                sc=r[k]
                body+=f'<tr><td>{r["method"]}</td><td>{r[pk]}</td><td class="{("pos" if sc>0 else "neg")}">{fmt(sc)}</td><td>{fmt(sc-r["full"]) if j else "基準"}</td></tr>'
            states.append(f'<tbody data-src="{original(a["images"][ix])}" {"" if j==0 else "hidden"}>{body}</tbody>')
        doc+=f"""</nav><div class="tbl"><table><thead><tr><th>方法</th><th>20 類預測</th><th>{a['true']} − {a['rival']}</th><th>與基準相比</th></tr></thead>{''.join(states)}</table></div>
        <small>切換只改變本區的輸入和分數。上方熱圖固定使用異種背景。分數是兩類的差值，其他鳥種也可能拿到最高分。</small></div></div>
        <p><b>驗證鳥身的作用　</b>GroupDRO 只看背景時，分差為 {fmt(b["bg"])}。加上同一隻鳥後，分差升到 {fmt(b["full"])}，增加 {b["drop_bird"]:.2f}。改用灰底仍預測為{b["gray_pred"]}。</p>
        <p><b>分數怎麼加？　</b>鳥身內與鳥身外是白線內外的淨貢獻。正負可以互相抵消。常數項由分類器和標準化設定決定，不隨這張照片改變。三項加起來就是兩類分數差。</p>"""
        doc+='<p class="source">圖片來自 iNaturalist，經遮罩、裁切、合成及熱圖疊加。'
        for role,src in (("鳥身",data.rows[idx]),("異種背景",donors[data.rows[idx]["cross"]]),("同種背景",donors[data.rows[idx]["same"]])):
            doc+=f'　{role} <a href="{escape(src["observation_url"])}">{escape(src["author"])}</a> <a href="{escape(src["license"])}">授權</a>'
        doc+='</p></section>'
    doc+="""<details><summary>怎麼計分？為什麼不能把熱度當成依賴百分比？</summary>
    <p>固定每組的兩個鳥種，使用真實類別分數減去 ERM 在異種背景下誤判的類別分數。同張圖的兩個方法共用 ResNet-50 最後一層 2,048 張 8 × 8 特徵圖，各自套用分類器的權重差。這張圖保留正負分數，與只顯示單一鳥種正向熱區的 Grad-CAM 不同。</p>
    <p>把每格的通道加權總和除以 64 及全圖池化向量的 L2 長度，權重已除以各通道訓練標準差。每格依遮罩覆蓋比例分配給鳥身內外，常數項含偏置差及標準化的均值修正。鳥身內、鳥身外與常數項加總，會還原兩類的實際分差。色階以同一案例兩張圖的最大絕對值對稱縮放，雙線性放大後以 asinh 增強對比，不能跨圖用亮度估算分數。</p>
    <p>空間位置會混合周邊資訊，遮罩內外是特徵格的貢獻位置。輸入對照則分別讓原背景完整露出、改用灰底，或保留鳥換一張背景。兩種檢查相互補充，不能將其中一個數字解釋成「模型有多少百分比依賴鳥」。不同分類器的分數尺度也可能不同，優先看同一方法切換輸入後的變化。</p>
    <p>僅挑選原本同種背景兩方法都正確，換景後 ERM 答錯而 GroupDRO 答對的實例。選用種子 20261201，本機以 FP32 重算，已核對換景預測。這組展示無法估計整體改善比例。</p></details>
    <script>
    function selectCase(i){
      document.querySelectorAll('.choose button').forEach((e,j)=>e.setAttribute('aria-pressed',j+1===i));
      document.querySelectorAll('section').forEach((e,j)=>e.hidden=j+1!==i);switchView(i,0);
    }
    function switchView(i,k){
      const s=document.getElementById('case'+i);
      s.querySelectorAll('.modes button').forEach((e,j)=>e.setAttribute('aria-pressed',j===k));
      s.querySelectorAll('tbody').forEach((e,j)=>{e.hidden=j!==k;if(j===k)s.querySelector('.photo').src=e.dataset.src;});
    }
    </script></html>"""
    (EXPORT/"00_熱圖與移除實驗.html").write_text(doc,encoding="utf-8")
    with (OUT/"scores.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__=="__main__":
    run()
