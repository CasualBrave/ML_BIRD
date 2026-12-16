"""Create standalone Traditional Chinese summary for the completed blur experiment."""
from html import escape
import base64
import numpy as np
import cv2
from statistics import mean
from blur_features import RUN, DEST, LEVELS, read_json, Interventions, soften
from analyze_existing import read_csv, MODELS, METHODS
from report_figures import plt, TEAL, MUTED, INK, NAMES, RED
from build_report import STYLE, table

FOLDER = DEST/"charts"
BASE = ("ERM", "GroupDRO")
COLORS = ("#445c8d",TEAL)
TICKS = ("清楚","輕度","中度","重度")


def save(fig,name,note):
    fig.text(.055,.036,note,fontsize=10,color=MUTED)
    fig.savefig(FOLDER/(name+".png"),dpi=148)
    plt.close(fig)


def photos():
    data=Interventions(RUN)
    i=17
    img=data.images[i]
    mask=np.unpackbits(data.masks[i],axis=1).astype(bool)[:,:,None]
    tile=data.real[data.pairs["cross"][i]]
    fig,axes=plt.subplots(2,5,figsize=(13.6,6.6))
    fig.subplots_adjust(left=.096,right=.974,top=.79,bottom=.115,wspace=.045,hspace=.11)
    fig.text(.048,.916,"同一隻麻雀，分開模糊背景和鳥身",fontsize=19,weight="bold")
    fig.text(.048,.852,"這裡示範異種來源背景。每一列只改變一個區域，最右欄為獨立的移除對照。",color=MUTED)
    for row,line in enumerate(axes):
        for j,ax in enumerate(line):
            fg,bg=img,tile
            if j==4:
                # For the illustration, remove the bird from this exact cross tile.
                rgb=tile if row else np.where(mask,img,128).astype(np.uint8)
            else:
                sig=LEVELS[j]
                if sig:
                    if row: fg=soften(img,mask,sig)
                    else: bg=cv2.GaussianBlur(tile,(0,0),sig)
                rgb=np.where(mask,fg,bg)
            ax.imshow(rgb)
            ax.set_axis_off()
            if j==0:
                ax.text(-.08,.5,("背景\n模糊","鳥身\n模糊")[row],ha="right",va="center",transform=ax.transAxes,weight="bold")
            if row==0:
                ax.set_title((*TICKS,"移除")[j],fontsize=12)
    save(fig,"00_inputs","測試索引 17。模糊仍保留色塊與部分輪廓。右下圖僅示範移除鳥身，純背景統計使用 V1 同種來源背景。")


def charts(data):
    def series(model,method,part,k):
        return np.array([float(data[model,method,part,s][k]) for s in LEVELS])
    fig,axes=plt.subplots(2,2,figsize=(12.6,8.3))
    fig.subplots_adjust(left=.092,right=.974,top=.78,bottom=.116,wspace=.17,hspace=.34)
    fig.text(.05,.932,"換了背景，還能兩次都答對嗎？",fontsize=21,weight="bold")
    fig.text(.05,.878,"同一張鳥照分別搭配同種與異種來源背景。兩次都判對才計分，數字越高越好。",color=MUTED)
    for row,part in enumerate(("bg","fg")):
        for col,(model,title) in enumerate(zip(MODELS,NAMES)):
            ax=axes[row,col]
            ax.grid(axis="y",alpha=.22)
            ax.set_ylim((27,60) if not row else (0,54))
            ax.set_xticks(LEVELS,TICKS)
            ax.set_xlim(-1.8,9.75)
            if col==0: ax.set_ylabel("兩次都答對（%）")
            ax.set_title(title+"   /   "+("只模糊背景" if not row else "只模糊鳥身"),fontsize=13)
            both=[series(model,m,part,"both_pct") for m in BASE]
            for j,(method,c,y) in enumerate(zip(BASE,COLORS,both)):
                ax.plot(LEVELS,y,color=c,marker=("o","s")[j],ms=6,lw=2.2,label=method)
                for i in (0,3):
                    offset = (6 if y[i]>both[1-j][i] else -6) if abs(y[i]-both[1-j][i])<5 else 0
                    ax.annotate(f"{y[i]:.2f}%",(LEVELS[i],y[i]),xytext=(-6 if i==0 else 7,offset),
                                textcoords="offset points",ha="right" if i==0 else "left",
                                color=c,va="center",weight="bold",fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.974,.952),frameon=False,ncol=2)
    save(fig,"01_correct","7,557 張測試照，三個種子的平均。橫軸是高斯模糊標準差 0、2、4、8 像素。上下兩列使用不同縱軸範圍。")
    for part,tag in (("fg","鳥身"),("bg","背景")):
        fig,axes=plt.subplots(2,3,figsize=(13.6,8.1))
        fig.subplots_adjust(left=.075,right=.974,top=.785,bottom=.12,wspace=.22,hspace=.39)
        fig.text(.045,.936,"只模糊"+tag+"，換景時的反應怎麼變？",fontsize=20,weight="bold")
        fig.text(.045,.877,"左欄看兩個背景的原始分類分數差異，中欄看答案有沒有變，右欄檢查是否固定猜錯同一種鳥。",color=MUTED)
        for row,(model,title) in enumerate(zip(MODELS,NAMES)):
            for col,(key,label,cap) in enumerate(zip(("raw","flip_pct","stable_wrong_pct"),
                    ("原始背景反應","改變答案（%）","相同錯答（%）"),(3.6,100,24))):
                ax=axes[row,col]
                ax.set_title(label,fontsize=13)
                ax.grid(axis="y",alpha=.2)
                ax.set_ylim(0,cap)
                ax.set_xticks(LEVELS,TICKS)
                if not col: ax.set_ylabel(title,weight="bold")
                for j,(m,c) in enumerate(zip(BASE,COLORS)):
                    ax.plot(LEVELS,series(model,m,part,key),lw=2.3,color=c,marker=("o","s")[j],label=m)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.975,.956),frameon=False,ncol=2)
        save(fig,"02_response_"+part,"每個模糊程度下，兩次都答對、改變答案、相同錯答三種情況合計為 100%。反應越小只代表分類分數變化越小。")


def report(data):
    def fig(name,caption):
        b64=base64.b64encode((FOLDER/(name+".png")).read_bytes()).decode("ascii")
        return f'<figure><img src="data:image/png;base64,{b64}" alt="{escape(caption)}"><figcaption>{caption}</figcaption></figure>'
    intervals = read_csv(DEST/"groupdro_vs_erm.csv")
    controls = read_csv(DEST/"controls.csv")
    html=f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>背景變模糊後，還認得鳥嗎？</title><style>{STYLE}</style>
<header><small>ML_BIRD　 /　 V2 延伸實驗　 /　 2026.12.16</small>
<h1>背景變模糊後，還認得鳥嗎？</h1>
<p>7,557 張測試照　·　四種清晰度　·　30 組既有分類器　·　兩種實拍背景來源</p>
<nav><a href="#acc">答對率</a><a href="#resp">背景反應</a><a href="#maps">特徵圖與 Grad-CAM</a><a href="#all">完整比較</a><a href="#method">方法與限制</a></nav></header>
<section id="acc"><h2>鳥身清楚時，GroupDRO 較能在兩種背景都認對</h2>
<p>背景重度模糊時，ResNet-50 的兩次都答對比例從 42.79% 升到 50.83%，EUPE 從 42.23% 升到 48.50%。比較對象是同一清晰度下的 ERM 與 GroupDRO。</p>
<p>改為模糊鳥身後，兩個模型的辨識率都大幅下降。重度模糊時，ResNet-50 還有小幅改善，EUPE 則出現更多「兩次都猜錯同一類」的情況。只看答案較少改變，會漏掉這個代價。</p></section>"""
    html+=fig("00_inputs","高斯模糊能減少細節，無法消除所有背景資訊。移除背景的灰底測試獨立列在文末。")
    html+=fig("01_correct","上排沿用清楚的鳥，檢查移除背景細節的效果。下排刻意削弱鳥身特徵，檢查模型在較難條件下的表現。")
    html+='<section><h2>重度模糊下，兩次都答對的比例</h2>'
    values=[]
    for part,text in (("bg","背景"),("fg","鳥身")):
        for model,title in zip(MODELS,NAMES):
            r=next(r for r in intervals if r["model"]==model and r["part"]==part and r["metric"]=="both_pct" and r["sigma"]=="8")
            values.append([text,title]+[f'{float(data[model,m,part,8]["both_pct"]):.2f}%' for m in BASE]+
                          [f'{float(r["GroupDRO_minus_ERM"]):+.2f}',f'[{float(r["lo"]):+.2f}, {float(r["hi"]):+.2f}]'])
    html+=table(["模糊區域","模型","ERM","GroupDRO","差異（百分點）","95% 信賴區間"],values)
    html+='</section><section id="resp"><h2>把答對率和對背景的反應分開</h2><p>固定重度模糊的鳥身、只換背景，GroupDRO 的原始分數反應比 ERM 低，ResNet-50 從 3.21 降到 2.80，EUPE 從 2.89 降到 1.72。即使鳥變難認，這項差異仍在。但 EUPE 的相同錯答比例從 7.52% 增到 16.76%，換景時穩定也可能是一直猜錯。</p></section>'
    html+=fig("02_response_fg","鳥身模糊程度提高時，即使使用 GroupDRO，兩個模型在重度模糊下仍有超過 75% 的鳥照會因換景改變答案。")
    html+=fig("02_response_bg","留意左上圖。背景重度模糊時，ResNet-50 的原始背景反應在 GroupDRO 為 2.15，略高於 ERM 的 2.13。較高的答對率不保證分數反應較低。")
    html+='<section id="maps"><h2>同一組特徵，分類器如何使用？</h2><p>看圖時先比較上下兩排，再看右邊兩欄。第二欄是兩種方法共用的特徵強度，沒有指定鳥種。右兩欄是以真實類別麻雀為目標的 Grad-CAM。模型猜錯時，圖仍在解釋麻雀分數，並未解釋錯誤類別本身。</p><p>青線標出鳥身。熱區是局部梯度加權後的正向訊號，無法告訴我們模型只用了哪個區域。特徵可能混合周邊資訊，熱點落在鳥身上也不能排除背景影響。</p></section>'
    for model,title,good,bad in (("resnet50",NAMES[0],17,94),("eupe_vitt16",NAMES[1],76,71)):
        html+=fig(f"map_{model}_{good}",title+" 改善案例。換成異種來源背景後，ERM 判錯，GroupDRO 仍答對。")
        html+=fig(f"map_{model}_{bad}",title+" 反例。面對異種來源背景，ERM 答對，GroupDRO 判錯。")
    html+='<section id="all"><h2>五種訓練方法的完整比較</h2><p>每一格為三個固定種子的平均。展開各列可查看全部程度。兩種背景都答對、改變答案、相同錯答三者互斥。</p></section>'
    for model,title in zip(MODELS,NAMES):
        for part,label in (("bg","只模糊背景"),("fg","只模糊鳥身")):
            cells=[]
            for s,tick in zip(LEVELS,TICKS):
                for m in METHODS:
                    r=data[model,m,part,s]
                    cells.append([tick,m]+[f'{float(r[k]):.2f}' for k in ("same_pct","cross_pct","both_pct","flip_pct","stable_wrong_pct","raw","calibrated")])
            html+=f'<details><summary>{title}　/　{label}</summary>'+table(
                ["程度","方法","同種 %","異種 %","都對 %","改答 %","同錯 %","原始反應","校準反應"],cells)+'</details>'
    html+='<section><h2>移除對照與五種背景測試</h2><p>灰底只保留鳥身，純背景使用同種來源的背景單獨預測。五景全對要求同一隻鳥在兩張實拍背景和三張生成背景下都能正確辨識。下表是獨立的準確率指標。</p>'
    cells=[]
    for model,title in zip(MODELS,NAMES):
        for method in METHODS:
            subset=[r for r in controls if r["method"]==method and r["model"]==model]
            cells.append([title,method]+[f"{mean(float(r[k]) for r in subset):.2f}" for k in ("original","gray","background_only","all_five")])
    html+=table(["模型","方法","原圖 %","灰底 %","純背景 %","五景全對 %"],cells)+'</section>'
    html+="""<section id="method"><h2>如何重現與解讀</h2>
<p>每次固定同一張測試鳥照，搭配同種與異種來源的真實背景。使用 256 × 256 畫面及既有遮罩。背景先模糊再貼上清楚的鳥。模糊鳥身時只對遮罩內像素做正規化高斯卷積，避免原背景滲入。模糊不能完全移除線索，也可能引入不自然的邊界。</p>
<p>重用 V1 的清楚與中度模糊特徵，並核對其逐張分類結果。新增標準差 2 和 8 的兩個程度，各 30,228 個畫面，均以相同兩個凍結模型與 30 個既有分類器評估。四級模糊只用兩種實拍來源。每張照片的背景反應是兩個背景之間 20 類中心化 Logit 差的均方根，與先前五景的十組平均不能直接混用。校準使用既有驗證集溫度。</p>
<p>先按照片平均三個種子，使用 886 個攝影者群組配對重抽 4,000 次。95% 區間取第 2.5 和 97.5 百分位，固定這批背景與分類器，不估計重新訓練的變異。模糊改變可見資訊量，但無法保證不同方法擁有相同的前景辨識能力。</p>
<p>特徵圖取 ResNet-50 的 layer4 輸出或 EUPE 最後一層注意力前正規化的輸入，逐位置計算特徵向量長度。Grad-CAM 使用 layer4 或最後一層 norm1 輸出，EUPE 排除非影像 token。對真實類別的原始分數求梯度，逐通道取空間平均後加權特徵、保留正值，再放大 8 × 8 或 16 × 16 的圖。右兩欄使用同一張圖中的最大值縮放，不可跨案例比較絕對亮度。</p>
<p>範例沿用 V2 既有四張麻雀照與種子 20261201，包含正反例。熱圖重算的 16 個分類答案均與原始預測相符。案例為說明用，無法代表全部鳥種。</p></section>"""
    credits=read_csv(DEST.parent/"credits.csv")
    html+='<details><summary>範例影像出處與授權</summary><p>原照片經裁切、鳥身遮罩合成、局部模糊或熱圖疊加。案例 1 為退步，案例 2 為改善。</p>'
    html+=table(["模型","案例","素材","作者","來源","授權"],[[r["model"],r["example"],r["role"],escape(r["author"]),
         f'<a href="{escape(r["observation"])}">iNaturalist</a>',f'<a href="{escape(r["license"])}">{escape(r["license"])}</a>'] for r in credits])
    (DEST/"report.html").write_text(html+"</details></html>",encoding="utf-8")


if __name__=="__main__":
    data={(r["model"],r["method"],r["part"],int(r["sigma"])):r for r in read_csv(DEST/"averages.csv")}
    assert len(data)==80
    cams=read_csv(DEST/"cam_predictions.csv")
    assert len(cams)==16 and all(r["displayed_fp32"]==r["v1_fp16"] for r in cams)
    for r in data.values():
        assert abs(sum(float(r[k]) for k in ("both_pct","flip_pct","stable_wrong_pct"))-100)<1e-6
    photos()
    charts(data)
    report(data)

