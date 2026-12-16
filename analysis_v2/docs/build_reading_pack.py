"""Build the 2026-12-16 reading pack from the completed replay. No model execution."""
from pathlib import Path
import csv
from html import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/v1_heads_20261216"
OUT = ROOT / "output"
PDF = OUT / "pdf/圖表比較指南.pdf"
PDF.parent.mkdir(parents=True, exist_ok=True)
pages = [
    ("前景與背景", "鳥更好認了，還是背景影響變小了？",
     "先固定一個模型，從 ① ERM（一般訓練）看到 ③ GroupDRO。再去另一個模型檢查方向是否一致。",
     [("charts/02_foreground","前景辨識與背景反應","看點往哪裡移",
        "向右代表灰底鳥照更容易認對。向下代表固定同一隻鳥、換五種背景時，分類分數變動較小。",
        "兩個模型都往右下移。前景辨識提升和背景反應下降同時出現。"),
      ("charts/03_reductions","背景反應降幅","看同一列的兩種顏色",
        "在 GroupDRO 那一列，藍點是原始分數，綠點是校準後的分數。兩點都在零的右邊，代表兩種算法方向一致。",
        "EUPE 的降幅分別為 47.1% 和 42.5%。這是分數變動的降幅，無法換算成內部權重。"),
      ("charts/04_paired","逐張配對","看斜線下方的點","每個點是一張鳥照。線下代表 GroupDRO 校準後的背景反應較小。","三欄是三個種子。線下比例和答對率是兩個不同指標。"),
      ("charts/05_species","鳥種熱力圖","沿著 GroupDRO 欄往下讀","先看每個鳥種的正負號，再比顏色深淺。","兩個模型各有 20 種鳥的校準後平均反應下降，個別照片仍可能例外。")],
     "灰底準確率變化", ["ResNet-50   +7.97 個百分點","EUPE   +12.50 個百分點"],
     "單看答對率，無法判斷模型對背景變化的反應。請連同 A2 一起看。"),
    ("模糊實驗", "背景變模糊，還能兩次都認對嗎？",
     "同一隻鳥分別搭配同種與異種來源的實拍背景。兩次都答對才計分。先讀同一欄，固定模型再換模糊區域。",
     [("blur/charts/01_correct","兩個背景都答對","先看上排，再看下排",
        "看右上 EUPE 圖最右端。只模糊背景時，綠線 GroupDRO 為 48.50%，高於藍線 ERM 的 42.23%。",
        "看右下相同位置。只模糊鳥身時，綠線為 5.07%，低於藍線的 6.42%。上下排刻度不同，請讀數字。"),
      ("blur/charts/02_response_fg","鳥身模糊後的反應","沿著 EUPE 下排往右看",
        "重度模糊時，左圖的原始背景反應由 2.89 降到 1.72。中圖顯示答案較少改變，右圖卻顯示兩次都猜錯同一類的比例上升。",
        "同樣條件下，ResNet-50 的原始反應也從 3.21 降至 2.80。兩個模型的 GroupDRO 仍有超過 75% 的照片換景後改了答案。"),
      ("blur/charts/02_response_bg","背景模糊後的反應","對照 B1 的上排","看左上圖的重度模糊端點。ResNet-50 的原始背景反應為 ERM 2.13、GroupDRO 2.15。","即使兩次都答對的比例提高，原始分數的背景反應也未必下降。"),
      ("blur/charts/00_inputs","模糊程度示範","從左到右確認改了哪裡","上排只模糊背景，下排只模糊鳥。","最右欄把一個區域移除，與四級模糊分開解讀。")],
     "EUPE 鳥身重度模糊時的相同錯答率", ["ERM   7.52%","GroupDRO   16.76%"],
     "模型較少改答案，也可能因為它兩次都猜錯同一種鳥。請把穩定性和正確性一起看。"),
    ("熱圖案例", "熱區落在鳥身上，就能答對嗎？",
     "兩例的真實鳥種都是麻雀。每張圖先上下比較背景，再左右比較兩個分類器。青線標出鳥身，請先讀圖下的答案。",
     [("blur/charts/map_eupe_vitt16_76","EUPE 改善案例","看下排，誰還認得麻雀？",
        "上排兩個方法都答對。下排換成異種來源背景，ERM 猜成金背鳩，GroupDRO 仍答麻雀。",
        "兩個熱區都在鳥身附近，答案卻不同。熱圖顯示和麻雀分數有關的區域，不能取代預測結果。"),
      ("blur/charts/map_eupe_vitt16_71","EUPE 退步案例","同樣的讀法，結果反過來",
        "上排仍然都答對。下排 ERM 答對麻雀，GroupDRO 卻猜白頭翁，即使熱區在鳥身上也會判錯。",
        "每張圖有自己的色階。不要跨圖比較亮度，也不要用兩張照片推估整體成功率。"),
      ("blur/charts/map_resnet50_17","ResNet 改善案例","用另一個模型檢查正例","下排 ERM 猜成黑冠麻鷺，GroupDRO 答對麻雀。","兩邊都固定畫麻雀的 Grad-CAM。"),
      ("blur/charts/map_resnet50_94","ResNet 退步案例","再看另一張麻雀","下排 ERM 答對麻雀，GroupDRO 猜成夜鷺。","右兩欄只顯示對麻雀分數的正向反應。")],
     "先辨認圖層", ["第二欄   共用特徵強度","右兩欄   麻雀的 Grad-CAM"],
     "用熱圖示範成功與失敗。要判斷模型整體是否較少受背景影響，回到 A2 和 B1。"),
    ("控制與取捨", "換背景時更穩，原圖也更準嗎？",
     "先看控制構圖後的結果，再回到自然原圖。這兩個問題需要不同的照片與評估指標。",
     [("charts/07_matched","固定背景比較","同一種顏色，從 ERM 看到 GroupDRO",
        "1,904 對鳥照各自共用相同背景，鳥種不同，大小和位置相近。左圖越右越準。右圖越左，換景相對換鳥的反應越小。",
        "比值下降也可能來自換鳥反應增大。配合 A2 看換景反應本身有沒有下降。"),
      ("charts/06_tradeoff","原圖準確率與代價","回到原圖，看點往左多少",
        "以 ① ERM 為基準，向上代表校準後背景反應減少，向左代表原圖準確率下降。這張圖理想方向是右上，和 A1 不同。",
        "③ GroupDRO 的背景反應下降較多。② MixedERM 的原圖損失較小，兩個模型各約 1.66、3.58 個百分點。"),
      ("charts/01_examples_resnet50","ResNet 五景預測","每列固定鳥，逐欄換背景","綠字是答對，紅字是答錯。比較同一欄的兩種方法。","第一列與第二列刻意展示相反的結果，避免只看成功案例。"),
      ("charts/01_examples_eupe_vitt16","EUPE 五景預測","把 C1、C2 延伸到五種背景","第一列對應 C2，第二列對應 C1。最左邊兩欄使用實拍背景。","先看兩張實拍背景，再看右邊三張生成背景是否維持正確。")],
     "GroupDRO 原圖準確率變化", ["ResNet-50   -8.13 個百分點","EUPE   -13.05 個百分點"],
     "在這批測試照上，GroupDRO 減少了換景造成的分數變動，但犧牲了原圖準確率。")
]
gallery={}
for letter,(name,question,lead,items,*_) in zip("ABCD",pages):
    folder=OUT/(letter+"_"+name)
    folder.mkdir(exist_ok=True)
    for num,(src,title,*_) in enumerate(items,1):
        ident=letter+str(num)
        img=folder/(ident+"_"+title+".png")
        original=RUN/(src+".png")
        blob=original.read_bytes()
        if img.exists() and img.read_bytes()!=blob:
            raise ValueError(f"Output differs: {img}")
        if not img.exists():
            img.write_bytes(blob)
        gallery[ident]=img

with (RUN/"credits.csv").open(encoding="utf-8-sig") as f:
    credits=list(csv.DictReader(f))

for font,path in [("jh","msjh.ttc"),("bd","msjhbd.ttc")]:
    fonts.registerFont(TTFont(font,"C:/Windows/Fonts/"+path))
W,H=804,986
pdf=Canvas(str(PDF),pagesize=(W,H),pageCompression=1)
pdf.setTitle("換了背景還認得鳥嗎？｜ML_BIRD 讀圖指南")
pdf.setAuthor("ML_BIRD")
ink,teal,muted,rule,pale,ochre="#132F45","#007669","#486077","#D2DEDF","#EAF6F3","#B14C29"
def box(x,y,w,h,c):
    pdf.setFillColor(HexColor(c))
    pdf.rect(x,H-y-h,w,h,stroke=0,fill=1)
def text(x,y,v,size=12,c=ink,bold=False,right=False):
    pdf.setFillColor(HexColor(c))
    pdf.setFont("bd" if bold else "jh",size)
    (pdf.drawRightString if right else pdf.drawString)(x,H-y,v)
def paragraph(x,y,v,width=204,size=13,step=21,c=ink,bold=False):
    import re
    f="bd" if bold else "jh"
    line=""
    for word in re.findall(r"[A-Za-z0-9./%+_-]+|.",v):
        if fonts.stringWidth(line+word,f,size)>width and word not in "，。！？、）":
            text(x,y,line,size,c,bold)
            line=""
            y+=step
        line=(line+word).lstrip()
    if line:
        text(x,y,line,size,c,bold)
    return y
def drawchart(key,top):
    path=gallery[key]
    with Image.open(path) as img:
        w,h=img.size
    scale=min(494/w,310/h)
    dw,dh=w*scale,h*scale
    box(32,top,498,314,rule)
    box(33.5,top+1.5,495,311,"#ffffff")
    pdf.drawImage(str(path),32+(498-dw)/2,H-top-157-dh/2,dw,dh)
def clear_label(ident,top,title):
    box(548,top,34,24,teal)
    text(556,top+17,ident,12,"#ffffff",True)
    text(590,top+17,title,13,ink,True)
def title_block(code, section, heading, subtitle):
    pdf.bookmarkPage(code)
    pdf.addOutlineEntry(section, code)
    box(0,0,W,6,teal)
    text(32,35,"ML_BIRD     /     V2  讀圖指南       •       "+section,12,teal,True)
    text(772,35,"7,557 張測試照    /    20 種鳥    /    三個種子",11,muted,right=True)
    text(32,78,heading,26,ink,True)
    text(32,108,subtitle,13,muted)

def footer(no,caption):
    box(32,942,740,1,rule)
    text(32,964,"2026.12.16    /    本機 V1 重現    ·    "+caption,10.5,muted)
    text(772,964,f"{no}    /    6",11,teal,True,True)
    pdf.showPage()

def read_results(name):
    with (RUN/name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

from statistics import mean
models={"resnet50":"ResNet-50","eupe_vitt16":"EUPE"}
methods=("ERM","GroupDRO")
control=read_results("blur/controls.csv")
matched=read_results("foreground_control.csv")
blur={(r["model"], r["part"], int(r["sigma"]), r["method"]):r
      for r in read_results("blur/averages.csv")}
intervals={(r["model"],r["part"]):r for r in read_results("blur/groupdro_vs_erm.csv")
           if r["metric"]=="both_pct" and r["sigma"]=="8"}

def avg(rows,m,t,key):
    values=[float(r[key]) for r in rows if r["model"]==m and r["method"]==t]
    assert len(values)==3
    return mean(values)

def row(y, columns, labels, height=33, header=False, highlight=False):
    bg=ink if header else pale if highlight else "#F5F7FA"
    box(32,y,740,height-1,bg)
    for j,(x,s) in enumerate(zip(columns,labels)):
        color="#ffffff" if header else teal if highlight else ink
        size=12 if header else 13
        text(x,y+height/2+4.5,s,size,color,header or highlight,right=j>=2)

def score_page():
    title_block("score","評分方式","換了背景，模型還能認對同一隻鳥嗎？",
                "用相同測試照比較一般訓練的 ERM 與加強弱勢群組表現的 GroupDRO。沿用 V1 分類器權重，這次只更新評分方式。")
    box(32,132,740,86,pale)
    box(32,132,4,86,teal)
    text(50,160,"為什麼只看準確率和翻轉率還不夠？",16,teal,True)
    text(50,186,"假設照片裡是麻雀。換背景前後都猜麻雀，或兩次都猜白頭翁，翻轉率都是 0%。",13.5)
    text(50,206,"即使兩次都答對，換背景仍可能讓各鳥種的分數大幅變動。因此我們同時檢查答案和分數。",13.5)
    text(32,256,"01   所有背景都認對，才得一分",17,ink,True)
    text(32,284,"每張鳥照在指定背景下全答對得 1 分，只要有一次錯就得 0 分。把得分加總，除以測試鳥照數，就是全對率。",13)
    text(32,305,"兩景用同種、異種鳥照提供的實拍背景。五景再加上生成的水域、林地和開闊地。請在同一欄比較訓練方法。",13,muted)
    cols=(46,195,484,621,756)
    row(322,cols,["模型","方法","兩景全對率","五景全對率","兩景翻轉率"],header=True)
    n=0
    for m,name in models.items():
        for method in methods:
            r=blur[m,"bg",0,method]
            pct=[float(r["both_pct"]),avg(control,m,method,"all_five"),float(r["flip_pct"])]
            row(355+32*n,cols,[name,method]+[f"{x:.2f}%" for x in pct],height=32,highlight=method=="GroupDRO")
            n+=1
    text(32,506,"以 EUPE 為例，五景全對率從 12.80% 升到 25.65%。這表示有更多鳥照在五種背景下都能認對。",13,teal,True)
    text(32,551,"02   分別衡量換背景與換鳥對分類分數的影響",17,ink,True)
    text(32,578,"取模型轉成機率前的 20 個分類分數（Logits）。每張圖先減掉該圖的平均分數，再算兩張圖各類分數差的均方根。",12.8)
    for i,(label,explain) in enumerate([
            ("D_B    背景反應","固定鳥身，只換背景。五景取 10 組配對的平均。數值越小，換背景引起的分數變化越小。"),
            ("D_F    前景反應","固定同一張背景，換成大小與位置相近的另一鳥種。反應大只表示分數改變多，仍要看有沒有答對。"),
            ("R = D_B / D_F","比較換背景和換鳥的反應。分子變小或分母變大都會讓比值下降，所以要把兩項拆開看。")]):
        y=598+45*i
        box(32,y,123,41,pale)
        text(43,y+25,label,12.5,teal,True)
        end=paragraph(168,y+16,explain,591,12.6,17)
        assert end-y<=35
    cols=(46,195,478,619,756)
    row(750,cols,["配對子集","方法","D_B 原始值","D_F 原始值","比值 R"],height=30,header=True)
    n=0
    for m,name in models.items():
        for method in methods:
            nums=[avg(matched,m,method,k) for k in ("matched_bg_raw","fg_raw","matched_bg_to_fg")]
            row(780+28*n,cols,[name,method]+[f"{x:.3f}" for x in nums],height=28,highlight=method=="GroupDRO")
            n+=1
    text(32,911,"上表使用 1,904 對照片。先算每個種子的比值再平均，因此與表中兩個平均分數直接相除略有差異。",11,muted)
    text(32,929,"下一頁 A2 的降幅 =（1 - 方法平均背景反應 / ERM 平均背景反應）× 100%。校準使用驗證集原圖調整各分類器的分數尺度。",10.8,muted)
    footer(1,"對照第 2 頁 A1、A2 與第 6 頁 D1")

def blur_page():
    title_block("design","模糊實驗設計","為什麼要分開模糊鳥和背景？",
                "每次只模糊一個區域。先選同一個模型和同一個模糊程度，再比較 ERM 與 GroupDRO 在兩種背景下的答案。")
    path=gallery["B4"]
    with Image.open(path) as im:
        width=684
        height=im.height*width/im.width
    pdf.drawImage(str(path),(W-width)/2,H-124-height,width,height)
    box(32,468,362,115,pale)
    box(410,468,362,115,"#EEF2F8")
    for x,head,body in [
        (47,"上排   只模糊背景，鳥身清楚","減少樹葉、水紋等細節，測試模型能否維持辨識能力。比較兩景全對率，確認換了背景也能認對。"),
        (425,"下排   只模糊鳥身，背景清楚","減少羽毛、喙等線索，檢查清楚的鳥身是否掩蓋了背景干擾。分數變動較小時，也要確認答案是否正確。")]:
        text(x,496,head,14.5,teal if x<400 else ink,True)
        assert paragraph(x,522,body,330,13.2,20)<=569
    text(32,618,"重度模糊時，哪一種方法還能在兩個背景都認對？",17,ink,True)
    text(32,644,"差值為 GroupDRO 減 ERM，正值代表改善。括號內是按攝影者群組配對重抽 4,000 次得到的 95% 信賴區間。",12.5,muted)
    cols=(46,161,390,503,604,755)
    row(660,cols,["模糊區域","模型","ERM","GroupDRO","差值（百分點）","95% 信賴區間"],height=32,header=True)
    n=0
    for part,region in [("bg","背景"),("fg","鳥身")]:
        for m,name in models.items():
            rates=[float(blur[m,part,8,t]["both_pct"]) for t in methods]
            r=intervals[m,part]
            d,lo,hi=[float(r[k]) for k in ("GroupDRO_minus_ERM","lo","hi")]
            assert abs(rates[1]-rates[0]-d)<1e-8
            row(692+31*n,cols,[region,name]+[f"{x:.2f}%" for x in rates]+[f"{d:+.2f}",f"[{lo:+.2f}, {hi:+.2f}]"],height=31,highlight=part=="bg")
            n+=1
    text(32,841,"背景模糊時，兩個模型的 GroupDRO 都較常答對。鳥身模糊時，ResNet-50 有改善，EUPE 則退步。",13,teal,True)
    text(32,865,"模糊後仍有輪廓和色塊。移除對照另計，不能當成再高一級的模糊。差值先用未四捨五入的分數計算。",12,muted)
    text(32,888,"下一頁 B1 看四個程度的趨勢，B2 檢查鳥身模糊時，較少改答案是否伴隨更多相同錯答。",12,ink)
    x=32
    for cell in credits:
        if cell["model"]!="resnet50" or cell["example"]!="2" or cell["role"]=="same":
            continue
        s=("B4  鳥身 " if cell["role"]=="bird" else "    /    背景 ")+cell["author"]
        text(x,923,s,10,teal)
        wid=fonts.stringWidth(s,"jh",10)
        pdf.linkURL(cell["observation"],(x,H-925,x+wid,H-912),relative=0,thickness=0)
        x+=wid
    text(772,923,"iNaturalist  ·  CC BY-NC 4.0  ·  裁切、合成與模糊。點作者查看來源。",9,muted,right=True)
    pdf.linkURL("https://creativecommons.org/licenses/by-nc/4.0/",(463,H-931,772,H-910),relative=0,thickness=0)
    footer(3,"B4 模糊程度示範    /    兩種背景只使用實拍來源")

score_page()
for page,(name,question,lead,items,label,stats,insight) in enumerate(pages,1):
    if page==2:
        blur_page()
    letter="ABCD"[page-1]
    title_block(letter,letter+"   "+name,question,lead)
    for i,(src,title,read,desc,meaning) in enumerate(items[:2]):
        top=134+i*335
        ident=letter+str(i+1)
        drawchart(ident,top)
        clear_label(ident,top+7,title)
        y=paragraph(548,top+65,read,222,16,24,teal,True)
        y=paragraph(548,y+31,desc,217,13.3,21)
        y=paragraph(548,y+32,meaning,217,13.3,21,muted)
        assert y-top<312,(ident,y-top)
    box(32,808,740,91,pale)
    box(32,808,4,91,teal)
    text(50,833,label,11,teal,True)
    text(50,858,stats[0],12.5,ink,True)
    text(50,879,stats[1],12.5,ink,True)
    box(288,824,1,59,"#B5D9D1")
    y=paragraph(309,844,insight,440,14,23,ink,True)
    assert y<=890
    if page==3:
        for n,item in enumerate((2,1)):
            x=32
            for t,cell in enumerate([r for r in credits if r["model"]=="eupe_vitt16" and r["example"]==str(item)]):
                msg=(f"C{n+1}  " if t==0 else "  /  ")+("鳥身、同種、異種".split("、")[t])+" "+cell["author"]
                text(x,916+n*14,msg,9,teal)
                wid=fonts.stringWidth(msg,"jh",9)
                pdf.linkURL(cell["observation"],(x,H-918-n*14,x+wid,H-905-n*14),relative=0,thickness=0)
                x+=wid
        text(772,925,"iNaturalist  ·  CC BY-NC 4.0  ·  裁切、合成及熱圖。點作者查看來源。",9,muted,right=True)
        pdf.linkURL("https://creativecommons.org/licenses/by-nc/4.0/",(465,H-931,772,H-912),relative=0,thickness=0)
    else:
        note=["五種背景含兩張實拍與三張生成圖。準確率相減用百分點，反應降幅用百分比。","四級模糊的標準差為 0、2、4、8 像素。此處只比兩張實拍背景，不能直接與 A2 的五景降幅比較。","","配對照的鳥身面積比最多 1.10，中心距離不超過圖寬的 5%。姿勢與輪廓仍有差異。"][page-1]
        text(32,924,note,10.5,muted)
    footer((2,4,5,6)[page-1],"延伸閱讀     "+letter+"3  "+items[2][1]+"      "+letter+"4  "+items[3][1])
pdf.save()

html = """<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ML_BIRD｜四組圖表比較指南</title>
<style>
*{box-sizing:border-box}body{max-width:1360px;margin:auto;padding:22px;background:#f0f5f5;color:#142f45;font:16px/1.7 "Microsoft JhengHei",sans-serif}
header,section,footer{padding:24px 32px;margin-bottom:22px;background:white;border-radius:10px}
header{background:#123146;color:white}header a,header small{color:#a7ede2}header small{letter-spacing:.08em}
h1,h2,h3,p{margin:0 0 .6em}h1,h2{line-height:1.35}h1{font-size:clamp(23px,4vw,36px)}
nav{display:flex;flex-wrap:wrap;gap:8px 26px}a{color:#00675e;text-underline-offset:4px}
article{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
figure{margin:0;border:1px solid #d5e1e5;border-radius:8px;padding:18px;display:flex;flex-direction:column;justify-content:start}
img{width:100%;display:block}b{color:#00675e}small{color:#526879}
summary{cursor:pointer;color:#00675e;font-weight:bold;margin:18px 0 10px}summary:hover,a:hover{text-decoration:underline}
aside{border-left:4px solid #007669;background:#e9f7f4;padding:14px 16px;margin-top:18px}
@media(max-width:900px){article{grid-template-columns:1fr}body{padding:10px}header,section,footer,figure{padding:14px}}
</style>
<header id="top"><small>ML_BIRD　 /　2026.12.16　本機結果　 /　7,557 張測試照　 /　20 種鳥</small>
<h1>換了背景，模型還認得鳥嗎？</h1>
<p>先看同一個模型的 ERM 和 GroupDRO，再比較兩個模型的方向。每組前兩張圖對應 PDF 同一頁。點圖片可看原尺寸。</p>
<nav><a href="pdf/圖表比較指南.pdf">六頁 PDF（含評分方式與模糊實驗）</a>"""
for l,page in zip("ABCD",pages):
    html+=f'<a href="#{l}">{l}　{page[0]}</a>'
html+='</nav></header>'
for l,(name,question,lead,items,label,stats,insight) in zip("ABCD",pages):
    html+=f'<section id="{l}"><h2>{l}　{question}</h2><p>{lead}</p><article>'
    for i,(_,title,hint,read,learn) in enumerate(items,1):
        ident=l+str(i)
        src=gallery[ident].relative_to(OUT).as_posix()
        if i==3:
            html+=f'</article><aside><b>{label}　</b>{"　 /　".join(stats)}<br>{insight}</aside><details><summary>延伸比較　{l}3 {items[2][1]}　與　{l}4 {items[3][1]}</summary><article>'
        html+=f'<figure><h3>{ident}　{title}</h3><a href="{src}" target="_blank" rel="noopener"><img alt="{title}" src="{src}" loading="lazy"></a><figcaption><b>{hint}</b><p>{read}</p><p>{learn}</p></figcaption></figure>'
    html+='</article></details><a href="#top">回到索引</a></section>'
html+='<footer><h3>資料與圖片來源</h3><p>固定 V1 權重。統計圖以三個種子呈現，單張案例採用種子 20261201。A 組比較五種背景，B 組只看兩種實拍背景，兩組的反應數值不能直接相減。圖內原編號沿用原報告，請按 A1 至 D4 檔名對照本指南。</p><details><summary>查看 iNaturalist 作者與授權</summary>原照片經裁切、遮罩合成、局部模糊或疊加熱圖。生成背景沿用 V1 的 OpenAI ImageGen 圖集。<ul>'
for row in credits:
    img={("resnet50","1"):"C4 / D3 上排",("resnet50","2"):"C3 / D3 下排 / B4 示範來源",("eupe_vitt16","1"):"C2 / D4 上排",("eupe_vitt16","2"):"C1 / D4 下排"}[row["model"],row["example"]]
    role={"bird":"鳥身","same":"同種來源","cross":"異種來源"}[row["role"]]
    html+=f'<li>{img}　{role}　<a href="{escape(row["observation"])}">{escape(row["author"])}</a>　<a href="{escape(row["license"])}">{escape(row["license"])}</a></li>'
html+='</ul></details></footer></html>'
(OUT/"00_讀圖索引.html").write_text(html,encoding="utf-8")


