"""Render a portable HTML report with the charts embedded, using only local results."""
from pathlib import Path
from html import escape
import argparse
import base64
import statistics

from analyze_existing import read_csv, MODELS, METHODS
from compute_sensitivity import default_data_dir, load_json

NAMES = ("ResNet-50", "EUPE ViT-T/16")

STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1150px;color:#132f44;background:#f2f6f8;
font:16px/1.75 "Microsoft JhengHei",sans-serif;font-variant-numeric:tabular-nums}
header,section,figure,details{margin:18px 12px;border:1px solid #d7e0e6;border-radius:12px;background:white;padding:24px 36px}
header{background:#112f45;color:white;padding:34px 36px}
header p{color:#e0edf2}h1,h2,h3{margin:.2em 0 .5em;line-height:1.4}
h1{font-size:clamp(24px,3.6vw,38px)}h2{font-size:23px}h3{font-size:18px}
p{margin:.65em 0}small,figcaption{color:#466076}header small{color:#a6e1d6;letter-spacing:.08em}
nav{display:flex;flex-wrap:wrap;gap:8px 22px}nav a{color:#b3ece6}
a{color:#00675d;text-underline-offset:4px}strong,.pos{color:#00685f}.neg{color:#ab401f}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{padding:9px 10px;border-bottom:1px solid #dfe7ec;text-align:right}
th{color:#496379;background:#f4f7fa}td:first-child,th:first-child{text-align:left}
tr.focus{background:#eaf8f5;font-weight:700}figure{padding:8px 8px 14px}
figcaption{padding:0 24px;font-size:15px}img{width:100%;display:block}
summary{cursor:pointer;font-weight:bold}code{overflow-wrap:anywhere}
@media(max-width:700px){section,header,details{padding:18px}figure{margin:10px 0}}
@media print{body{background:white}section,figure,tr{break-inside:avoid}nav{display:none}header,header small,header p{color:#132f44}}
"""


def table(headers, rows):
    text = '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers) + '</tr></thead><tbody>'
    for row in rows:
        highlight = ' class="focus"' if "GroupDRO" in row else ""
        text += f'<tr{highlight}>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>'
    return text + '</tbody></table></div>'


def fmt(x):
    return f'{x:+.2f}'


def build(out, run):
    status = load_json(run/"status.json")
    evaluation = load_json(run/"results/evaluation.json")
    rt = load_json(run/"features/runtime.json")
    k = lambda r: (r["model"], r["method"])
    changes = {(*k(r),r["scale"]):r for r in read_csv(out/"response_change.csv")}
    acc = {k(r):r for r in read_csv(out/"summary_by_method.csv")}
    delta = {k(r):r for r in read_csv(out/"deltas_vs_erm.csv")}
    check = read_csv(out/"accuracy_check.csv")
    control = read_csv(out/"foreground_control.csv")
    sensitivity = read_csv(out/"sensitivity_summary.csv")
    peak = max(abs(float(row[j])) for row in check for j in row if j.endswith("_change_pp"))
    n = int(control[0]["pairs"])
    def average(source, model, method, metric):
        return statistics.mean(float(r[metric]) for r in source if k(r)==(model,method))
    def change(model, method, scale):
        return float(changes[model,method,scale]["reduction_pct"])
    def reduction(model,method,metric):
        return 100*(1-average(control,model,method,metric)/average(control,model,"ERM",metric))
    def figure(name,caption):
        raw = base64.b64encode((out/"charts"/(name+".png")).read_bytes()).decode("ascii")
        return f'<figure><img loading="lazy" src="data:image/png;base64,{raw}" alt="{escape(caption)}"><figcaption>{caption}</figcaption></figure>'
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一隻鳥換了背景，分類分數會變多少？</title><style>{STYLE}</style>
<header><small>ML_BIRD　 /　 本機 V1 重現 × V2 配對分析　 /　 {status["started_utc"][:10]}</small>
<h1>同一隻鳥換了背景，分類分數會變多少？</h1>
<p>20 種台灣鳥類　·　7,557 張測試照　·　2 個模型　·　5 種方法　·　3 個種子</p>
<nav><a href="#main">關鍵比較</a><a href="#detail">各方法數值</a><a href="#pairs">逐張與分鳥種</a>
<a href="#control">固定背景</a><a href="#examples">照片案例</a><a href="#methods">方法與驗證</a></nav></header>"""
    html += '<section id="main"><h2>GroupDRO 相對於原圖基準 ERM</h2>'
    rows = []
    for model,title in zip(MODELS, NAMES):
        r = delta[model,"GroupDRO"]
        rows.append([title] + [fmt(float(r["delta_"+m+"_pp"])) for m in ("gray","cross","original","flip_rate")]
                    + [fmt(change(model,"GroupDRO",s))+"%" for s in ("raw","calibrated")])
    html += table(["模型","灰底準確率","異種背景準確率","原圖準確率","翻轉率","原始反應降幅","校準後降幅"],rows)
    html += '<small>前四項為百分點變化。最後兩項為相對降幅，正值代表反應變小，負值代表反應變大。</small>'
    if (out/"interpretation.txt").exists():
        note = escape((out/"interpretation.txt").read_text(encoding="utf-8").strip())
        html += '<p>' + note.replace("\n\n","</p><p>") + '</p>'
    html += '</section>'
    html += figure("03_reductions","同一張鳥照搭配五種背景，計算 20 類分數的變動幅度。若原始與校準後方向不同，結論就取決於分數尺度。")
    html += figure("02_foreground","灰底辨識率與背景反應各自衡量不同現象。即使翻轉率下降，分類分數仍可能對背景有明顯反應。")
    html += '<section id="detail"><h2>各方法在本機測試集的成績</h2>'
    for model,title in zip(MODELS,NAMES):
        data = []
        for method in METHODS:
            a = acc[model,method]
            c = changes[model,method,"calibrated"]
            data.append([method] + [f'{float(a[m+"_pct"]):.2f}' for m in ("original","cross","gray","background_only","flip_rate")]
                        + [f'{float(c["mean"]):.3f}', "基準" if method=="ERM" else
                           f'{float(c["reduction_pct"]):+.1f} [{float(c["lo"]):+.1f}, {float(c["hi"]):+.1f}]'])
        html += f"<h3>{title}</h3>"+table(["方法","原圖 %","異種背景 %","灰底 %","純背景 %","翻轉率 %","校準反應","降幅 % [95% CI]"],data)
    html += '<p>翻轉率是同種來源換成異種來源背景後，預測鳥種改變的比例。純背景正確率以背景來源鳥種為標籤，均勻猜測 20 類的期望值為 5%。</p></section>'
    html += figure("06_tradeoff","比較原圖表現的代價。能抵抗人為換景，未必代表模型在自然照片上的辨識能力也有改善。")
    html += '<section id="pairs"><h2>變化是普遍現象，還是只出現在少數鳥照？</h2>'
    for model,title in zip(MODELS,NAMES):
        c = changes[model,"GroupDRO","calibrated"]
        per = [r for r in read_csv(out/"species_response.csv") if k(r)==(model,"GroupDRO") and r["scale"]=="calibrated"]
        html += f'<p><strong>{title}</strong>　先對每張照片平均三個種子，GroupDRO 的校準後反應比 ERM 小的比例是 {float(c["lower_fraction_pct"]):.1f}%。在 20 個鳥種中，有 {sum(float(r["reduction_pct"])>0 for r in per)} 種的平均反應較小。</p>'
    html += '</section>'+figure("04_paired","六個面板分別展示每個模型與種子的結果，包含所有測試點。")
    html += figure("05_species","比較各鳥種的平均相對降幅。各鳥種樣本數及背景分布不同，顏色不表示統計顯著性。")
    html += f"""<section id="control"><h2>反向比較，固定背景再換鳥</h2>
<p>在 20 張共用實拍背景中找到 {n:,} 對、共 {n*2:,} 張不重複的測試照。每對使用同一張背景、不同鳥種、不同攝影者群組，遮罩面積比最多 1.10，中心距離最多為圖寬的 5%。按正規化後的面積對數差與中心距離總和由小到大配對，全程未用預測挑選。</p>
<p>下表列出配對子集的原始分數反應。換鳥反應指固定背景後更換鳥種，換景反應指固定同一隻鳥後更換五種背景。這兩種干預強度不同，比值只能輔助比較同一模型的訓練方法，不能解讀成背景佔比。</p>"""
    data=[]
    for model,title in zip(MODELS,NAMES):
        for method in METHODS:
            data.append([title,method]+[f"{average(control,model,method,m):.3f}" for m in
                        ("matched_bg_raw","fg_raw","matched_bg_to_fg","shared_acc_pct")])
    html+=table(["模型","方法","換景反應","換鳥反應","比值","共用背景準確率 %"],data)
    html+='</section>'+figure("07_matched","配對縮小了構圖差異，仍無法控制鳥的姿勢、輪廓與遮罩邊緣。子集結果無法直接推廣至全部測試照。")
    html+='<section><h2>只比較兩張實拍背景，結果是否一致？</h2>'
    html+='<p>另外限制為同種來源和異種來源兩張實拍背景，排除生成背景造成的差異。BSS 是正確類別相對最強競爭類別的分數差在五張背景間的標準差。DB-JS 衡量完整機率分布的變動，單位為 nat。兩者都可能受到前景辨識增強影響。</p>'
    data=[]
    for model,title in zip(MODELS,NAMES):
        for method in METHODS:
            data.append([title,method]+[fmt(reduction(model,method,m)) if method!="ERM" else "基準" for m in ("real_bg_raw","real_bg_cal")]+
                        [f"{average(sensitivity,model,method,m):.4f}" for m in ("mean_bss","mean_db_js")])
    html+=table(["模型","方法","實拍原始降幅 %","實拍校準降幅 %","校準 BSS","DB-JS"],data)
    html+='</section><section id="examples"><h2>同一隻鳥的五個預測</h2><p>選取正反兩種例子，讓讀者看到哪種情況下調整方法可能有幫助，哪種情況下也會出錯。各模型使用第一個種子，案例不用於計算改善比例。</p></section>'
    for model,title in zip(MODELS,NAMES):
        html+=figure("01_examples_"+model, title+" 的正反案例，圖中最高類別機率取自 V1 原始預測。")
    html += '<details><summary>案例照片署名、授權與原始連結</summary><p>鳥照經遮罩擷取，實拍背景經裁切，再合成為測試畫面。三款生成背景取自 V1 的 OpenAI ImageGen 圖集。</p>'
    html+=table(["模型","列","素材","作者","來源","授權"],[[r["model"],r["example"],r["role"],escape(r["author"]),
           f'<a href="{escape(r["observation"])}">iNaturalist</a>', f'<a href="{escape(r["license"])}">{escape(r["license"])}</a>']
           for r in read_csv(out/"credits.csv")])+'</details>'
    html+=f"""<section id="methods"><h2>方法與重現檢查</h2>
<p>本機使用 {escape(rt["gpu"])} 擷取 51,676 張前景照的特徵，載入 V1 已訓練的線性分類器。評估 {evaluation["runs"]} 組模型、方法與種子，每組 {evaluation["n_views"]} 種畫面。從逐張預測重算的 390 個準確率均與本機評估表一致，與專案原始參考表的最大絕對差為 {peak:.4f} 個百分點。</p>
<p><strong>主要指標</strong>　每張鳥照搭配同種來源、異種來源、生成水域、林地與開闊地。每種畫面的 20 個分類分數減去該畫面的平均分數，對 10 對畫面分別算分類分數差的均方根，再取平均。同一隻鳥在所有背景都增加相同的分類分數向量，會在相減時抵消。模型仍可能有前景與背景的交互作用。</p>
<p><strong>分數尺度</strong>　各分類器僅用 5,077 張驗證集原圖估計溫度。原始與校準後結果均列出，因為模型分數整體縮放和校準參數都能影響跨方法比較。降幅為 100 ×（1 − 方法平均反應 ÷ ERM 平均反應）。</p>
<p><strong>不確定性</strong>　在同一張照片上先平均三個固定種子，再對 {evaluation["test_observer_groups"]} 個攝影者群組做 4,000 次配對 bootstrap，取第 2.5 與 97.5 百分位。區間以現有種子、背景和已訓練權重為條件，未涵蓋新背景、訓練重跑或多重比較的不確定性。</p>
<p><strong>解讀限制</strong>　來源鳥種不等於實際棲地，五種背景也未按棲地平衡抽樣。測試衡量指定背景改變後的模型輸出，無法直接推定模型內部背景權重，亦無法分解準確率改善中每一項因素的因果貢獻。</p>
<small>V1 版本 <code>{escape(status["commit"])}</code>　·　特徵簽章 <code>{load_json(run/"features/blocks.json")["signature"]}</code></small></section>"""
    (out/"report.html").write_text(html+"</html>", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,default=default_data_dir())
    args = p.parse_args()
    build(args.out,args.data/"run")

