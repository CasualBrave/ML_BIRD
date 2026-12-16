"""Build Traditional Chinese figures from local paired_analysis outputs."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from paired_analysis import load_scores
from analyze_existing import read_csv, save_csv
from compute_sensitivity import MODELS, METHODS, SEEDS, VIEWS, default_data_dir, load_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from interventions import Interventions

INK, MUTED, TEAL, RED = "#142e45", "#486279", "#01786f", "#b74930"
COLORS = [MUTED, "#315bb6", TEAL, "#b05a04", "#894086"]
NAMES = ("ResNet-50", "EUPE ViT-T/16")
FONT = next((name for name in ("Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC")
             if name in font_manager.get_font_names()), "sans-serif")
plt.rcParams.update({"font.family": FONT, "text.color": INK, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b6c7d4", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.unicode_minus": False,
                     "axes.titleweight": "bold", "axes.titlepad": 12, "axes.labelpad": 8})


def canvas(num, title, subtitle, rows=1, cols=2, height=6.8, bottom=.233, top=.75, gap=.25):
    fig, ax = plt.subplots(rows, cols, figsize=(13, height), squeeze=False)
    fig.subplots_adjust(left=.094, right=.966, top=top, bottom=bottom, wspace=gap, hspace=.45)
    fig.text(.045, .935, f"{num:02}   /   {title}", fontsize=20, weight="bold", va="center")
    fig.text(.045, .865 if height < 8 else .884, subtitle, color=MUTED, fontsize=11, va="center")
    for a in ax.flat:
        a.grid(True, alpha=.18)
        a.set_axisbelow(True)
    return fig, ax


def save(fig, folder, name, note):
    fig.text(.045, .036, note, fontsize=10, color=MUTED)
    fig.savefig(folder / (name + ".png"), dpi=150)
    plt.close(fig)


def examples(run, out, folder, data, rows, names):
    donors = load_json(run / "background_donors.json")
    credits = []
    examples_csv = []
    for model, title in zip(MODELS, NAMES):
        with np.load(run / "results" / f"{model}_predictions.npz") as f:
            keys = list(zip(f["seeds"], f["methods"]))
            ix = [keys.index((SEEDS[0], m)) for m in ("ERM", "GroupDRO")]
            pos = [list(f["views"]).index(v) for v in VIEWS]
            pred = f["predictions"][ix][:, pos]
            conf = f["confidence"][ix][:, pos]
            truth = f["truth"]
        ok = (pred == truth[None, None, :])
        fig, axes = canvas(1, f"換背景後，哪個模型還認得同一隻鳥？    {title}",
                           "每列固定鳥的像素、位置與遮罩。下方列出預測鳥種與最高類別機率，綠字為答對，紅字為答錯。",
                           2, 5, height=9.2, top=.80, bottom=.16, gap=.08)
        fig.subplots_adjust(left=.115, right=.97, hspace=.52)
        for i in range(2):
            keep = ok[i, 0] & ok[i, 1] & ok[1-i, 0] & ~ok[1-i, 1]
            j = np.flatnonzero(keep)[0]
            r = rows[j]
            idx = np.array([r["index"]])
            for role, src in (("bird", r), ("same", donors[r["same"]]), ("cross", donors[r["cross"]])):
                credits.append(dict(model=model, example=i+1, role=role, author=src["author"],
                                    license=src["license"], observation=src["observation_url"],
                                    photo=src["url"], modification="masked foreground or cropped background, composite"))
            labels = ("同種來源", "異種來源", "AI 水域", "AI 林地", "AI 開闊地")
            for v, (view, label) in enumerate(zip(VIEWS, labels)):
                ax = axes[i, v]
                ax.imshow(data.batch(view, idx)[0])
                ax.set_axis_off()
                ax.set_title(label, fontsize=12)
                if v == 0:
                    ax.text(-.09, .57, "真值\n"+names[truth[j]], transform=ax.transAxes, ha="right",
                            va="center", fontsize=12, weight="bold")
                for m, method in enumerate(("ERM", "GroupDRO")):
                    at = -.13-.14*m
                    if v == 0:
                        ax.text(-.09, at, method, transform=ax.transAxes, ha="right", va="center", fontsize=10)
                    value = names[pred[m, v, j]]
                    prob = conf[m, v, j]
                    ax.text(.5, at, f"{value}  {prob:.1%}", transform=ax.transAxes, ha="center",
                            va="center", color=TEAL if ok[m, v, j] else RED, weight="bold", fontsize=10)
                    examples_csv.append(dict(model=model, seed=SEEDS[0], index=r["index"], truth=names[truth[j]],
                                             view=view, prediction=value, confidence=float(prob), method=method))
        save(fig, folder, "01_examples_"+model,
             "種子 20261201。兩列各取兩方法同種背景都正確、異種背景僅其中一方正確的首例。案例不代表整體比例。來源見 credits.csv。")
    save_csv(out / "credits.csv", credits)
    save_csv(out / "examples.csv", examples_csv)


def scatter(out, folder, changes):
    acc = read_csv(out / "summary_by_method.csv")
    summary = read_csv(out / "sensitivity_summary.csv")
    for trade in (False, True):
        if trade:
            fig, axes = canvas(6, "降低背景反應，會犧牲原圖辨識率嗎？",
                               "橫軸越往右，原圖準確率越高。縱軸越往上，換背景引起的校準後分數變化越小。兩軸皆相對 ERM。")
        else:
            fig, axes = canvas(2, "把前景辨識和背景反應分開看",
                               "橫軸越往右，灰底鳥照越容易辨認。縱軸越往下，模型對五種背景的反應越小。虛線交點為 ERM。")
        for model, title, ax in zip(MODELS, NAMES, axes.flat):
            ax.set_title(title)
            for i, (method, color) in enumerate(zip(METHODS, COLORS)):
                r = next(r for r in acc if r["model"] == model and r["method"] == method)
                vals = [float(s["mean_centered_logit_response"]) for s in summary
                        if s["model"] == model and s["method"] == method]
                if trade:
                    if i == 0:
                        base = float(r["original_pct"])
                    x = float(r["original_pct"]) - base
                    ch = changes[model, method, "calibrated"]
                    y = float(ch["reduction_pct"])
                    yerr = [[max(0, y-float(ch["lo"]))], [max(0, float(ch["hi"])-y)]]
                    xerr = None
                else:
                    x = float(r["gray_pct"])
                    y = np.mean(vals)
                    xerr, yerr = float(r["gray_sd_seed"]), np.std(vals, ddof=1)
                if i == 0:
                    ax.axvline(x, ls="--", color=MUTED, lw=.9, alpha=.65)
                    ax.axhline(y, ls="--", color=MUTED, lw=.9, alpha=.65)
                ax.errorbar(x, y, yerr=yerr, xerr=xerr, color=color, fmt="o", ms=10, capsize=3, lw=1.2)
                ax.annotate(str(i+1), (x,y), ha="center", va="center", color="white", fontsize=8, weight="bold")
            ax.margins(.14)
            ax.set_xlabel("原圖準確率變化（百分點）" if trade else "灰底鳥照準確率（%）")
            ax.set_ylabel("背景反應降幅（%）" if trade else "校準後的背景反應")
        fig.legend([Line2D([],[], marker="o", ls="", color=c, ms=8) for c in COLORS],
                   [f"{i+1}  {m}" for i,m in enumerate(METHODS)], loc="lower center",
                   bbox_to_anchor=(.5,.067), ncol=5, frameon=False)
        save(fig, folder, "06_tradeoff" if trade else "02_foreground",
             "垂直線段為依攝影者群組配對抽樣的 95% 信賴區間，點為三種子平均後換算的降幅。" if trade else
             "點為三個種子的平均值，橫線與直線各為一個種子間標準差。背景反應為中心化分類分數在十組背景配對間的平均均方根差。")


def reductions(folder, changes):
    fig, axes = canvas(3, "換背景引起的分數變化，減少了多少？",
                       "每個方法都與同模型的 ERM 比較。正值代表背景反應減少，負值代表增加。")
    for model, title, ax in zip(MODELS, NAMES, axes.flat):
        ax.set_title(title)
        ax.axvline(0, lw=1, color=INK)
        ax.set_yticks(range(4), METHODS[1:])
        ax.set_ylim(3.55, -.55)
        for scale, color, off, name in (("raw", "#405ba8", -.15, "原始分數"), ("calibrated", TEAL, .15, "溫度校準後")):
            for i, method in enumerate(METHODS[1:]):
                row = changes[model, method, scale]
                avg, lo, hi = (float(row[k]) for k in ("reduction_pct", "lo", "hi"))
                ax.plot([lo,hi], [i+off]*2, color=color, lw=1.6, marker="|", ms=9)
                ax.scatter(avg, i+off, c=color, s=18, label=name if i==0 else None, zorder=3)
                ax.annotate(f"{avg:+.1f}%", (hi,i+off), xytext=(8,0), textcoords="offset points",
                            va="center", color=color, fontsize=10)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi+.23*(hi-lo))
        ax.set_xlabel("相對 ERM 的背景反應降幅（%）")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(.5,.069))
    save(fig, folder, "03_reductions",
         "線段為 95% 配對信賴區間。每張照片先平均三個種子，再以攝影者群組為單位重抽 4,000 次。校準只用驗證集原圖。")


def paired(folder, scores):
    fig, axes = canvas(4, "逐張比較 GroupDRO 與 ERM",
                       "每個點為一張鳥照，越深代表越密集。落在斜線下方，表示 GroupDRO 的校準後背景反應較小。",
                       2, 3, height=10.3, bottom=.121, top=.80, gap=.29)
    for model, title, line in zip(MODELS, NAMES, axes):
        cap = max(scores[model,s,m][:,1].max() for m in ("ERM", "GroupDRO") for s in SEEDS)*1.03
        for s, ax in zip(SEEDS, line):
            x, y = (scores[model,s,m][:,1] for m in ("ERM", "GroupDRO"))
            ax.plot([0,cap],[0,cap], ls="--", lw=1, color=RED)
            ax.scatter(x,y,s=4,c=TEAL,alpha=.19,linewidths=0)
            ax.set(xlim=(0,cap), ylim=(0,cap), xlabel="ERM", ylabel="GroupDRO")
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{title}   /   {s}", fontsize=11)
            ax.text(.045,.91,f"線下 {np.mean(y < x):.1%}", transform=ax.transAxes,
                    bbox=dict(facecolor="white", alpha=.85, edgecolor="none"), fontsize=10)
    save(fig,folder,"04_paired",
         "各圖包含同一批 7,557 張測試照。線下比例計算每張照片變化的方向，不能替代反應量的平均降幅。")


def heatmap(out,folder):
    rows = read_csv(out/"species_response.csv")
    fig, axes = canvas(5, "哪些鳥種的背景反應有下降？",
                       "相對各鳥種的 ERM，綠色越深代表背景反應減少越多。數字為校準後降幅（%），鳥名後括號為測試張數。",
                       height=10.6, top=.805, bottom=.115, gap=.35)
    fig.subplots_adjust(left=.139, right=.98)
    cmap = LinearSegmentedColormap.from_list("direction",[RED,"#f8fafb",TEAL])
    limit = max(abs(float(r["reduction_pct"])) for r in rows if r["scale"]=="calibrated")
    for model, title, ax in zip(MODELS, NAMES, axes.flat):
        matrix = [[float(r["reduction_pct"]) for r in rows if r["scale"]=="calibrated"
                   and r["model"]==model and r["method"]==m] for m in METHODS[1:]]
        labels = [r["common"] + " ("+r["n"]+")" for r in rows if r["scale"]=="calibrated"
                  and r["model"]==model and r["method"]=="ERM"]
        ax.grid(False)
        ax.set_title(title)
        arr = np.array(matrix).T
        ax.imshow(arr, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_yticks(range(len(labels)), labels, fontsize=10)
        ax.set_xticks(range(4),METHODS[1:],fontsize=10)
        ax.tick_params(length=0,pad=7)
        for (i,j), val in np.ndenumerate(arr):
            ax.text(j,i,f"{val:+.1f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(val)>.78*limit else INK)
    save(fig,folder,"05_species","依鳥種分組，先平均三個種子再計算降幅。這是探索性分析，未進行逐鳥種多重檢定。")


def matched(out, folder):
    control = read_csv(out / "foreground_control.csv")
    fig, axes = canvas(7, "同一片背景，換一隻鳥會怎樣？",
                       "不同種的鳥共用同一張實拍背景。左圖比較配對子集的辨識率，右圖比較換背景與換鳥引起的分數變化。",gap=.31)
    for ax, key, title in zip(axes.flat, ("shared_acc_pct", "matched_bg_to_fg"),
                              ("共用背景的辨識準確率（%）", "換背景反應 ÷ 換鳥反應")):
        ax.set_title(title)
        ax.set_yticks(range(5),METHODS)
        ax.set_ylim(4.6,-.6)
        for model, name, color, off in zip(MODELS,NAMES,(TEAL,"#405ba8"),(-.15,.15)):
            for i, method in enumerate(METHODS):
                values = [float(r[key]) for r in control if r["model"]==model and r["method"]==method]
                ax.errorbar(np.mean(values),i+off,xerr=np.std(values, ddof=1), fmt="o", ms=7,
                            capsize=3, color=color,label=name if i==0 else None)
                ax.annotate(f"{np.mean(values):.2f}",(max(values),i+off),
                            xytext=(8,0), textcoords="offset points",va="center",fontsize=10,color=color)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo-.02*(hi-lo), hi+.19*(hi-lo))
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.072))
    n = int(control[0]["pairs"])
    save(fig,folder,"07_matched",f"{n:,} 對，點為三種子平均，線為種子間標準差。比值下降也可能來自換鳥反應增加，請與圖 3 一起看。")


def render(run,out):
    folder = out/"charts"
    folder.mkdir(exist_ok=True)
    data = Interventions(run)
    names = [s["common"] for s in load_json(run/"dataset.json")["species"]]
    rows = [r for r in data.rows if r["split"]=="test"]
    changes = {(r["model"],r["method"],r["scale"]):r for r in read_csv(out/"response_change.csv")}
    scores = load_scores(out,rows)
    examples(run,out,folder,data,rows,names)
    scatter(out,folder,changes)
    reductions(folder,changes)
    paired(folder,scores)
    heatmap(out,folder)
    matched(out,folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=default_data_dir())
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    render(args.data/"run",args.out)

