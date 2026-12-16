# ML_BIRD｜背景依賴分析

## 先看這裡

[AI 熱圖交接](output/AI_熱圖交接/README.md) 可從 S2 回查資料庫、重算 46.7% 及檢查 350 張有效背景的結果。另有 [離線交接包](output/AI_熱圖交接.zip)。

[F 版簡報精選](output/F_多類別熱圖/簡報精選/README.md) 收錄五張背景冷色減弱的案例與原 F4 到 F7 精簡版。建議先看 S1 和 S3。

簡報先看 [F 版四張代表案例](output/F_多類別熱圖/代表案例/README.md)。F4 白尾八哥示範換景後仍能答對，F5 到 F7 補充常見結果和反例。

想用單張照片解釋換背景後為什麼會改判，請看 [F 多類別熱圖讀圖指南](output/F_多類別熱圖/README.md)。從麻雀的兩個虛框開始，對照 ERM 與 GroupDRO 如何使用同一位置的特徵。

開啟 [六頁圖表比較指南](output/pdf/圖表比較指南.pdf) 或在瀏覽器開啟 [讀圖索引](output/00_讀圖索引.html)。PDF 第 1 頁說明評分方式，第 3 頁解釋模糊實驗與結果。第 2、4、5、6 頁依序對應 A、B、C、D 組圖表。先固定模型比較 ERM 和 GroupDRO，再看另一個模型。圖內保留原始編號，本指南依圖片檔名 A1 至 D4 排序。

| 分組 | 第一輪比較 | 延伸比較 |
|---|---|---|
| [A 前景與背景](output/A_前景與背景) | A1 看灰底準確率與換景反應如何移動，A2 核對原始和校準後的降幅 | A3 看每張照片，A4 看各鳥種 |
| [B 模糊實驗](output/B_模糊實驗) | B1 看兩種背景都答對的比例，B2 查同一條件下是否反覆猜錯 | B3 只模糊背景，B4 看實際輸入 |
| [C 熱圖案例](output/C_熱圖案例) | C1 與 C2 一正一反，先讀下排答案，再看熱區 | C3 與 C4 改看 ResNet-50 |
| [D 控制與取捨](output/D_控制與取捨) | D1 看固定背景的配對，D2 查原圖準確率的代價 | D3 與 D4 比較五種背景的答案 |

分享簡報素材時可直接複製整個 `output/`，內含 PNG、PDF 和離線索引。單獨傳閱報告只需 PDF。圖片署名與授權在索引底部。

## 哪一份是正式結果？

| 位置 | 用途 |
|---|---|
| [本機主報告](results/v1_heads_20261216/report.html) | 2026-12-16 完成的重現。五種背景、三種子、30 組既有分類器、1,904 對控制樣本 |
| [模糊實驗報告](results/v1_heads_20261216/blur/report.html) | 兩種實拍背景、四級模糊、Grad-CAM 正反例 |
| [正式數據](results/v1_heads_20261216/) | `charts/` 與 `blur/charts/` 是中文原圖，`figures/` 是本機英文圖。CSV 包含分數、配對與信賴區間 |
| [舊參考圖](results/figures/) 與 [預覽圖](preview_figures/) | 前者根據專案參考表產生，後者使用四捨五入的預覽值。兩者都未納入本次讀圖指南 |
| [測試照片預測](results/image_predictions.csv) | 另一次抽樣，請與 7,557 張正式測試照分開 |

另存的 [G 局部遮擋比較](output/G_局部遮擋/README.md) 供延伸參考。主圖使用 F 版 8 × 8 特徵熱圖。

## 程式分工

- `analyze_existing.py`、`plot_results.py` 處理成績摘要。預設使用專案參考表。`quickstart.ps1` 會安裝繪圖套件並重建參考圖，閱讀報告無需執行。
- `compute_sensitivity.py`、`paired_analysis.py`、`plot_sensitivity.py`、`report_figures.py`、`build_report.py` 負責五景分析、配對及主報告。
- `blur_features.py`、`blur_scores.py`、`bird_maps.py`、`blur_report.py` 負責局部模糊與熱圖。`blur/features/` 是已產生的特徵快取。
- `predict_images.py`、`sample_100_from_cache.py`、`recover_missing_photo.py` 是另外使用的圖片工具。
- [讀圖指南產生器](docs/build_reading_pack.py) 使用 Windows 微軟正黑體、ReportLab 和 Pillow。內容與數值對應本次快照，更新實驗後須一併更新文字。程式只整理輸出，不會啟動模型。

## 原始執行說明

這個資料夾是 **新增分析程式**，不修改 `reproduce.py`、`experiment/train.py`、`reference/metrics.csv` 或任何訓練權重。分成兩階段：

- **Phase 1（現在可執行）**：讀取 V1 的 `reference/metrics.csv`，產生三種子摘要、相對 ERM 的變化和八張主要圖表。
- **Phase 2（完整 V1 特徵擷取完成後）**：讀取 `ML_BIRD_DATA/run` 裡現成的特徵和分類頭，計算每張前景的五種背景敏感度、完整預測分布變化，產生配對圖表。**不需要重訓分類器。**

## 安裝位置

請確認 `analysis_v2/` 位於專案根目錄，和 `reproduce.py` 同層。

```text
ML_BIRD/
├── reproduce.py           # 原本的，不變
├── reference/metrics.csv  # 原本的，不變
├── experiment/            # 原本的，不變
└── analysis_v2/           # 本次新增
    ├── analyze_existing.py
    ├── plot_results.py
    ├── compute_sensitivity.py
    ├── plot_sensitivity.py
    └── tests/test_sensitivity.py
```

## Phase 1 — 現在可做

在 **PowerShell** 開啟 `ML_BIRD` 專案根目錄。

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib
.\.venv\Scripts\python.exe analysis_v2\analyze_existing.py
.\.venv\Scripts\python.exe analysis_v2\plot_results.py
```

得到：

```text
analysis_v2/results/
├── summary_by_method.csv   # 三種子的平均值及種子間標準差
├── deltas_vs_erm.csv       # 各方法相對 ERM 的改變，單位 pp
└── figures/
    ├── 01_accuracy_resnet50.png
    ├── 01_accuracy_eupe_vitt16.png
    ├── 02_fg_bg_resnet50.png
    ├── 02_fg_bg_eupe_vitt16.png
    ├── 03_tradeoff_resnet50.png
    ├── 03_tradeoff_eupe_vitt16.png
    ├── 04_gap_flip_resnet50.png
    └── 04_gap_flip_eupe_vitt16.png
```

這些是 **V1 現有結果**，不能把它們標成新實驗。請不要將 `same − cross` 準確率差距或翻轉率直接寫成「內部背景權重下降」。

本套件提供 `preview_v1_means.csv`（依 V1 三種子平均、四捨五入到小數點後兩位），以及 `preview_figures/` 方便先看圖。**正式報告請跑上述 Phase 1 指令讀取 GitHub 原始 CSV，勿使用預覽值替代正式統計。**

## Phase 2 — 在其他環境重現時先檢查資料

先檢查本機是否已有全部 frozen features / V1 heads：

```powershell
.\.venv\Scripts\python.exe analysis_v2\compute_sensitivity.py --check
```

若缺少 `run/features/.../*.npy`，代表之前 `reproduce.py check` 和 `sample` 尚未建立完整特徵；此時 **不能只靠 `reference/metrics.csv` 重建每張圖的 Logit**。需要先確認磁碟空間、下載資源與 CUDA 能運作，再依原本 README 選擇執行：

```powershell
.\.venv\Scripts\python.exe reproduce.py run --use-v1-heads
```

這一步可能下載/編碼全套圖片，需依 README 預留磁碟空間；`--use-v1-heads` 只跳過 **重新訓練分類器**，仍要重建原始特徵。若隊友已有 V1 的 `run/features`，可以經核對來源與特徵版本後使用，不用重跑。不要為了 Phase 1 執行完整流程。

當 `--check` 顯示 PASS，再跑：

```powershell
.\.venv\Scripts\python.exe analysis_v2\compute_sensitivity.py
.\.venv\Scripts\python.exe analysis_v2\plot_sensitivity.py
```

程式會輸出：

- `sensitivity_summary.csv`：各模型×種子×方法的 BSS、中心化 Logit 背景反應、DB-JS、Foreground-only accuracy 等。
- `per_image_sensitivity.csv.gz`：每張測試鳥照的指標，可進行 ERM vs. GroupDRO 配對比較。
- `sensitivity_deltas_vs_erm.csv`：相同模型/種子，相對於 ERM 的指標差異。
- `05_foreground_vs_bg_response_*.png`：前景能力 vs. 背景輸出反應（右下更理想）。
- `06_paired_background_response_*.png`：相同前景 ERM vs. GroupDRO 的逐張比較。

### 分析方法與限制

程式同時儲存 **raw** 與 **validation-temperature-calibrated** 的 BSS／centered-logit response。請交叉檢查兩者趨勢；校準尺度本身也會隨分類器改變，不能單靠校準後的分數認定背景權重降低。

五張背景圖片分別是：`same`、`cross`、`ai_water`、`ai_woodland`、`ai_open`。**同一前景固定，五種圖的遮罩相同。** 這些不是按實際棲地匹配、平衡的獨立抽樣；AI 背景與真實背景可能有生成域差異。

- **BSS（五種視圖真實類別 Logit Margin 的標準差）**：越小代表同一前景在這五種背景下的 Margin 波動較小。
- **Centered-logit background response（優先觀察）**：固定前景，對五種背景算去掉類別共同位移的 Logit 向量；計算兩兩背景下的每類 RMS 變動，再平均。此指標在**簡化的加性分數模型**中，不會因為「固定前景證據整體變強」就機械性下降，更適合回答你提出的疑慮。但在真實網路中，前景／背景可能有非線性交互作用，因此仍是功能性測量。
- **DB-JS**：五種背景下 20 類 Softmax 機率分布的兩兩 JS divergence 平均。較小代表輸出機率較穩定，但 Softmax 可能因為前景證據更強而飽和；**不能單獨判定背景變弱。**
- **溫度校準**：每個 Head 先以 **V1 Validation Original 圖片** 最小化 NLL 估算溫度，再把該溫度套用在五種 Test 視圖。禁止用 Test 來校準。
- **Foreground-only**：V1 `gray` 條件上的 Accuracy，是辨識能力的輔助證據，不等於正常照片的實際前景歸因。
- **Background-only**：V1 背景單獨辨識 Accuracy，也是輔助證據；下降可能是分布外輸入或固定輸出偏差。
- **D_F（固定背景換前景）** 由 `paired_analysis.py` 另外計算。共用相同背景，限制遮罩面積比與中心距離，得到 1,904 對。姿勢、形狀及遮罩邊界仍可能影響結果。

**報告宜使用**：「對指定五種背景干預的**功能性輸出敏感性降低**」，不要用「已證明模型不看背景」或「已完全排除 Shortcut Learning」。

## 執行程式測試

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s analysis_v2\tests -v
```

測試包含一個很重要的反例：**只把鳥身分數加強，並不會讓中心化 Logit 背景反應自動降低，但可能讓 Softmax JS 下降。** 這避免誤把「前景變強」當作「背景變弱」。

## Git 與組員協作

這個套件**目前只是可複製的檔案**，**尚未推送到 GitHub**。先在電腦執行測試，確認輸出，再於新分支提交：

```powershell
git switch -c analysis-v2
git add analysis_v2\*.py analysis_v2\README.md analysis_v2\tests\test_sensitivity.py
git commit -m "Add independent V2 background reliance analysis"
```

是否上傳 `results/` 圖表與 CSV，由組員討論決定。大型 `per_image_sensitivity.csv.gz`、完整 Embeddings、照片及權重不要直接推上 GitHub；也不要覆寫原本的 `reference/metrics.csv`。
