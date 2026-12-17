# V2｜512 × 512 課堂報告版

[研究整理與限制](REPORT.md) · [PPT](presentation/ML_BIRD_V2_Final.pptx) · [14 頁簡報 PDF](presentation/ML_BIRD_V2_Final.pdf) · [講稿](presentation/script.md) · [講稿 PDF](presentation/script.pdf) · [一頁排練稿](presentation/rehearsal.pdf) · [24 題答辯](presentation/qa.pdf)

這一版使用 2026-12-16 固定的 `v2-512-a` 資料。PPT 保留 14 頁放映內容和 4 頁隱藏備用頁，備用頁有舊版數字。引用本次成績時請用第 10–12 頁或下列結果表。講稿 PDF 保留報告當天的本機路徑，線上查找請使用已更新連結的 Markdown 講稿。

## 下週撰寫文件時可以直接使用的資料

| 想查什麼 | 位置 |
| --- | --- |
| 照片來自哪裡、V1 和 V2 差在哪裡 | [研究整理](REPORT.md) · [各鳥種分組張數](results/species_counts.csv) |
| 兩模型、四種方法的 Accuracy、Macro-F1、Both、Flip | [三次平均](results/summary.csv) · [分種子](results/by_seed.csv) · [分鳥種](results/by_species.csv) |
| 第 10、12 頁結果 | [四方法對照](results/mixed_control/comparison.json) · [主實驗](results/main/plan.json) · [追加對照](results/mixed_control/plan.json) |
| 第 11 頁黑冠麻鷺 | [對照圖](case/compare.png) · [署名](case/credit.json) · [計算方法](REPORT.md) |
| 等權、完整遍歷、各種融合與 64,599 次抽樣 | [補充實驗](supplement/README.md) |
| 資料取得、訓練和評估程式 | [實作索引與環境限制](pipeline/README.md) |

## 不用重新訓練就能重算

從儲存庫根目錄執行。使用 Python 3.11，建議建立獨立環境。已安裝根目錄 `requirements.txt` 可跳過套件安裝。

```sh
python -m pip install numpy==1.25.2 Pillow==11.0.0
python v2/replay.py
python v2/replay.py --full
python v2/replay.py --export run/v2-tables
```

第一個重算指令從 Test 特徵開始，套用 24 個已訓練的線性分類器，逐筆比對 2 個模型 × 4 種方法 × 3 個種子 × 3 種畫面 × 2,802 張，共 **201,744 筆**，再核對第 11 頁三個信心分數。全程離線，無須載入影像或下載預訓練權重。`--full` 另查檔案雜湊、來源、座標與 28,811 張遮罩。`--export` 會建立一個新目錄並輸出四張表，請指定尚不存在的路徑。

## 從原圖重建簡報的換景案例

以下兩種方式擇一。第一個指令從 iNaturalist Open Data 取得三張原圖，第二個直接使用本機已有的照片。程式先比對 SHA-256，再按保存的裁切框與遮罩輸出四張圖片及署名。原始來源若下架或內容改變，程式會停止。

```sh
python v2/sample.py --download --out run/heron
python v2/sample.py --originals "D:/data/ML_BIRD_V2/original" --out run/heron-local
```

預設案例是前景清單第 `26886` 列，Test 內索引 `877`，兩者都從 0 開始。可用 `--index` 指定其他前景。原圖檔名為照片 ID 加原副檔名，支援直接放在資料夾內或依 ID 除以 1000 的餘數分子目錄。

## 檔案與數值約定

- [資料快照](frozen/dataset.json) 定義類別次序、各組樣本數與原始清單的 SHA-256。`manifest.json.gz` 用 `index` 對應前景，`same` 和 `cross` 指向 `background_donors.json.gz` 中的 `bank_id`。`sources.json.gz` 先列全體前景，再依序列出背景，含 GBIF 記錄、iNaturalist 觀察與照片 ID、原始網址、署名、授權、校正方向後的尺寸和裁切座標。遮罩檔名標出起始列，每檔至多 5,000 張，每張以大端位元順序逐列打包，占 32,768 bytes。
- [heads.npz](frozen/heads.npz) 以 NumPy 保存原始分類層參數、Train 原圖特徵的 mean 和 std、標籤及種子，讀取無須 pickle。每個模型的 weight 排列為方法、種子、鳥種、特徵。兩個 `test_*.npz` 的 `x` 依序是畫面、照片、特徵，已做 L2 正規化，保存為 float16。參見 [replay.py](replay.py)。
- [main](results/main/) 為最初 18 次訓練與九種測試畫面。[mixed_control](results/mixed_control/) 是事後補做的六次 Mixed ERM，僅三種主畫面。[history](results/history/) 記錄每輪 Validation 與被選中的分類層。歷史 `.pt` 的 SHA-256 用於核對打包前的來源，存放的 NumPy 權重另列於 [checksums.json](checksums.json)。
- 新匯出的指標與 `comparison.json` 使用 0–100。歷史 `main/metrics.csv` 的準確率等比例使用 0–1。`macro_cross` 是各鳥種 Cross 召回率平均，`macro_f1_cross` 才是 Macro-F1。按鳥種表中 `support` 代表該類測試照片數。
- 儲存庫保留重算與追溯所需的資料。未收錄整批原圖、可變動的 SQLite、所有訓練特徵或完整預訓練骨幹。從特徵重算分類結果和重新訓練是兩個步驟。若要從頭重建，還需要原始照片、相符的模型版本和環境。

[回首頁](../README.md) · [V1 報告](../history/v1/report.md) · [組員以 V1 進行的延伸分析](../analysis_v2/README.md)
