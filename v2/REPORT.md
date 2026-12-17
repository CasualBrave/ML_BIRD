# 同一隻鳥，換了背景還認得嗎？

[回到首頁](../README.md) · [課堂簡報](presentation/ML_BIRD_V2_Final.pdf) · [結果重算](README.md) · [補充實驗](supplement/README.md)

## 研究問題與發現

如果鳥身不動，只改變牠周圍的環境，模型會不會改答案？我們用兩種方式衡量這個問題。**Flip** 計算有多少預測跟著背景改變。**Both** 要求模型在兩種背景下都答對，排除兩次都猜錯同一鳥種造成的假象。

在這批測試照上，Group DRO 相對原圖基準讓兩個模型每 100 組多答對約 8 至 9 組。把比較對象改成看過相同換景樣本的 Mixed ERM，Group DRO 的 Cross 準確率仍高出 3.63 和 3.69 個百分點。這項改善伴隨原圖準確率下降。

## 1. 資料來源與兩版差別

我們透過 [GBIF](https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7) 查詢 iNaturalist 研究級觀察，再從 [iNaturalist Open Data](https://registry.opendata.aws/inaturalist-open-data/) 取圖。V2 沿用 [V1 的 20 個鳥種](../frozen/dataset.json)，限定台灣、有靜態照片、觀察日期截至 2026-12-01，保留有攝影署名及 CC0、CC BY 或 CC BY-NC 的原始影像。[查詢條件](pipeline/collect.py) · [逐張照片的來源、署名與授權](frozen/sources.json.gz)

| 項目 | V1 | V2 課堂報告版 |
| --- | --- | --- |
| 來源檔、裁切 | medium，全幅縮放至 256 × 256 | original，先裁正方形，再縮放至 512 × 512 |
| 鳥身遮罩 | YOLO11s-seg，部分改用另一張照片或 Mask R-CNN | YOLO11s-seg 定位，SAM 2.1 Tiny 或 HQ-SAM 2 分割 |
| 主要隔離單位 | 觀察者和攝影署名 | 觀察 ID，同一觀察的照片不跨集合 |
| Train / Probe | 31,317 / 7,725 | 21,533 / 2,747 |
| Validation / Test | 5,077 / 7,557 | 1,729 / 2,802 |
| 前景照片 | 51,676 | 28,811 |
| 背景庫 | 1,069 塊實拍背景，另有 9 張生成背景供干預測試 | 1,065 塊實拍背景，正式換景未使用生成背景 |
| 實驗方法 | ERM、Mixed ERM、Group DRO、DFR、ShortcutProbe | ERM、Mixed ERM、Group DRO、DFR |

**28,811 張指這次固定用於實驗的前景照片**，來自 22,448 筆觀察。Train 包含 15,170 筆觀察的 21,533 張照片，其中 8,823 張與 V1 Train 的照片 ID 相同，另有 12,710 張照片 ID 未出現在 V1 前景清單。Probe、Validation、Test 則分別取自 V1 各自的子集。V2 的 Train 初選有 21,542 張具遮罩的照片，補做保留組比對後有 9 張未納入。[資料快照](frozen/dataset.json) · [各鳥種和各集合的張數](results/species_counts.csv)

V2 採用 2026-12-16 的實驗快照。它反映當時已通過審查並納入實驗的資料量，不能用來估計台灣 iNaturalist 上的全部可用照片。兩版的資料量、切分方式、取圖尺寸和構圖都改變了，無法單獨估計解析度的影響。[V1 完整報告](../history/v1/report.md) · [V1 成績](../reference/metrics.csv)

## 2. 如何只改變背景

![原圖、同種換景、異種換景、原圖基準熱圖和 Group DRO 熱圖](case/compare.png)

左起依序是 Original、Same、Cross，以及在同一張 Cross 上的 Baseline 與 Group DRO 熱圖。前景取自[郭振耘](https://www.inaturalist.org/observations/71113486)，林地取自[同學凃以恒](https://www.inaturalist.org/observations/278307785)，水面取自[梁士明](https://www.inaturalist.org/observations/102081247)。三張均來自 iNaturalist，採 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，已裁切、合成並疊加熱圖。

1. **找出鳥身。** YOLO11s-seg 提供鳥的位置，再將局部區域與框交給 SAM。入選影像的最終遮罩有 24,907 張來自 SAM 2.1 Tiny，3,904 張來自 HQ-SAM 2。遮罩保留模型判定為鳥的像素，鳥嘴或腳等細部仍可能被漏掉。
2. **裁成正方形。** 先校正 EXIF 方向，找出能包住目標框和遮罩的正方形。RGB 用 Lanczos 縮放，遮罩用 nearest neighbour。兩者對齊為 512 × 512，保留鳥的長寬比。這張完成裁切的照片叫 Original。
3. **準備空背景。** 把 V1 已審查的無鳥正方形座標映射回原始照片，再裁切並縮放到 512 × 512。Train、Probe、Validation、Test 分別有 339、188、188、350 塊。背景供圖和前景照片分開計數。
4. **產生配對。** Same 的背景供圖與前景屬於同一鳥種，Cross 來自其他鳥種。每個集合內依鳥種打亂前景順序，輪流配對另外 19 種，再從該種的背景庫抽一塊。兩張合成圖保留相同的鳥身像素、大小與位置。兩者都經過貼合，可減少比較原圖與合成圖時的干擾。

[定位和裁切](pipeline/infer.py) · [前景與背景配對](pipeline/feature_data.py) · [合成和特徵擷取](pipeline/feature_cache.py) · [重建圖片](sample.py)

## 3. 訓練與公平比較

兩個模型都使用預訓練且凍結的特徵擷取器。ResNet-50 用全域平均池化取得 2,048 維特徵，EUPE ViT-Tiny/16 用 CLS 取得 192 維特徵。各畫面分開計算特徵並做 L2 正規化，使用 Train 原圖估計的逐維平均與標準差標準化，最後訓練 20 類線性分類層。兩個分類層分別有 40,980 與 3,860 個可學參數。

| 方法 | 看過哪些資料 | 如何訓練 |
| --- | --- | --- |
| Baseline (ERM) | Train 原圖 | 每輪打亂 21,533 張原圖，最小化平均交叉熵 |
| Mixed ERM | Train 的 Original、Same、Cross | 平衡抽取 60 組，損失權重固定。三種畫面起始總權重依序為 50%、40%、10%，各畫面內按 Train 鳥種頻率分配 |
| Group DRO | 與 Mixed ERM 使用同一批次和初始權重 | 每批按群組平均損失更新權重，損失較大的群組會提高相對權重 |
| DFR | 獨立 Probe 的三種畫面 | 以最小鳥種 58 張為上限，每組抽 58 個畫面，共 3,480 個。每個種子做三次平衡重訓並平均參數，使用 Validation 選 L1 強度與輪次 |

**抽樣和計算損失是兩個決定。** Mixed ERM 和 Group DRO 都把 20 種 × 3 種畫面分為 60 組，每批每組抽 4 張，合計 240 張。每輪 90 批，共抽 21,600 次，允許重複。5:4:1 指損失權重，三種畫面在每批各 80 張。Group DRO 將各組權重乘上 `exp(0.01 × 該組平均損失)` 後再正規化。Mixed ERM 是事後補做的對照，用來分開討論換景訓練和動態加權的貢獻。

三個種子為 20261201、20261202、20261203，共用同一份切分。各跑 15 輪，每輪以 Validation 的 60 組準確率平均值和最低值各占一半選模，同分取較低交叉熵。不同種子的平均只反映同一切分下的重跑結果。DFR 的小組樣本量限制是可能原因之一，還需要固定其餘條件調整每組樣本量才能驗證。

[模型與權重來源](../config/experiment.json) · [V2 訓練設定](results/main/plan.json) · [共用訓練核心](../experiment/train.py) · [Mixed ERM 對照](results/mixed_control/plan.json) · [Group DRO 論文](https://arxiv.org/abs/1911.08731) · [DFR 論文](https://arxiv.org/abs/2204.02937)

## 4. 測試結果

每格為三個種子的平均百分比，使用相同 2,802 個測試前景。Original、Same、Cross 為 Top-1 Accuracy。Both 要求同一對 Same 和 Cross 都正確。Flip 是兩次預測不同的比例，越低代表答案越一致。Macro-F1 先逐鳥種計算 F1，再對 20 種等權平均，最後跨種子平均。

| 模型 | 方法 | Original | Same | Cross | Both | Flip ↓ | Cross Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | ERM | 85.33 | 77.94 | 63.73 | 55.96 | 39.92 | 62.30 |
| ResNet-50 | Mixed ERM | 84.68 | 79.19 | 69.93 | 61.82 | 34.09 | 68.56 |
| ResNet-50 | Group DRO | 82.99 | 79.13 | 73.55 | 64.49 | 31.00 | 72.89 |
| ResNet-50 | DFR | 79.42 | 75.05 | 66.13 | 56.27 | 38.84 | 65.18 |
| EUPE ViT-Tiny/16 | ERM | 85.75 | 72.98 | 60.05 | 51.84 | 41.63 | 59.03 |
| EUPE ViT-Tiny/16 | Mixed ERM | 84.53 | 75.04 | 65.55 | 57.61 | 36.11 | 64.40 |
| EUPE ViT-Tiny/16 | Group DRO | 80.79 | 73.32 | 69.24 | 60.12 | 32.85 | 68.92 |
| EUPE ViT-Tiny/16 | DFR | 74.32 | 68.39 | 55.96 | 47.41 | 44.68 | 54.66 |

- **背景影響。** 從 ERM 的 Same 換到 Cross，ResNet-50 準確率下降 14.22 個百分點，EUPE 下降 12.93 個百分點。鳥身不變時，背景仍會影響辨識結果。
- **動態加權的貢獻。** 相對 Mixed ERM，Group DRO 的 Cross 準確率分別多 3.63 和 3.69 個百分點。相對 ERM，Both 則提高 8.53 和 8.28 個百分點。兩組差值的基準不同。
- **取捨。** Group DRO 在本表的 Cross 和 Both 最高，原圖則由 ERM 最高。DFR 相對 ERM 的 Cross 在 ResNet-50 提高 2.40 個百分點，在 EUPE 下降 4.09 個百分點。差值使用未四捨五入的數字計算。

[平均成績](results/summary.csv) · [每個種子](results/by_seed.csv) · [每個鳥種](results/by_species.csv) · [簡報數據來源](results/mixed_control/comparison.json)

## 5. 第 11 頁的熱圖能說明什麼？

在黑冠麻鷺案例中，ResNet-50 基準模型給正確鳥種的平均機率從林地的 **99.98%** 降到水面的 **6.00%**。Group DRO 在相同水面圖上給出 **99.43%**。這些數字是同一張圖的三次 Softmax 機率平均，整批測試準確率見上表。

我們依序移除 ResNet 最後一層 16 × 16 特徵圖各位置對全域平均的貢獻，重新計算黑冠麻鷺相對其餘 19 類的 log-odds。暖色代表該位置支持正確類別，藍色代表它降低正確類別的相對分數。圖中兩個分類器採第一個種子和共用色階。選例時特別挑了基準模型三次皆錯、Group DRO 三次皆對的圖片。這是解釋模型行為的個案，熱圖無法精確定位模型視線或代表所有測試照片。

[熱圖計算](pipeline/heatmaps/ablation.py) · [繪圖方式](pipeline/heatmaps/figure.py) · [照片來源](case/credit.json) · [6 張原始熱圖矩陣](case/activation.npz)

## 6. 解讀限制

同一位攝影者可以跨集合，測試用的 350 塊背景也會重複出現。合成邊緣、光線、比例和遮罩誤差都可能影響結果。測試結果支持模型在這組控制換景下較穩定，仍需獨立攝影者和新背景來檢驗野外泛化。若要分離解析度的影響，可以固定相同的照片 ID、切分、裁切和換景配對，只改變輸入尺寸。

[額外實驗](supplement/README.md)另外比較完整遍歷、等權損失與分類器融合。這些設定在看過主實驗後才探索，使用同一測試集，應和課堂主表分開解讀。
