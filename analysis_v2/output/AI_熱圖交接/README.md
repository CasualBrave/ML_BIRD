# ML_BIRD 熱圖交接｜換景誤判與背景負向熱度

**最新案例請先看 [T4 至 T6 的對照與數據](paired.md)。** 同一片水面上，ERM 把白頭翁和黑冠麻鷺都猜成夜鷺。GroupDRO 兩隻都答對，且三個種子的背景負向熱度都下降。兩隻鳥各在 350 張背景、三個種子下零誤判。

![T4 白頭翁，背景負向熱度減少 46.5%，換景誤判 97 次降至零](figures/T4.png)

## 給接手 AI 的起始指令

> 先讀本檔和 paired.md，再用 inventory.csv 找圖，用 sources.csv 查鳥身與背景。執行 python verify.py 核對新舊熱圖和換景結果。T4、T5、T6 用 bank 856，來源請查 selected_background。舊例 S2、T1 用 bank 1041。區分「背景負向熱度下降」「換景後零誤判」「模型完全不使用背景」。沿用已存資料即可，不需連網、下載照片或重新訓練。

![S2 黑冠麻鷺。ERM 猜夜鷺，GroupDRO 答對。](figures/S2.png)

**研究問題**　固定同一隻鳥，模型會不會因背景改變而認錯？照片用同一張遮罩貼到不同背景。兩種方法共用凍結的 ResNet-50，使用不同的線性分類頭。ERM 為基準，GroupDRO 為比較方法。

## 1　找圖

表中的編號都是零起算的陣列索引。點圖號看 PNG。S 系列是挑選出的背景負向熱度下降示例。F 系列也有反例。S3 和 F1 是同一張輸入。F4 到 F7 各有完整版和精簡版。

| 圖號 | 正確鳥種 | 鳥身 index | 同種背景 same | 異種背景 cross | 顯示的換景後答案 ERM → GroupDRO |
|---|---|---:|---:|---:|---|
| [S1](figures/S1.png) | 黑冠麻鷺 | 41617 | 767 | 982 | 夜鷺 → 黑冠麻鷺 |
| [S2](figures/S2.png) | 黑冠麻鷺 | 42838 | 777 | 1041 | 夜鷺 → 黑冠麻鷺 |
| [S3](figures/S3.png) ／ [F1](figures/F1.png) | 麻雀 | 176 | 1092 | 795 | 夜鷺 → 麻雀 |
| [S4](figures/S4.png) | 野鴿 | 27597 | 1109 | 896 | 野鴿 → 野鴿 |
| [S5](figures/S5.png) | 蒼鷺 | 33660 | 978 | 879 | 蒼鷺 → 蒼鷺 |
| [F2](figures/F2.png) | 黑冠麻鷺 | 43618 | 760 | 1109 | 大冠鷲 → 黑冠麻鷺 |
| [F3](figures/F3.png) | 白腰鵲鴝 | 19481 | 1072 | 1055 | 黑冠麻鷺 → 白腰鵲鴝 |
| [F4](figures/F4.png) ／ [短版](figures/F4_short.png) | 白尾八哥 | 5544 | 969 | 835 | 黃頭鷺 → 白尾八哥 |
| [F5](figures/F5.png) ／ [短版](figures/F5_short.png) | 黑冠麻鷺 | 41778 | 762 | 1088 | 黑冠麻鷺 → 黑冠麻鷺 |
| [F6](figures/F6.png) ／ [短版](figures/F6_short.png) | 珠頸斑鳩 | 7396 | 1009 | 1038 | 紅冠水雞 → 紅冠水雞 |
| [F7](figures/F7.png) ／ [短版](figures/F7_short.png) | 大冠鷲 | 46163 | 1020 | 1080 | 大冠鷲 → 白尾八哥 |

[inventory.csv](inventory.csv) 列出每個版本在專案中的相對路徑與 SHA-256。套件包含上表 16 張主圖及 T1、T4、T5、T6。較早的 C、E、G 系列只附路徑和來源。C1 到 C4 的鳥身索引依序是 76、71、17、94。E1 到 E3、G1 到 G3 各自沿用 F1 到 F3 的鳥身。

| 系列 | 圖上的區塊如何產生 | 專案中的程式 |
|---|---|---|
| **S、F** | 停用一格特徵，比較正確鳥種對其餘 19 類的支持度 | target_maps.py、representative_f.py、find_blue_cases.py、blue_slides.py |
| E | 分解正確鳥種與指定競爭鳥種的分數差，對兩個分類器固定同一對鳥種 | spatial_cases.py、show_cases.py |
| G | 在輸入照片上逐區模糊或灰色遮擋，16 × 16 視窗每次移動 4 像素 | local_occlusion.py、occlusion_figures.py |
| C | Grad-CAM，依正確類分數的梯度加權並保留正值。C1、C2 使用 EUPE，C3、C4 使用 ResNet-50 | bird_maps.py |

## 2　回到原始資料庫

- 專案在 `~/ML_BIRD`，下文以 `REPO` 表示。模型和資料在 `~/data/ML_BIRD`，以 `DATA` 表示。`RUN = DATA/run`。換電腦時先查看 `experiment/settings.py` 及環境變數 `ML_BIRD_DATA`。
- [sources.csv](sources.csv) 可用 `index + role` 查找。圖中鳥身用 `bird`，水面等換景背景用 `cross`，同種對照用 `same`。T1 兩隻鳥共用 `T1_background`。每筆包含照片網址、觀察頁、作者、授權、原圖尺寸、裁切框、SHA-256、本機快取與原始分片。
- iNaturalist 的 `obs` 是觀察編號，`photo` 是照片編號，兩者都不同於專案的 `index` 及 `bank_id`。公開版 sources.csv 的 cache_file 相對於 DATA。本機快取檔沒有副檔名，路徑規則是 `DATA/photos/{photo % 256}/{photo}`。
- V1 的來源清單保存在 `REPO/frozen/manifest.json.gz` 與 `background_donors.json.gz`，遮罩為 `masks.npy.gz`。解壓後使用 `RUN` 下的同名檔。訓練用遮罩隨資料凍結，這次沒有重新分割。
- 專案 README 的原始 SQLite 根目錄範例為 `F:/data/taiwan_bird_backgrounds/formal`。本機未掛載該位置。分片名稱和查詢方式來自清單及 `experiment/inputs.py`，此次用本機快取驗證 SHA-256 與重建像素。CSV 的 `mask_shard_hint` 只供尋找原庫，正式重算請讀 `masks.npy`。

### S2 的兩張來源照

| 角色 | 原始觀察與照片 | 本機路徑，相對 DATA | 原始 SQLite，相對分片根目錄 |
|---|---|---|---|
| 黑冠麻鷺，alexsu | [觀察 68119278](https://www.inaturalist.org/observations/68119278) · [照片 110222881](https://inaturalist-open-data.s3.amazonaws.com/photos/110222881/medium.jpeg) | `photos/33/110222881` | `images/5043_038.db` |
| 水面，Kinmatsu Lin | [觀察 248198095](https://www.inaturalist.org/observations/248198095) · [照片 443425921](https://inaturalist-open-data.s3.amazonaws.com/photos/443425921/medium.jpg) | `photos/129/443425921` | `images/144455_002.db` |

原始資料庫有兩份來源照。左側的換景照由程式現場合成。若有原庫，對相應分片以唯讀方式執行 `SELECT jpeg FROM images WHERE obs=?`，參數分別是 68119278 和 248198095。兩張皆為 CC BY-NC 4.0。水面來自大白鷺的照片，裁切框為左、上、右、下 `[242,58,500,316]`，右下界不含在內。這和 ERM 實際猜的夜鷺是兩件事。

### 重建 S2 的輸入

先校正 EXIF 方向及轉 RGB。前景來源整張縮放，背景先裁切再縮放，皆使用雙線性縮放到 256 × 256。以下直接讀取已處理好的陣列。

```python
import json
import numpy as np
from pathlib import Path

run = Path.home() / "data" / "ML_BIRD" / "run"  # 如設定 ML_BIRD_DATA 請改用該目錄下的 run
i = 42838
row = json.loads((run/"manifest.json").read_text("utf-8-sig"))[i]
bank = np.load(run/"real_bank.npy", mmap_mode="r")
bird = np.load(run/"images.npy", mmap_mode="r")[i]
packed = np.load(run/"masks.npy", mmap_mode="r")[i]
mask = np.unpackbits(packed, axis=1).astype(bool)
assert row["cross"] == 1041 and row["same"] == 777
cross = np.where(mask[..., None], bird, bank[1041])
same = np.where(mask[..., None], bird, bank[777])
gray = np.where(mask[..., None], bird, np.uint8(128))
no_bird = bank[1041]
```

注意 `Interventions.batch("background_only", ...)` 預設取同種背景。要驗證 S2 的水面，直接取 `real_bank[1041]`。白線是遮罩輪廓，只用來對照熱度與統計區域，不裁切顏色。

## 3　熱圖區塊怎麼算

1. 將換景圖除以 255，再以 RGB 平均數 `[0.485,0.456,0.406]` 和標準差 `[0.229,0.224,0.225]` 正規化。凍結的 ResNet-50 在評估模式下輸出 `layer4` 特徵 A，形狀為 2048 × 8 × 8。兩種方法共用 A。
2. 平均池化得到 2048 維向量 v。依序做 L2 正規化、減去分類頭保存的 mean、除以 std，最後算 `z = W x + b`。20 個分數中最高者為預測鳥種。
3. 固定正確鳥種 y。用 `s = z[y] − logsumexp(z[其他 19 類])`，等價於 `ln(p / (1 − p))`。p 是正確鳥種的 softmax 機率。藍色不特指某個錯誤鳥種。
4. 逐次將第 r 列、第 c 欄的 2,048 個通道設為零。等價於 `v_off = v − A[:,r,c] / 64`，分母仍為 64。每次都重新做正規化及分類。**熱度 h = 完整圖的 s − 停用後的 s**。正值畫暖色，負值畫冷色。此為局部特徵干預，不能直接將全圖熱度相加還原預測機率。
5. 把帶正負號的 8 × 8 熱度雙線性放大成 256 × 256，`align_corners=False`。單格中心間距約 32 像素，感受野可以跨過鳥身邊界。顯示時，左右共用原始網格最大絕對值 M，先算 `asinh(9h/M)/asinh(9)`，再套用 `show_cases.py` 的 CM 色帶。不同照片不共用 M。
6. 統計採用上色前放大的熱度。在白線外全部像素平均 `max(−h,0)` 得到背景負向熱度 B，平均 `max(h,0)` 得到背景正向熱度。絕對熱度為兩項之和。**右上角 = 100 × (1 − B_GroupDRO / B_ERM)**。這是個案熱度的相對降幅，不是準確率或模型使用背景的百分比。

### 用 S2 驗算

| 同一張水面換景照 | ERM | GroupDRO |
|---|---:|---:|
| 第一名 | 夜鷺 | 黑冠麻鷺 |
| 黑冠麻鷺機率 | 47.83% | 96.14% |
| 背景負向熱度 B | 0.092330 | 0.049176 |
| 背景正向熱度 | 0.037214 | 0.024280 |
| 背景絕對熱度 | 0.129543 | 0.073456 |

`100 × (1 − 0.049176 / 0.092330) ≈ 46.7%`。想看一格怎麼影響答案，可在 [cells.csv](cells.csv) 篩選 `index=42838, row1=8, col1=1`。左下水面這格在 ERM 的熱度是 −0.1474，停用後正確鳥種機率從 47.83% 升到 51.51%，第一名改為黑冠麻鷺。GroupDRO 的同一格為 +0.0322，停用前後都答對。

## 4　零誤判怎麼解讀

![T1 同一片水面，左側無鳥，中間黑冠麻鷺，右側紅嘴黑鵯](figures/T1.png)

[T1](figures/T1.png) 的三張輸入都用背景 1041。紅嘴黑鵯 [觀察 329553190](https://www.inaturalist.org/observations/329553190) 的原配異種背景是 906，此處特別改用 1041。空背景仍須從 20 類選一種，不能將答案當作有鳥偵測。這張圖展示種子 20261201。

| 固定鳥身，替換 350 張實拍背景 | ERM 三個種子各自錯誤數 | GroupDRO 三個種子各自錯誤數 |
|---|---|---|
| 黑冠麻鷺 42838 | 1、1、4 | 0、0、0 |
| 紅嘴黑鵯 21314 | 30、53、10 | 0、0、0 |

每隻鳥為 350 張背景 × 3 個種子，並非 1,050 張獨立照片。固定 1041 時，GroupDRO 在三個種子都能跟著鳥種改變答案，拿掉鳥後也都不再猜這兩種。這支持模型用到前景線索。**零誤判只代表在這些背景下第一名都正確。** S2 在種子 20261201 的正確鳥種機率仍從約 74.16% 到 99.99% 不等。熱圖也仍有藍色。

選例經過篩選。第一輪從 7,557 張找出 58 張符合原配背景翻轉而 GroupDRO 在七種輸入全對的候選，排除 22583 的重算預測不一致，餘 57 張。第二輪另外挑了 48 張 GroupDRO 在原有輸入信心高、ERM 較容易受影響的照片。21314 是從第二輪挑出，同水面比較屬探索性展示。S 系列則從 1,004 張候選排除一張重算不符，再依背景熱度及換景反應跨種子下降等條件留下 11 張並選 5 張展示。不可將選例降幅當成全測試集平均。

背景庫測試集登記 360 格，其中 10 格未啟用，像素全零。排除 `813, 826, 855, 1005, 1036, 1042, 1068, 1078, 1094, 1101`。有效 350 格列在 [backgrounds.csv](backgrounds.csv)。[swap.npz](swap.npz) 儲存兩例完整分數，logits 維度為鳥、方法、種子、背景、20 類，empty 為只有背景的分數。bank_ids 提供實際編號，不能把 1041 當作長度 350 的陣列下標。

## 5　如何重算

### 只有交接包的 AI

解壓縮後，在本檔所在目錄執行 `python verify.py`，只需 Python 和 NumPy。這支程式不連網、不改檔。它從保存的 layer4 起算，核對舊例的 1,408 格及 T4、T5 三個種子的 768 格，並從已存的換景分數核對誤判數。新例資料在 [paired.npz](paired.npz) 與 [paired_scores.csv](paired_scores.csv)。以下為原 S、F 系列資料。

- [scores.csv](scores.csv) 每張輸入、每種方法一列，共 22 列。
- [cells.csv](cells.csv) 每格一列。row1、col1 從左上角 1 開始。mask_fraction 是名義上對應的 32 × 32 區塊中被鳥身遮罩覆蓋的比例。
- [features.npz](features.npz) 包含 ids、bank_id、input_rgb、mask、target、names、methods、features、mean、std、weight、bias、logits、heatmap。先用 `list(ids).index(42838)` 找位置。logits 的 65 次計算依序是完整圖和由左至右、由上至下停用 64 格。套件不含完整照片庫與 ResNet-50 主幹權重。
- [verify.py](verify.py) 是獨立算法實作。圖中熱度用 FP32 骨幹與雙精度分類運算，原始 V1 特徵快取曾使用 FP16，接近平手時要核對兩份預測。

### 有 ML_BIRD 專案及完整資料的 AI

在專案根目錄使用 `.venv/Scripts/python.exe -B analysis_v2/程式名.py`。以下程式會生成相應的分析輸出，僅閱讀或驗證時用上面的 verify.py 即可。

1. `target_maps.py` 生成 F1 到 F3，`representative_f.py` 生成 F4 到 F7。
2. `find_blue_cases.py` 篩選後執行 `blue_slides.py`，產出 S1 到 S5 和精簡版 F4 到 F7。
3. 多背景測試執行 `all_backgrounds.py` 和 `all_backgrounds.py --extra`。最後用 `heatmap_handoff.py` 導出 CSV、NPZ 與圖檔。README 和 verify.py 隨交接包保存。
4. 主幹權重在 `DATA/models/resnet50-0676ba61.pth`，分類器在 `RUN/heads/resnet50/20261201/{ERM,GroupDRO}.pt`。另兩個種子是 20261202 和 20261203。既有預測在 `RUN/results/resnet50_predictions.npz`。分析中間資料在 `REPO/analysis_v2/results/v1_heads_20261216/spatial_cases/`。

照片皆依原作者授權使用，來源與授權連結保留在 sources.csv 及 backgrounds.csv。換景、裁切與熱圖為分析加工。分享圖片時請保留署名並遵守各自的非商業等授權條件。
