# 暖色有多集中在鳥身上？

先看白色輪廓，再看顏色。**暖色**表示遮住這裡後，模型對正確鳥種的支持度下降。**冷色**表示遮住後支持度上升。接近色帶中央的暗色表示影響較小。

比較圖中，橫向看同一分類器的兩種測法，縱向看 ERM 和 GroupDRO。每欄共用色階，跨欄看位置和占比。**百分比是全部正向熱度中落在白線內的比例**，與答對機率是兩件事。

## G2　黑冠麻鷺的眼睛與鳥喙

![原特徵格和局部模糊對照，右欄能看出眼睛與鳥喙附近的暖色](figures/G2_compare.png)

看下排。原圖的大片暖色延伸到鳥喙外。用局部模糊逐格測試後，眼睛和喙附近的暖色更清楚，輪廓內占比從 **52.7% 到 76.5%**。兩張圖使用同一個 GroupDRO 分類器，改變的是測量方式。

這張圖也提醒我們要看背景。局部模糊下，GroupDRO 的輪廓內占比高於 ERM，但背景平均絕對影響也較高（0.071 對 0.053）。單看暖色集中度會漏掉這一點。改用灰色遮擋時，兩者的輪廓內占比排名還會對調。

[局部模糊大圖](figures/G2.png) · [灰色遮擋大圖](figures/G2_gray.png) · [灰色遮擋與原圖比較](figures/G2_gray_compare.png)

## G1　麻雀的暖色貼近輪廓，仍可能答錯

![麻雀灰色遮擋比較，兩排都能看見沿身體分布的暖色](figures/G1_gray_compare.png)

這裡用灰色遮擋看整個身形。右上 ERM 有 **71.6%** 的正向熱度在輪廓內，仍誤判為夜鷺。右下 GroupDRO 為 **54.2%**，卻認出了麻雀。暖色位置只告訴我們哪些區域幫了忙，最後還要看全部 20 類的分數。

換成局部模糊後，ERM 與 GroupDRO 的背景負向影響平均強度從 0.072 降到 0.036，背景正向影響卻從 0.055 升到 0.090。兩者的背景平均絕對影響接近（0.127 和 0.126）。**這張圖支持背景干擾減弱，但看不出背景的整體影響明顯降低。**

[局部模糊與原圖比較](figures/G1_compare.png) · [局部模糊大圖](figures/G1.png) · [灰色遮擋大圖](figures/G1_gray.png)

## G3　白腰鵲鴝的背部與胸腹

![白腰鵲鴝局部模糊比較，右下圖背部偏暖，胸腹偏冷](figures/G3_compare.png)

右下方沿背部有一條暖色帶，胸腹卻有冷色。即使兩處都在鳥身內，遮住它們的效果仍可能相反。這張圖的輪廓內占比排名也會隨遮擋方式改變。

[局部模糊大圖](figures/G3.png) · [灰色遮擋大圖](figures/G3_gray.png) · [灰色遮擋與原圖比較](figures/G3_gray_compare.png)

## 這些熱圖怎麼來的？

- 沿用 F 系列的三張換景合成照、凍結的 ResNet-50 和兩個 V1 線性分類器，種子為 20261201。這三例都刻意選自 ERM 誤判、GroupDRO 答對的案例，不能代表整體測試集。
- 原版逐一停用最後一層 8 × 8 特徵格。新版直接在 256 × 256 輸入上，以 16 × 16 視窗每次移動 4 像素，掃過 4,096 個中心。邊緣 2 像素漸淡，超出照片的部分裁掉。視窗重疊，所以熱圖不能解讀成逐像素的獨立效果。
- 主測試用高斯模糊（σ = 5）弱化局部細節，對照測試用灰色（RGB 各 128）覆蓋局部。灰塊會引入新邊緣，模糊也可能混合鳥身和背景。白線只用於顯示與統計，沒有裁掉任何熱度。
- 每次重算 20 類。令 p 為正確鳥種的 softmax 機率，支持度為 `ln(p / (1 − p))`。熱度等於原始支持度減去遮擋後支持度。先將帶正負號的熱度雙線性放大至輸入尺寸，再計算輪廓內正值總和占全圖正值總和的比例。背景平均絕對影響取白線外熱度的絕對值平均，保留正負兩種影響。色階壓縮只用於顯示。
- 重製時依序執行 `analysis_v2/local_occlusion.py` 和 `analysis_v2/occlusion_figures.py`。數值見 `analysis_v2/results/v1_heads_20261216/spatial_cases/occlusion.csv`。比較背景依賴時請固定照片和測法，並回到完整換景實驗確認。

### 照片來源

iNaturalist，依鳥身與背景順序列出，已做遮罩合成與熱圖疊加。除另註外採 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 授權。

- G1　[天牛](https://www.inaturalist.org/observations/157058466) ／ [Stephen Chou](https://www.inaturalist.org/observations/271261372)
- G2　[Aspen Shih](https://www.inaturalist.org/observations/332531902) ／ [MIMI](https://www.inaturalist.org/observations/283924564)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- G3　[野一點 A Little Wilder](https://www.inaturalist.org/observations/166466504) ／ [Kinmatsu Lin](https://www.inaturalist.org/observations/26441945)
