# 換景後，背景的干擾有變小嗎？

**簡報建議先放 S1，再放 S3。** 先沿白線找鳥身，再看白線外的水面。兩張熱圖使用同一張輸入和同一色階。暖色提高對正確鳥種的支持，冷色降低支持。右上角的百分比是背景負向熱度相對 ERM 的降幅。

## S1　黑冠麻鷺

![黑冠麻鷺下方的水面冷色變淡，GroupDRO 答對](figures/S1.png)

看鳥腳下方和右下角的水面。背景負向熱度減少 **41.1%**，正向熱度也減少，鳥身暖色仍可見。ERM 猜成夜鷺，GroupDRO 認出黑冠麻鷺。

> 同一隻鳥放到水面背景，右圖水面的藍色變淡了。把背景換回另一張照片，再看全部 20 類的分數，GroupDRO 的變動也比較小。這兩個結果都支持這隻鳥受背景影響較小。

## S2　黑冠麻鷺

![左下水面亮藍區域縮小](figures/S2.png)

看左下角。冷色範圍縮小，局部仍然很藍。**46.7%** 指整個輪廓外的平均降幅，個別位置仍可能有干擾。

## S3　麻雀

![麻雀下方的藍色水面在右圖變淡](figures/S3.png)

看麻雀下方橫跨畫面的藍色帶。背景負向熱度減少 **42.1%**，麻雀從第二名變成第一名。

## S4、S5　兩種方法都答對

[野鴿的樹枝背景](figures/S4.png)和[蒼鷺的天空背景](figures/S5.png)分別減少 **48.1%** 和 **48.3%** 的背景負向熱度。這兩張適合說明第一名不變，背景影響仍可能不同。

## 藍色變淡能說明什麼？

藍色變淡表示這張圖中，背景位置對正確答案的負面影響減弱。背景也可能用暖色幫模型猜對。這五例還核對了三件事。

- 背景正向熱度和正負合計的絕對熱度都下降。
- 用鳥身正向熱度作對照，背景負向熱度及絕對熱度的相對比例都下降。這有助排除整張熱圖一起等比例變淡的解釋。
- 固定鳥身，替換兩張實拍背景，20 類分數的變動也下降。以上方向在三個訓練種子均一致。

五張圖是刻意挑選的示例。**完整 7,557 張測試照的 ResNet-50 平均換景反應下降 11.7%**，這是兩張實拍背景間的分數變動，與各圖的冷色降幅不同。熱圖可定位線索，單格也會受到周圍資訊影響。

### 測量與選圖

沿用 F 版 8 × 8 特徵格與種子 20261201。逐格停用後，將完整圖與停用後的正確鳥種對其餘 19 類的對數勝算相減，得到熱度 h。雙線性放大後，在白線外所有位置平均 `max(−h, 0)` 得背景負向熱度，平均 `max(h, 0)` 得正向熱度。兩者相加得到平均絕對熱度。統計使用上色前的數值，白線只作定位和計算。

先依同種背景及灰底答對、GroupDRO 在異種背景答對、鳥身占比 5.5% 到 50%、三種子平均換景反應較低，選出 1,004 張。排除一張重算預測與既有紀錄不一致的照片。上述三項跨種子條件加上圖示種子背景負向熱度降逾 40%、絕對熱度降逾 30%、完全在遮罩外的原始格子負向熱度也下降，共 11 張符合。選取其中五張供展示。細項見 [scores.csv](scores.csv)。程式依序為 `find_blue_cases.py` 和 `blue_slides.py`。

### 原四張精簡版

[F4 白尾八哥](figures/F4.png) · [F5 黑冠麻鷺](figures/F5.png) · [F6 珠頸斑鳩](figures/F6.png) · [F7 大冠鷲](figures/F7.png)

這四張保留原本的四種分類結果，未套用上述選圖門檻。F7 的尾部遮罩有斷開，請避免解讀尾部熱度。

### 照片來源

iNaturalist，依鳥身及背景列出。照片已合成並疊加熱圖。除另註外皆為 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。

- S1　[cbroker](https://www.inaturalist.org/observations/250981768) ／ [Kinmatsu Lin](https://www.inaturalist.org/observations/41298257)
- S2　[alexsu](https://www.inaturalist.org/observations/68119278) ／ [Kinmatsu Lin](https://www.inaturalist.org/observations/248198095)
- S3　[天牛](https://www.inaturalist.org/observations/157058466) ／ [Stephen Chou](https://www.inaturalist.org/observations/271261372)
- S4　[彭明珠](https://www.inaturalist.org/observations/312118842) ／ [彭啟賢](https://www.inaturalist.org/observations/201000387)
- S5　[Jay Paroline](https://www.inaturalist.org/observations/329567757)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)） ／ [Hong](https://www.inaturalist.org/observations/120969602)
- F4　[Jeff Giddins](https://www.inaturalist.org/observations/356974867) ／ [jamg0121](https://www.inaturalist.org/observations/328018500)
- F5　[ying0306](https://www.inaturalist.org/observations/300386977) ／ [Hong](https://www.inaturalist.org/observations/107299942)
- F6　[汪俊良](https://www.inaturalist.org/observations/120147152) ／ [Kinmatsu Lin](https://www.inaturalist.org/observations/232222605)
- F7　[Stanley Chan](https://www.inaturalist.org/observations/191668984) ／ [huaitech](https://www.inaturalist.org/observations/176573732)
