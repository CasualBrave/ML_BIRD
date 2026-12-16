# 同一隻鳥換了背景，兩種分類器還認得嗎？

**只放一張選 F4。** 有時間就補上最常見的 F5，再用 F7 說明例外。F6 適合回答「分數變化較小就一定認得更準嗎？」

ResNet-50 的 7,557 張測試照各跑三個訓練種子。從同種鳥照片的背景換到異種鳥照片的背景後，ERM 的準確率由 64.38% 降到 49.54%，GroupDRO 由 63.91% 降到 60.57%。**在異種背景上，GroupDRO 高出 11.02 個百分點。** 兩種實拍背景間的平均分數反應從 2.988 降到 2.639，降幅 11.7%。原始照片上，GroupDRO 的準確率則低 8.13 個百分點。

| 異種背景下的結果 | 照片與種子的配對次數 | 比例 |
|---|---:|---:|
| F4　只有 GroupDRO 答對 | 3,945 | 17.4% |
| F5　兩者都答對 | 9,786 | 43.2% |
| F6　兩者都答錯 | 7,494 | 33.1% |
| F7　只有 ERM 答對 | 1,446 | 6.4% |

共 22,671 次配對，同一張照片出現三次。表格涵蓋所有測試照，含同種背景就答錯的情況。四張示例各代表一種結果，比例請以上表為準。

## 先看左邊，再看下方數字

左上與左下固定同一隻鳥，只替換背景。兩張大圖都針對左下的異種背景。**暖色支持正確鳥種，冷色降低支持，白線標出鳥身遮罩。** 下方數字是正確鳥種換景前後的預測機率。色階在同一張圖的兩個分類器間共用，請勿跨照片比較亮度。

### F4　白尾八哥，換景後只有 GroupDRO 答對

![白尾八哥換到黃頭鷺照片提供的背景後，ERM 誤判為黃頭鷺，GroupDRO 仍認出白尾八哥](figures/F4.png)

先看左下角的草地。這個背景取自黃頭鷺的照片。圖中 ERM 剛好猜成黃頭鷺，白尾八哥從 **93.0% 降至 5.4%**。GroupDRO 從 **84.8% 降至 55.8%**，仍把白尾八哥排第一。灰底時兩者都認得，機率分別為 99.3% 和 98.2%。

三個種子中 ERM 都答錯，另外兩次猜成夜鷺。GroupDRO 三次都答對。這張照片的平均換景反應從 3.07 降到 2.64。能確認的是換景造成的分數變動較小，熱圖無法單獨證明模型只靠草地猜鳥。

### F5　黑冠麻鷺，兩者都認得

![黑冠麻鷺換景後兩種方法都答對，暖色集中在鳥身周圍](figures/F5.png)

這是最常見的結果。沿白線看胸腹，兩者的暖色都集中在鳥身附近。即使第一名不變，20 類分數仍有變動，平均換景反應分別為 2.50、2.29。圖中的 100.0% 為四捨五入。

### F6　珠頸斑鳩，兩者都誤判為紅冠水雞

![珠頸斑鳩換到水面背景後，兩種方法都猜成紅冠水雞](figures/F6.png)

平均換景反應從 3.97 降到 3.28，但兩者都答錯。整體分數變動較小，仍可能讓正確鳥種掉出第一名。鳥身附近的草葉也被遮罩保留，解讀時要留意。

### F7　大冠鷲，只有 ERM 答對

![大冠鷲換景後 ERM 仍答對，GroupDRO 猜成白尾八哥](figures/F7.png)

GroupDRO 給大冠鷲的機率由 95.8% 降到 7.1%，三個種子都誤判為白尾八哥。這是改善有例外的證據。此例尾部遮罩斷開，適合講分類結果，不適合解釋尾部特徵。

## 如何選圖與計算

1. 以異種背景上的對錯分成四組，保留三個種子都屬於同一組的照片。再要求兩種分類器在同種背景與灰底都連續三次答對，鳥身遮罩占畫面 8% 至 50%。四組分別剩 27、886、6、2 張可選。
2. 用三種子平均的 ERM 換景反應、GroupDRO 換景反應及兩者差值，與各組在篩選畫面及對照條件前的中位數比較。各項距離除以組內標準差後相加，選距離最小的照片。選圖沒有用熱圖顏色，也沒有要求 GroupDRO 的反應必須降低。後兩組可選照片較少，僅作示例。
3. 換景反應取兩張背景的 20 類原始分數差，扣掉各類共同的平均差後算均方根。這裡使用未模糊、未校準的分數。反應越小代表整體分數分布變化越小。這個量與單一鳥種的機率不同。
4. 圖中沿用 F 版和種子 20261201，逐格停用 ResNet-50 最後 8 × 8 特徵圖，量測正確鳥種相對其餘 19 類的對數勝算變化。單格會涵蓋周圍資訊。整體結論依據完整配對測試，四張熱圖只用來解釋個案。

重製程式為 `analysis_v2/representative_f.py`，數值在 `analysis_v2/results/v1_heads_20261216/spatial_cases/representative_f/selection.csv`。

### 照片來源

iNaturalist，依鳥身、同種背景、異種背景排列。皆採 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 授權，已合成及疊加熱圖。

- F4　[Jeff Giddins](https://www.inaturalist.org/observations/356974867) ／ [Hong](https://www.inaturalist.org/observations/188873246) ／ [jamg0121](https://www.inaturalist.org/observations/328018500)
- F5　[ying0306](https://www.inaturalist.org/observations/300386977) ／ [Lijin Huang](https://www.inaturalist.org/observations/379569855) ／ [Hong](https://www.inaturalist.org/observations/107299942)
- F6　[汪俊良](https://www.inaturalist.org/observations/120147152) ／ [彭啟賢](https://www.inaturalist.org/observations/116044076) ／ [Kinmatsu Lin](https://www.inaturalist.org/observations/232222605)
- F7　[Stanley Chan](https://www.inaturalist.org/observations/191668984) ／ [Hong](https://www.inaturalist.org/observations/13377263) ／ [huaitech](https://www.inaturalist.org/observations/176573732)
