# V2 補充實驗

[回到報告結果](../REPORT.md) · [課堂版本的實際參數](../results/main/plan.json)

以下實驗沿用 V2 特徵與 2,802 張測試照，探索看過主實驗後提出的問題。沒有獨立的新測試集。課堂主表用的是每輪 21,600 次平衡抽樣的 Group DRO，請分開引用。

## 1. 原圖準確率能否保住？

[original_retention](original_retention/) 按 5% 間隔搜尋 ERM、Mixed ERM、Group DRO 的分類層組合。每個骨幹只用 Validation 選一組共用於三個種子的權重。`primary` 允許平均原圖準確率比 ERM 低 0.5 個百分點，各種子最多低 1 個百分點，Same 平均須達到 ERM，再優先提高 Cross。這是受限制的權重搜尋。詳細定義與結果見[設定](original_retention/plan.json)、[權重](original_retention/selection.json)、[測試](original_retention/test.json)。

## 2. 調整損失與完整遍歷各有什麼影響？

[equal_views_joint](equal_views_joint/) 的 Mixed111 和 DRO111 保留原抽樣方式，將三種畫面的固定或起始權重改為等權。JointLoss 使用同一個分類器聯合最佳化三項損失。AllOnce 每輪讓 21,533 張訓練照片各自的三種畫面都出現一次，總共 64,599 個畫面。這也改變了每輪曝光量。[設定](equal_views_joint/plan.json) · [測試](equal_views_joint/test.json)

## 3. 每輪抽 64,599 次等於每張都看過嗎？

[waterbirds_sampling](waterbirds_sampling/) 讓每個群組有相同的抽中機率，允許重複，batch 為 128。FixedGroups 和這一版 Group DRO 共用抽樣序列，只有後者更新群組權重。兩者均抽 64,599 次，不能保證全數看過。與 AllOnce 比較還涉及批次、群組分布和更新次數。[設定](waterbirds_sampling/plan.json) · [測試](waterbirds_sampling/metrics.json)

## 讀表範例

下表是三個種子的平均準確率，單位為百分比。要判斷動態加權的效果，請比較同一實驗中具有相同抽樣設定的兩列。

| 實驗 | 方法 | ResNet 原圖 | ResNet Cross | EUPE 原圖 | EUPE Cross |
| --- | --- | ---: | ---: | ---: | ---: |
| 課堂主表 | Mixed ERM | 84.68 | 69.93 | 84.53 | 65.55 |
| 課堂主表 | Group DRO | 82.99 | 73.55 | 80.79 | 69.24 |
| 原圖限制 | primary | 85.78 | 74.08 | 85.58 | 67.42 |
| 三種等權 | Mixed111 | 84.58 | 72.36 | 84.34 | 69.61 |
| 三種等權 | DRO111 | 82.62 | 73.30 | 79.43 | 70.56 |
| 聯合損失 | JointLoss | 85.18 | 73.15 | 84.73 | 70.06 |
| 每個畫面一次 | AllOnce | 85.43 | 74.67 | 84.77 | 70.37 |
| 有放回抽樣 | FixedGroups | 84.27 | 72.39 | 85.02 | 70.59 |
| 有放回抽樣 | Group DRO | 81.45 | 72.70 | 79.13 | 72.02 |

這三個目錄保存當時的計畫、選模紀錄、預測、測試結果與研究程式。程式沿用研究機上的相對位置和快取，環境說明見[實作索引](../pipeline/README.md)。`../frozen/heads.npz` 僅含課堂四種方法的分類層。
