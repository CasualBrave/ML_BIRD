# V2 實作索引

本目錄保留產生報告數字的研究程式，供查核方法與參數。從 Git 直接執行的離線重算入口是 [replay.py](../replay.py)，重建換景圖請用 [sample.py](../sample.py)。兩者皆已獨立於研究機的磁碟配置。

| 階段 | 主要程式 | 查核重點 |
| --- | --- | --- |
| 蒐集 | [collect](collect.py)、[resolve](resolve.py)、[download](download.py) | 台灣、日期、分類、授權、原始照片網址及重複紀錄 |
| 分組和篩選 | [prepare](prepare.py)、[pool_policy](pool_policy.py)、[pool_v2](pool_v2.py) | 保留 V1 評估組和背景，依觀察紀錄隔離，防止跨集合重複 |
| 找鳥與裁切 | [infer](infer.py)、[batching](batching.py)、[yolo_batch](yolo_batch.py) | YOLO11s-seg、SAM 2.1 Tiny、HQ-SAM 2、遮罩檢查與裁切座標 |
| 固定實驗清單 | [preview_train](preview_train.py)、[feature_data](feature_data.py) | 從指定快照挑選有遮罩的訓練照片，固定其他集合與供圖，建立配對 |
| 特徵 | [feature_cache](feature_cache.py)、[feature_fast](feature_fast.py)、[模型載入](../../experiment/models.py) | 512 像素輸入、凍結骨幹、ImageNet 正規化與快取 |
| 訓練 | [train_six](train_six.py)、[共用訓練核心](../../experiment/train.py)、[Mixed ERM](mixed_control/compare.py) | 三個種子，先跑 ERM、Group DRO、DFR，另補同批次 Mixed ERM |
| 評估與熱圖 | [score_six](score_six.py)、[ablation](heatmaps/ablation.py)、[figure](heatmaps/figure.py) | 三個主畫面、額外干預、分類層輸出和特徵位置消融 |

## 原研究環境

訓練紀錄中的 PyTorch 是 2.11.0+cpu，特徵擷取另用 CUDA。研究程式以 Windows、Python 3.11、D 槽的 `ML_BIRD_V2` 研究資料夾、既有 SQLite 狀態和特定快照為前提。上游還用到 Ultralytics、SAM 2.1、HQ-SAM 2、SciPy、OpenCV、psutil 與 Pillow。兩套 SAM 需要各自相容的環境。模型檢查碼見 [infer.py](infer.py) 和 [experiment.json](../../config/experiment.json)。根目錄設定的 256 是 V1 尺寸，V2 特徵程式直接使用 512 × 512 影像。

研究程式原本在儲存庫旁執行。為了讓檔名能對回紀錄，保留當時的相對位置假設，將個人模型快取路徑改成共用的 `ROOT/models`。以下表格列的是研究機的目錄對照。請勿直接在結果目錄內執行會寫入的舊程式。

| Git 中的位置 | 研究機原本相對於工作區的位置 |
| --- | --- |
| 儲存庫根目錄 | `ML_BIRD/` |
| 本目錄第一層程式和範本 | `v2/` |
| [pilot](pilot/) | `v2_pilot/` |
| [mixed_control](mixed_control/) | `output/v2_final_1216/mixed_control/` |
| [heatmaps](heatmaps/) 中的兩個程式 | `output/v2_final_1216/` |
| [補充實驗](../supplement/) 的三個子目錄 | `output/v2_final_1216/` 下的同名子目錄 |

完整訓練需要額外的研究資料和特徵快取。重新查詢 GBIF 也可能因觀察更新而改變結果。對照既有數字時，優先使用[固定資料與重算指令](../README.md)。
