# ML_BIRD · 同一隻鳥換了背景，模型還認得牠嗎？

[English](README.en.md) · [實驗進度與討論](https://github.com/CasualBrave/ML_BIRD/issues) · [第一版完整報告](history/v1/report.md)

我們固定同一隻台灣鳥的像素和位置，分別貼到同種鳥、其他鳥種照片裁出的空背景，再看 ResNet-50 和 EUPE 會不會改答案。第一版有 20 種鳥、51,676 張前景照、1,069 塊實拍背景和 9 張生成背景。測試的 7,557 張鳥照裡，光從同種換到異種來源背景，第一個種子的原圖基準就有 **52.3%（ResNet）和 59.9%（EUPE）** 改了答案。[30 組成績](reference/metrics.csv)

## 跑一次看看

有儲存庫權限的隊友可直接複製。使用 Git、Python 3.11 和獨立的 Python 環境，在終端機執行以下指令。

```sh
git clone https://github.com/CasualBrave/ML_BIRD.git
cd ML_BIRD
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py sample
```

`check` 離線檢查固定資料、分組和分類層。`sample` 從 iNaturalist 抓一張大冠鷲和兩張提供背景的照片，從官方來源抓兩個模型，再用 CPU 跑四種畫面。它會逐張核對像素，印出兩個模型的答案，並寫入資料目錄的 `sample.json`。[這張大冠鷲在第一版的答案](reference/sample.json)

## 重跑正式實驗

```sh
python reproduce.py run
```

這個指令會下載清單內的照片、核對原始位元、用固定遮罩製作換景圖、擷取特徵、訓練分類層，最後計算 13 種畫面的成績。下載途中可重跑，程式會沿用已核對的照片。來源若已下架或變更，會指出照片編號和網址，讓重現者知道缺了哪一筆。資料建議預留 20 GB，Python 環境另計。

| 想做的事 | 指令或位置 |
| --- | --- |
| 只準備全套正式輸入 | `python reproduce.py prepare` |
| 用 CPU 跑全部階段 | `python reproduce.py run --cpu` |
| 用第一版已訓練的 30 個分類層重新評估 | `python reproduce.py run --use-v1-heads` |
| 手上已有第一版的 SQLite 影像庫 | `python reproduce.py run --from-shards "F:/data/taiwan_bird_backgrounds/formal"` |
| 查本次進度、提交版本和設定雜湊 | 資料目錄的 `run/status.json` |
| 查逐組指標、預測和訓練輪數 | `run/results/metrics.csv`、`run/results/*_predictions.npz`、`run/heads/` |

Windows 上若已有 `F:\data`，預設寫到 `F:\data\ML_BIRD`。其他環境預設寫到使用者家目錄下的 `data/ML_BIRD`。可用環境變數 `ML_BIRD_DATA` 指定位置。要保留不同設定的結果，請各用一個資料目錄。預設有 CUDA 時使用 GPU 擷取特徵，GPU 記憶體上限為 30%，可用空間不足時轉 CPU。第一版的 GPU 與套件版本見[環境紀錄](config/reference_environment.json)。不同裝置的浮點運算可能讓少數接近分界的預測不同。

## 模型怎麼跑

| 階段 | 第一版設定 |
| --- | --- |
| 選資料、去背 | 台灣 iNaturalist 研究級觀察。YOLO11s-seg 找鳥，另一張照片和 Mask R-CNN 補回部分樣本。固定清單保留照片網址、署名、授權、SHA-256、鳥種與分組 |
| 切分與換景 | 以觀察者和署名分組。訓練 31,317、校正 7,725、驗證 5,077、測試 7,557。影像全幅縮放為 256 × 256，模型共用遮罩、配對與 AI 圖集 |
| 擷取特徵 | 凍結 ImageNet V1 ResNet-50，取全域平均後的 2,048 維。凍結 Meta EUPE ViT-Tiny/16，取 CLS 的 192 維。兩者各接一個 20 類線性分類層 |
| 訓練與選模 | 原圖 ERM、混合背景 ERM、Group DRO、DFR、ShortcutProbe。每種方法跑三個固定種子，各 15 個 epoch。依 60 組驗證正確率的平均值與最低值選模，再評分 |

輸入、模型版本、權重雜湊、學習率與各方法參數在[實驗設定](config/experiment.json)。種子、分組和主要指標在[實驗規則](config/protocol.json)。實作可從[擷取特徵](experiment/features.py)、[訓練](experiment/train.py)和[評估](experiment/evaluate.py)往下看。

## 資料與交接

首次執行從 iNaturalist Open Data 讀取公開影像，依每張照片原有的 CC0、CC BY 或 CC BY-NC 授權及署名使用。`frozen/` 保存重現會用到的來源清單、配對、遮罩、AI 九宮格及分類層權重。ResNet、EUPE 的預訓練權重從各自官方來源下載並驗證。第一版報告、圖表和早期提案放在[歷史資料夾](history/v1)。[照片來源](https://registry.opendata.aws/inaturalist-open-data/) · [EUPE 原作者程式與授權](https://github.com/facebookresearch/EUPE)

要接一項實驗，在 [Issues](https://github.com/CasualBrave/ML_BIRD/issues) 看目前誰在做什麼。用實驗範本記下負責人、要改哪個設定和目前進度。完成後在同一則 Issue 貼上 commit、主要數字和下一步，隊友可以直接接著討論。
