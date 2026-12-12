# MalChronos 實驗設計與重現

本作品參考《結合深度學習於惡意程式家族分類之研究》研究計畫第 4–5 頁。切分月份、架構細節和訓練預算為本次實作選定。請從專案根目錄執行 [安裝步驟](../README.md)，再依下方來源自行準備資料。

| 檔案 | 放置位置 |
| --- | --- |
| BODMAS 特徵與中繼資料 | `data/bodmas.npz`、`data/bodmas_metadata.csv` |
| Malimg 三個影像壓縮檔 | `data/malimg/{train,val,test}.zip` |
| ResNet-18 權重 | 設定 TORCH_HOME 後首次訓練由 torchvision 下載 |

```sh
export TORCH_HOME="$PWD"
python study.py bodmas data runs/bodmas
python study.py malimg data/malimg runs/malimg --size 64 --epochs 3 --batch 64
shasum -a 256 -c SHA256SUMS
python report.py runs
```

runs/report.html 含逐月指標、誤判分析與 Grad-CAM，僅在本機產生。需要更新儲存庫內的摘要和圖表時執行 `python overview.py runs`，並核對首頁數字。新實驗請使用尚未存在的輸出目錄。種子 42，CPU 四執行緒，跨平台可能有浮點差異。

### 重跑三個種子與同樣本對照

上述 runs/bodmas 使用種子 42。沿用該結果，另外訓練兩次。

```sh
python study.py bodmas data runs/bodmas-43 --seed 43
python study.py bodmas data runs/bodmas-44 --seed 44
python audit.py runs/bodmas runs/bodmas-43 runs/bodmas-44 > runs/robustness.json
```

對照 [已發布的彙總](robustness.json) 與 [評估規則](review.md)。環境版本和程式 SHA-256 會寫入各實驗的 environment.json。本次 BODMAS 使用 Python 3.11.9、arm64 CPU、15 輪、batch 256、學習率 0.001。日期先轉 UTC 再排序。程式不覆寫既有實驗目錄。若測試月缺漏或固定群組為空，不能解讀逐月趨勢。

## RQ1｜時間穩定性

[BODMAS 官方資料](https://whyisyoung.github.io/BODMAS/) 採 bodmas.npz 和 bodmas_metadata.csv，依原始列序配對並核對 y。只取具名惡意樣本，排除 77,142 筆良性與 2 筆 unknown。按時間保留最早的相同特徵向量，去除 3 筆重複，剩 57,288 筆。不同家族若有相同輸入則整組排除。SHA 重複時中止並要求檢查來源。

2019-08 至 2020-04 訓練，2020-05 至 06 驗證，2020-07 至 09 測試。隨機對照打亂切分標記並維持相同筆數。兩組各以訓練資料估計標準化參數，截斷至 ±10，使用 2381 → 256 → 128 → 家族數的 MLP，ReLU 與 0.3 dropout、AdamW、交叉熵。每組只依已知家族驗證 macro-F1 留下最佳輪。

已知指該次訓練出現的家族。整體 accuracy 和 macro_f1 限已知樣本，平均範圍為測試中有真實樣本的已知家族。all_accuracy 將未見家族計為錯誤。逐月先限定真實家族在固定群組的樣本，預測到群組外仍算錯。固定群組須每個測試月至少 10 筆。monthly_families.csv 另列當月全部樣本下的指標，含未達門檻者，故精確率分母可能不同。未見家族占比以樣本數計，模型無拒判類別。

## RQ2｜影像比較

[Malimg 鏡像](https://huggingface.co/datasets/yanjunxi/Malimg/tree/861a71003c316e83e79a656eff8541f2992b5884) 採三個 ZIP 內的 PNG，以直接上層目錄為家族。也支援家族資料夾。合併來源分組，雙線性縮放至 64×64，對縮放後像素做 SHA-256 去重。再依家族分層約 70/15/15，少於 7 筆只進訓練。灰階複製三通道，採 ImageNet 均值和標準差。CNN 使用三組卷積、批次正規化、ReLU 和池化，通道數依序 16、32、64。兩個 ResNet-18 比較隨機初始化與 ImageNet 全網微調。所有架構皆為 AdamW，學習率 0.0003。短期比較只反映相同訓練預算。

## RQ3｜BIG 2015 待正式資料

[Kaggle 競賽](https://www.kaggle.com/competitions/malware-classification/data) 需有存取權的 trainLabels.csv（Id、Class）及對應 10,868 個已去檔頭的 Id.bytes，置於 data/big/，位元組文字可在子目錄。請勿放入執行檔。使用不同輸出目錄執行：

```sh
export TORCH_HOME="$PWD"
python study.py big data/big runs/big --size 64 --epochs 3 --batch 64
```

略過每列位址，?? 設為 0，一位元組一像素，每列 256 像素，末列補零；之後沿用 RQ2 前處理。先用交叉熵比較三架構，以驗證 macro-F1 選定架構，再固定初始化、切分和訓練預算，比較交叉熵、反頻率加權、Focal Loss（γ=2）與僅訓練集反頻率有放回抽樣。少數家族定義為訓練筆數不高於第 25 百分位者。比較各模型 minority.csv 的 precision、recall、correct、support。data/synthetic 由 fixture.py 產生 180 筆隨機圖樣，只驗證程式；移至空白工作目錄執行該腳本可重建。

## 稽核與限制

- splits.csv、removed.csv 對應保留與排除樣本。config.json、history.csv、best.pt 記錄參數、學習歷程及最佳權重與家族順序。scale.npz 是 MLP 的訓練集標準化參數。
- predictions.csv 每列是一筆預測，confusion.csv 列為真實、欄為預測。error_row_N.png 對應預測表從 0 起算的第 N 筆，左為縮放影像，右為預測類別 Grad-CAM。CNN 使用最後池化層，ResNet 使用 layer3。
- 去重只保證模型輸入不完全相同，近似樣本仍可能相關。可能的干擾包括原始尺寸、檔案大小、加殼、混淆與標籤雜訊。影像年代與特徵不同，兩資料集分開解讀。單一時間切點與三個測試月無法推論長期趨勢。
