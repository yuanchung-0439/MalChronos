# MalChronos

[![Tests](https://github.com/yuanchung-0439/MalChronos/actions/workflows/tests.yml/badge.svg)](https://github.com/yuanchung-0439/MalChronos/actions/workflows/tests.yml) · Python 3.11 · PyTorch · 研究原型

**基於深度學習之惡意程式家族分類與跨時間泛化能力研究**

*Deep Learning for Malware Family Classification and Temporal Generalization*

**惡意程式家族分類模型，到了下個月還認得同一批家族嗎？**

MalChronos 是以 PyTorch 實作的研究作品。它用兩種資料切分檢查模型表現，再固定模型和家族名單，逐月追蹤分類結果。

**主要發現**　用相同測試樣本比較，三次實驗都是時間切分的分數較低。追蹤同一批家族時，三個月份內沒有持續下降的現象。

[研究審查與限制](docs/review.md) · [三種子結果](docs/robustness.json) · [評估稽核程式](audit.py)

[貢獻與提交規範](CONTRIBUTING.md)

## 比較同一批測試樣本，差距還在嗎？

下表為 BODMAS 三個種子（42、43、44）的 macro-F1 平均值 ± 樣本標準差。每列的測試範圍不同，應在同一列內比較。

| 評估範圍 | 隨機切分 | 時間切分 |
| --- | ---: | ---: |
| 各自已知家族 | 0.6053 ± 0.0078 | 0.4205 ± 0.0020 |
| 132 個共同家族 | 0.7033 ± 0.0081 | 0.4924 ± 0.0033 |
| 各種子內相同測試樣本 | 0.7068 ± 0.0241 | 0.5254 ± 0.0141 |

時間組固定日期、改變模型初始化與批次順序。隨機組還會重新切分。三次使用同一批來源資料，這些標準差只能描述種子間波動。

## 種子 42 的切分與逐月結果

![BODMAS 已知家族隨機與時間切分的 macro-F1，以及 25 個固定家族的逐月分數](docs/overview.svg)

[實驗設計與重現](docs/methods.md) · [指標原始數值](docs/summary.json) · [訓練與評估](study.py) · [影像與 Grad-CAM](vision.py)

BODMAS 去重後共 57,288 筆具名樣本。兩組測試集各有 13,393 筆，分類器只學習各自訓練集出現的家族。

| 切分 | 已知家族準確率 | 已知家族 macro-F1 | 未見家族樣本占比 |
| --- | ---: | ---: | ---: |
| 隨機 | 86.41% | 0.6139 | 0.49% |
| 依時間 | 75.45% | 0.4182 | 2.25% |

依時間切分時，macro-F1 低了 **0.1957**。兩組的家族組成也不同，這個差距無法單獨證明模型隨時間退化。

為了讓月份之間更容易比較，我們只追蹤每個測試月都有至少 10 筆樣本的 25 個已知家族。2020 年 7、8、9 月的 macro-F1 依序為 **0.6995、0.7685、0.7405**。這三個月先升後降，尚無法推論長期趨勢。

## 影像模型實驗

Malimg 的 9,339 張影像縮放至 64×64 並去重後剩 7,980 張。Autorun.K 和 Yuner.A 各只剩一個不同的輸入，僅納入訓練。測試集涵蓋 23 個家族、1,197 張影像。

| 相同切分，各訓練 3 輪 | 測試準確率 | Macro-F1 |
| --- | ---: | ---: |
| CNN | 71.85% | 0.4789 |
| ResNet-18 隨機初始化 | 98.33% | 0.9593 |
| ResNet-18 ImageNet 微調 | 98.66% | 0.9708 |

預訓練模型共誤判 16 張，其中 5 張把 C2LOP.gen!g 分為 C2LOP.P。重現實驗後可在本機報告中查看 Grad-CAM 圖和尺寸分組。這項比較只反映單次種子與三輪訓練的結果。

**BIG 2015 尚待正式資料。** 已用合成資料測試交叉熵、加權交叉熵、Focal Loss 與過採樣。尚無正式少數家族成效可供比較。

## 從乾淨環境開始

只需 Python 3.11 即可從摘要重建上方圖表，無需訓練或取得資料集。

```sh
git clone https://github.com/yuanchung-0439/MalChronos.git
cd MalChronos
python3 overview.py
```

執行離線測試與合成資料示範，首次執行影像訓練會下載 ImageNet 權重。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
export TORCH_HOME="$PWD"
# 若已有 data/synthetic，略過產生資料這一步
python fixture.py
python study.py big data/synthetic runs/synthetic --size 64 --epochs 1 --batch 32
```

完整研究請見[資料來源、重現指令與評估定義](docs/methods.md)。儲存庫只收錄程式、測試和彙總數據。原始資料、權重與逐筆預測留在本機。實驗僅處理預先提取的特徵、灰階影像或去檔頭的位元組文字，不執行樣本。
