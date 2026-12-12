# MalChronos

基於深度學習之惡意程式家族分類與跨時間泛化能力研究

我想知道，用舊資料訓練的模型，隔幾個月還能認出哪些惡意程式家族。用 BODMAS 做第一次實驗時，隨機切分的 macro-F1 比依時間切分高了 0.1957。但兩邊的測試集分別有 299 和 162 個已知家族，直接比較很難解釋差距。

## BODMAS

我用 57,288 筆去重後的特徵向量訓練 MLP。時間組用 2019 年 8 月到 2020 年 4 月的資料訓練，5、6 月驗證，7 到 9 月測試。隨機組打亂月份，維持相同的訓練、驗證和測試筆數。

| 種子 42 | 已知家族準確率 | Macro-F1 | 未見家族樣本占比 |
| --- | ---: | ---: | ---: |
| 隨機切分 | 86.41% | 0.6139 | 0.49% |
| 時間切分 | 75.45% | 0.4182 | 2.25% |

接著我固定家族名單，再把比較範圍縮到兩個模型都沒用來訓練或驗證的同一批樣本。以下是種子 42、43、44 的 macro-F1 平均值與樣本標準差。

| 測試範圍 | 隨機切分 | 時間切分 |
| --- | ---: | ---: |
| 各自已知家族 | 0.6053 ± 0.0078 | 0.4205 ± 0.0020 |
| 132 個共同家族 | 0.7033 ± 0.0081 | 0.4924 ± 0.0033 |
| 每個種子下兩組測試集的共同樣本 | 0.7068 ± 0.0241 | 0.5254 ± 0.0141 |

比較相同樣本後，差距仍在。隨機組訓練時能看到較晚月份的資料，所以這個差距還不能用來估計模型每月退化多少。

![種子 42 的切分比較與固定家族逐月 macro-F1](docs/overview.svg)

固定模型後，我只追蹤每個測試月都有至少 10 筆樣本的 25 個已知家族。三次實驗都是 8 月最高，9 月回落。這三個月看不出持續下降的趨勢，也沒有涵蓋較少出現的家族。

[逐月分數](docs/summary.json) · [三次實驗數據](docs/robustness.json) · [重算指標](audit.py)

## Malimg

另一組實驗用灰階影像比較 CNN 和 ResNet-18。9,339 張影像縮放至 64×64 後，去掉相同的像素輸入，剩下 7,980 張。Autorun.K 和 Yuner.A 各只剩一張，放在訓練集。測試集共有 23 個家族、1,197 張影像。

| 模型 | 測試準確率 | Macro-F1 |
| --- | ---: | ---: |
| CNN | 71.85% | 0.4789 |
| ResNet-18 隨機初始化 | 98.33% | 0.9593 |
| ResNet-18 ImageNet 微調 | 98.66% | 0.9708 |

兩個 ResNet 只差 4 張。這次各跑了 3 輪，還無法判斷預訓練的優勢是否穩定。微調模型判錯的 16 張裡，有 5 張把 C2LOP.gen!g 判成 C2LOP.P。

## 重跑實驗

Python 3.11，PyTorch。資料和權重放在本機。每次訓練用新的輸出目錄。

- [BODMAS](https://whyisyoung.github.io/BODMAS/) 的 `bodmas.npz` 和 `bodmas_metadata.csv` 放在 `data/`。
- [Malimg](https://huggingface.co/datasets/yanjunxi/Malimg/tree/861a71003c316e83e79a656eff8541f2992b5884) 的 `train.zip`、`val.zip`、`test.zip` 放在 `data/malimg/`，不用解壓縮。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v

export TORCH_HOME="$PWD"
python study.py bodmas data runs/bodmas
python study.py malimg data/malimg runs/malimg --size 64 --epochs 3 --batch 64
python report.py runs
```

首次微調會下載 ImageNet 權重。`runs/report.html` 包含逐月指標、混淆家族和 Grad-CAM。只想重畫 README 上的圖，執行 `python3 overview.py` 即可，不需要資料集。

<details>
<summary>實驗參數與三個種子的重跑指令</summary>

**BODMAS**　排除良性與 unknown，按 UTC 排序，相同特徵保留最早一筆。用訓練集估計標準化參數，截斷至 ±10。MLP 為 2381 → 256 → 128 → 家族數，使用 ReLU、dropout 0.3、AdamW、交叉熵。學習率 0.001，batch 256，訓練 15 輪，依驗證集已知家族 macro-F1 選權重。

已知家族以各自訓練集為準。共同家族取六組評估的交集。共同樣本則在每個種子內，取兩組測試集都出現、且兩組訓練都見過該家族的樣本。預測到群組外仍算錯。未見家族占比按樣本數計算，模型沒有未知家族拒判功能。

```sh
python study.py bodmas data runs/bodmas-43 --seed 43
python study.py bodmas data runs/bodmas-44 --seed 44
python audit.py runs/bodmas runs/bodmas-43 runs/bodmas-44 > runs/robustness.json
```

**Malimg**　合併三份影像，雙線性縮放後去重，再依家族分層切成約 70%、15%、15%。少於 7 筆的家族只進訓練集。灰階複製為三通道，用 ImageNet 均值和標準差正規化。AdamW 學習率 0.0003。完全去重後仍可能有近似變種跨集合。

**BIG 2015**　目前只用合成資料測試交叉熵、反頻率加權、Focal Loss 和過採樣，尚無正式結果。`fixture.py` 會建立 `data/synthetic/`，已有資料時略過第一行。

```sh
python fixture.py
python study.py big data/synthetic runs/synthetic --size 64 --epochs 1 --batch 32
```

</details>
