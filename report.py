"""Render a standalone research summary from recorded predictions."""

import base64
import json
import sys
from pathlib import Path
from html import escape
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
b = root / "bodmas"
v = root / "malimg"


def summary(folder):
    return json.loads((folder / "metrics.json").read_text())


def table(headers, rows):
    def cells(row, tag):
        return (
            "<tr>" + "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in row) + "</tr>"
        )

    return (
        "<table>"
        + cells(headers, "th")
        + "".join(cells(row, "td") for row in rows)
        + "</table>"
    )


a = summary(b / "random")
t = summary(b / "time")
settings = [json.loads((folder / "config.json").read_text()) for folder in (b, v)]
monthly = pd.read_csv(b / "time/monthly.csv")
if monthly.macro_f1.isna().any() or any(m["macro_f1"] is None for m in (a, t)):
    raise ValueError("Report requires known test families and a non-empty fixed cohort")
rows = []
for title, m in [("隨機", a), ("時間", t)]:
    rows.append(
        [
            title,
            m["known"],
            f"{m['accuracy']:.2%}",
            f"{m['macro_f1']:.4f}",
            f"{m['unseen_share']:.2%}",
            f"{m['all_accuracy']:.2%}",
        ]
    )
overall = table(
    ["切分", "已知樣本", "已知準確率", "已知 macro-F1", "未見占比", "全部準確率"], rows
)
bars = ""
for row in monthly.itertuples():
    bars += f'<div class="bar"><span>{row.month}</span><div><i style="width:{row.macro_f1*100}%"></i></div><strong>{row.macro_f1:.4f}</strong></div>'
counts = table(
    ["月份", "全部樣本", "未見樣本", "未見占比", "固定群組樣本"],
    [
        [m.month, m.total, m.unseen, f"{m.unseen_share:.2%}", m.fixed_samples]
        for m in monthly.itertuples()
    ],
)
models = {
    "cnn_ce": "自建 CNN",
    "resnet_ce": "ResNet-18 隨機",
    "imagenet_ce": "ResNet-18 預訓練",
}
val = pd.read_csv(v / "validation.csv", index_col=0).val_macro_f1
rows = []
for key, title in models.items():
    m = summary(v / key)
    rows.append(
        [title, f"{val[key]:.4f}", f"{m['accuracy']:.2%}", f"{m['macro_f1']:.4f}"]
    )
arch = table(["模型", "驗證 macro-F1", "測試準確率", "測試 macro-F1"], rows)
key = val.idxmax()
p = pd.read_csv(v / key / "predictions.csv")
bad = p[~p.correct]
errors = table(
    ["實際家族", "誤判為", "筆數"],
    [
        [x, y, n]
        for (x, y), n in bad.groupby(["family", "prediction"])
        .size()
        .nlargest(4)
        .items()
    ],
)
figs = ""
for i, r in bad.head(3).iterrows():
    img = base64.b64encode((v / key / f"error_row_{i}.png").read_bytes()).decode()
    figs += f'<figure><img src="data:image/png;base64,{img}"><figcaption>{escape(r.family)} → {escape(r.prediction)}<br>{r.width} × {r.height} px</figcaption></figure>'
group = pd.qcut(p.width * p.height, 4, duplicates="drop")
sizes = table(
    ["原始像素數區間", "樣本數", "誤判率"],
    [
        [str(k), len(g), f"{1-g.correct.mean():.2%}"]
        for k, g in p.groupby(group, observed=True)
    ],
)
d = pd.read_csv(v / "splits.csv")
fixed = monthly.fixed_families.iloc[0]
diff = monthly.macro_f1.iloc[-1] - monthly.macro_f1.iloc[0]
html = f"""<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MalChronos｜惡意程式家族分類｜研究結果</title>
<style>
body{{margin:auto;max-width:890px;padding:5vw;color:#183347;font:16px/1.7 system-ui;background:#fafbf9}}
h1,h2{{line-height:1.35}}h2{{border-top:2px solid #15796f;padding-top:20px;margin-top:42px}}
small,strong{{color:#137469;font-weight:bold}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:clamp(11px,1.7vw,15px)}}th,td{{padding:9px 4px;text-align:right;border-bottom:1px solid #cedbdf}}th{{background:#e3efed}}th:first-child,td:first-child{{text-align:left}}
.bar{{display:grid;grid-template-columns:80px auto 65px;gap:10px;align-items:center;margin:10px 0}}.bar div{{background:#e1eae9}}i{{display:block;height:16px;background:#14786f}}section{{display:flex;flex-wrap:wrap;gap:14px}}figure{{margin:0;flex:1;min-width:195px}}img{{width:100%}}figcaption{{font-size:14px}}p{{max-width:48em}}tr,figure{{break-inside:avoid}}
</style><small>MalChronos　／　實驗紀錄　·　BODMAS seed {int(settings[0]["seed"])} · Malimg seed {int(settings[1]["seed"])}</small>
<h1>基於深度學習之惡意程式家族分類與跨時間泛化能力研究</h1>
<p lang="en">Deep Learning for Malware Family Classification and Temporal Generalization</p>
<h2>01　同一批已知家族的辨識表現如何變化？</h2>
<p>固定 {fixed} 個每月都有至少 10 筆樣本的訓練期已知家族。首月至末月 macro-F1 變化為 {diff:+.4f}。逐月分數僅涵蓋這些家族，不能代表全部家族。</p>
<strong>固定群組 macro-F1　／　0 至 1</strong>{bars}{counts}
<h3>BODMAS 切分比較</h3>{overall}
<p>已知家族 macro-F1 差值（隨機減時間）為  {a['macro_f1']-t['macro_f1']:.4f}。兩組測試集的家族組成不同，不能將差距全歸因於時間。未見占比以樣本計算。全部準確率將未見家族計為錯誤。</p>
<p>兩組使用相同 MLP，以驗證 macro-F1 選擇權重。時間組固定模型後逐月測試，沒有依測試結果更新。本次追蹤 {len(monthly)} 個月，僅一次切分，無法判定長期趨勢或重訓週期。</p>
<h2>02　Malimg 架構與預訓練比較</h2>
<p>縮放去重後共 {len(d):,} 張，測試 {len(p):,} 張，涵蓋 {p.family.nunique()} 個家族。只出現在訓練集的家族為 {escape('、'.join(sorted(set(d.family)-set(p.family))))}。三個模型使用相同切分，各訓練 {int(settings[1]["epochs"])} 輪。</p>{arch}
<h3>驗證分數最高的模型　·　{models[key]}</h3>
<p>共誤判 {len(bad)} 張。以下列出最常見的誤判方向與原始影像大小分組。尺寸和家族分布可能相關，這項比較無法單獨確認尺寸造成的影響。</p>{errors}<br>{sizes}
<h3>Grad-CAM 誤判樣本</h3><p>依測試順序列出前三例。左為模型輸入，右為預測類別的熱區。紅色表示較高的正向貢獻，不能據此推定程式行為。</p><section>{figs}</section>
<h2>03　BIG 2015 尚待正式資料</h2><p>交叉熵、加權交叉熵、Focal Loss 與過採樣已使用合成資料驗證。尚無正式少數家族結果，無法判定哪種方法較佳。</p></html>"""
(root / "report.html").write_text(html, encoding="utf-8")
