from pathlib import Path
import csv,json,re,html,zipfile
root=(Path(__file__).resolve().parents[1] / 'course')
lesson=json.loads((root/"content/lessons/caffe-training-and-deployment-2015.json").read_text(encoding="utf8"))
sections={s["id"]:s for s in lesson["sections"]}
def cells(markup):
    return [[html.unescape(re.sub(r"<[^>]+>","",cell)).strip() for cell in re.findall(r"<td\b[^>]*>([\s\S]*?)</td>",row,re.I)]
            for row in re.findall(r"<tr\b[^>]*>([\s\S]*?)</tr>",markup,re.I)]
folder=root/"downloads/caffe-reference-check";folder.mkdir(exist_ok=True)
update_html=sections["compact-first-update-all-parameters"]["html"].split("<details",1)[1]
rows=[row for row in cells(update_html) if len(row)==6 and re.fullmatch(r"(?:conv|ip)\d\.\d",row[0])]
assert len(rows)==5370
with (folder/"first-update.csv").open("w",encoding="utf8",newline="") as f:
    writer=csv.writer(f);writer.writerow(["blob","coordinate","before","raw_gradient","actual_update","after"]);writer.writerows(rows)
raw=sections["filler-actual-six-hundred-values"]["html"].split("<details",1)[1]
groups=re.findall(r"<h4>([^<]+)</h4>([\s\S]*?)(?=<h4>|</details>)",raw)
out=[]
for name,markup in groups:
    matrix=[row for row in cells(markup) if len(row)==21]
    assert len(matrix)==30,(name,len(matrix))
    out.extend([name,row[0],col,value] for row in matrix for col,value in enumerate(row[1:]))
assert len(groups)==7 and len(out)==4200
with (folder/"fillers.csv").open("w",encoding="utf8",newline="") as f:
    writer=csv.writer(f);writer.writerow(["filler","row","column","value"]);writer.writerows(out)
readme="""# Caffe 參考單元核對包

Python 3.10 或以上，全部使用標準庫。解壓後在此資料夾執行。

## 首步更新（25 分鐘）

1. 依講義的 compact Solver 與 network 設定，手算三列的 L2 項、扣除量與更新後值（5+8 分鐘）。
2. 跑 python caffe-reference-check.py，檢查 5370 列與零資料梯度但仍變動的座標（8 分鐘）。
3. 分別跑 --without-weight-decay、--bias-lr 1，記錄受影響的 blob 與第一個反例（4 分鐘）。

compact 設定：SGD，第一步 t=0，base_lr=.01，momentum=.9，初始 history=0，weight_decay=.0005，所有 blob decay_mult=1。weight lr_mult=1、bias lr_mult=2。bias 首值為0，因此第一步 bias 的 L2 項為0。

first-update.csv 的5370列逐值轉自原講義完整表，對應保存的 compact/updates.npz。原始計算為float32，表格小數經四捨五入。核對容許扣除量絕對誤差1e-8、參數值1e-7。

## 初始化（20 分鐘）

1. 由fan_in=20、fan_out=30推導Xavier和MSRA的理論方差（4分鐘）。
2. 跑 python caffe-reference-check.py --fillers，以每組600值計算平均與母體方差（8分鐘）。
3. 比較Xavier FAN_IN/FAN_OUT的方差比與均勻邊界，說明樣本平均偏離0的來源（4分鐘）。
4. 記下七組理論值、觀測值與你的解釋（4分鐘）。

fillers.csv 包含seed=771的七組30×20原始初值，共4200格。

## 原始資料

- assets/labs/caffe_fall_2015/training/compact/solver.prototxt
- assets/labs/caffe_fall_2015/training/compact/network.prototxt
- assets/labs/caffe_fall_2015/training/compact/updates.npz
- content/lessons/caffe-training-and-deployment-2015.json
"""
(folder/"README.md").write_text(readme,encoding="utf8")
with zipfile.ZipFile(root/"downloads/caffe-reference-check.zip","w",zipfile.ZIP_DEFLATED) as archive:
    for file in sorted(folder.iterdir()):
        if file.suffix in {".py",".csv",".md"}:archive.write(file,file.name)
print(json.dumps({"update_rows":len(rows),"filler_values":len(out),"bundle":"downloads/caffe-reference-check.zip"}),flush=True)
