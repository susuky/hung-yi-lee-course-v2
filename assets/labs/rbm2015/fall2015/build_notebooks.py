"""Write standard notebook JSON and the two parameter files."""
import json
from pathlib import Path
import notebook_tools as tools

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def markdown(cell_id, text):
    return {"cell_type": "markdown", "id": cell_id, "metadata": {},
            "source": text.strip().splitlines(keepends=True)}


def code(cell_id, text):
    return {"cell_type": "code", "id": cell_id, "metadata": {},
            "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def build(config):
    label = "預設版" if config["case"] == "default" else "改參數版"
    paths = 2 ** len(config["F02"]["words"])
    cells = [
        markdown("intro", f"""
# 2015 秋季 RBM：三個完整算例（{label}）

沒有標記的點，怎麼讓分界線轉個方向？只看到幾個字，要如何回頭推它們的主題？推薦系統缺了幾格資料，機率又要怎麼算？

這本 Notebook 把三個問題各算到底。F01 保留同一組六個點，F02 展開全部 **{paths} 條主題路徑**，F03 列出 **64 個聯合狀態、16 個可見狀態**，再逐組求缺值條件機率。三個算例中的數字是講義新增的教學例，概念接自 [2015 秋季原課 PDF](../sources/pdf/mlds2015-rbm-v2.pdf) 的半監督學習、潛在因素與 RBM。

每本都保留完整執行結果，直接往下讀即可。想改參數時再選 **Run All**；完整結果也會存成 JSON 與可以直接打開的 HTML。
"""),
        code("imports", """
from pathlib import Path
import sys
import json
from IPython.display import display, HTML, Markdown, Image

# 從專案根目錄或 notebooks 目錄開啟都可以。
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "assets/labs/rbm2015/fall2015_examples.py").is_file())
LAB = ROOT / "assets/labs/rbm2015/fall2015"
sys.path.insert(0, str(LAB))
import notebook_tools as nt
"""),
        markdown("parameter-guide", """
## 先看這次要算的參數

F01 的六點保持固定，方便前後比較同一個幾何問題。F02 的詞彙編號依序是 **0 = gene、1 = data、2 = other**；G、D 是兩個主題的代號。把分數寫成字串，例如 "2/5"，表格就會保留精確分數。

F03 的 W 有兩列、四欄：列對應兩個隱藏單元，欄對應四個可見單元。b 是隱藏偏置，c 是可見偏置。要試別組數字，直接改下一格，再執行整本。
"""),
        code("editable-parameters", "config = " + repr(config) + "\nprint(json.dumps(config, ensure_ascii=False, indent=2))"),
        code("calculate-and-save", """
result, plot_paths, OUTPUT = nt.write_case(config)
print("表格、圖與 JSON 已寫入：", OUTPUT.relative_to(ROOT))
"""),
        markdown("boundary-question", r"""
## F01｜六個點的預測都沒變，分界線為什麼會轉？

已知標記只有 cat = (−2, 0)、dog = (2, 0)。先用這兩點找最大間隔分界線，得到 x = 0。接著用這條線替 u1–u4 給假標記，再把六個點一起放進硬間隔 SVM。

採用分數 \(s=w^\mathsf T(x,y)+b\)，類別看正負；功能間隔是 \(\hat y s\)，幾何距離是 \(|s|/\|w\|\)。兩組參數為：

\[
w_{\rm first}=(1/2,0),\qquad w_{\rm after}=(1/2,1/2),\qquad b=0.
\]

逐點看下表。換線前後，每個點的預測類別都保持原樣；改變的是最近點到分界線的距離。
"""),
        code("boundary-all-tables", """
boundary_tables = nt.boundary_tables(result)
for html in boundary_tables[:3]:
    display(HTML(html))
"""),
        code("boundary-figure", """
display(Image(filename=str(plot_paths["F01"])))
"""),
        markdown("boundary-certificate", r"""
圖中的星號是已知標記，圓點是取得假標記的點。灰帶按**全部六點中的最近距離**畫：左圖只有 u2、u3 貼著灰帶邊界，右圖六點都貼著邊界。

原本只用兩個標記訓練時，訓練間隔是 2；把四個新點也拿來衡量，x = 0 離最近點只剩 1/4。重新訓練後，六點都滿足 \(\hat y(x+y)=2\)，所以距離都變成 \(\sqrt 2\)。

還可以從兩類凸包看出這條斜線已達最大間隔。正類凸包包含 (1,1)，負類凸包包含 (−1,−1)，兩點相距 \(2\sqrt 2\)；任何能隔開兩類的平行間隔帶寬度至多是這個距離。現在的兩條支撐線 x+y=±2 正好達到它。
"""),
        code("convex-hull-certificate", """
display(HTML(boundary_tables[3]))
"""),
        markdown("topic-model", r"""
## F02｜看見詞，回頭推每個位置的主題

這題固定主題比例 \(\theta\) 和各主題的詞彙分布 \(\beta\)。每個位置先抽主題 z，再依該主題抽詞 w：

\[
P(w_t,z_t=k)=\theta_k\beta_{k,w_t}.
\]

先把同一個詞的兩種主題加起來，得到 \(P(w_t)\)。下表保留每個加數，所以可以直接追到原始參數。
"""),
        code("topic-parameters", """
topic = result["F02_topics"]
topic_tables = nt.topic_tables(result)
display(Markdown("觀察到的詞序列：" + " → ".join(topic["observed_words"])))
display(HTML(topic_tables[0]))
display(HTML(topic_tables[1]))
"""),
        markdown("topic-enumeration", r"""
### 把整條路徑展開

一句有 T 個位置、每個位置兩種主題，共有 \(2^T\) 條路徑。固定 \(\theta,\beta\) 後，各位置獨立抽取，所以某條路徑的 joint 是逐詞因子的乘積：

\[
P(w,z)=\prod_{t=1}^{T}\theta_{z_t}\beta_{z_t,w_t}.
\]

把所有路徑的 joint 加起來就是 \(P(w)\)；再用每條 joint 除以 \(P(w)\)，得到看見這句話後的路徑後驗。表中列的是全部路徑，順序從全 G 到全 D。
"""),
        code("all-topic-paths", """
display(HTML(topic_tables[2]))
"""),
        code("first-topic-path-walkthrough", """
first = topic["paths"][0]
display(Markdown(
    "**拿第一條 " + "".join(first["topics"]) + " 實際代入：**\\n\\n"
    + "逐詞因子為 " + " × ".join(v["fraction"] for v in first["factors"])
    + "，相乘得到 joint = **" + first["joint"]["fraction"] + "**。\\n\\n"
    + "全部路徑加總為 **" + topic["likelihood"]["fraction"]
    + "**，因此這條路徑的 posterior = **" + first["posterior"]["fraction"] + "**。"
))
"""),
        code("topic-marginals-and-counts", """
for html in topic_tables[3:]:
    display(HTML(html))
"""),
        markdown("topic-reading", r"""
圖左顯示「詞序列和路徑一起發生」的機率，右圖顯示「已經看見這句話」後，各條路徑分到多少機率。右圖所有長條加起來是 1。

每個位置的主題後驗也可以單獨算：

\[
P(z_t=k\mid w_t)=
\frac{\theta_k\beta_{k,w_t}}{\sum_j\theta_j\beta_{j,w_t}}.
\]

把 G 在每個位置的後驗相加，就是這句話預期有幾個詞來自 G；D 也一樣。兩個預期詞數加起來等於句長，不必先硬選一條主題路徑。
"""),
        code("topic-figure", """
display(Image(filename=str(plot_paths["F02"])))
"""),
        markdown("rbm-definition", r"""
## F03｜只看到 x1=1，缺的三格怎麼處理？

模型有四個二元可見單元 x、兩個二元隱藏單元 h。先為每組狀態算分數：

\[
s(x,h)=c^\mathsf T x+b^\mathsf T h+h^\mathsf T W x.
\]

再把分數變成非負權重並正規化：

\[
P(x,h)=\frac{\exp s(x,h)}{Z},\qquad
Z=\sum_{x,h}\exp s(x,h).
\]

若用能量記號，這裡 \(E=-s\)。四個 x 有 16 種、兩個 h 有 4 種，以下直接列完 64 種。分數欄拆成可見偏置、隱藏偏置和交互作用三項，方便逐列代入。
"""),
        code("rbm-parameters-and-joint", """
rbm = result["F03_missing_rbm"]
rbm_tables = nt.rbm_tables(result)
display(HTML(rbm_tables[0]))
display(HTML(rbm_tables[1]))
"""),
        markdown("rbm-sum-hidden", r"""
### 先加掉 h，留下 16 個可見狀態

對同一個 x，把 h=00、01、10、11 的四個權重相加：

\[
F(x)=\sum_h\exp s(x,h),\qquad P(x)=F(x)/Z.
\]

例如 x=1100 的一列，會把上表中四個相同 x 的 exp(s) 一起加進來。下表直接保留四個加數；Z 則是 16 個 F(x) 的總和。
"""),
        code("all-visible-marginals", """
display(HTML(rbm_tables[2]))
display(HTML(rbm_tables[3]))
"""),
        markdown("rbm-partial", r"""
### 只知道 x1=1，就保留所有符合它的狀態

x2、x3、x4 都還沒觀察到，八種 1??? 都要保留。先把這八列 F(x) 加總，作為新的分母。要問 x2=1 的機率，就再把其中 11?? 的四列加起來：

\[
P(x_2=1\mid x_1=1)=
\frac{\sum_{x_3,x_4}F(1,1,x_3,x_4)}
{\sum_{x_2,x_3,x_4}F(1,x_2,x_3,x_4)}.
\]

原本每列共同的 Z 在分子分母抵消。下面先列八個狀態的條件機率，再按 x2=0、x2=1 分成兩組。
"""),
        code("all-partial-groups", """
display(HTML(rbm_tables[4]))
display(HTML(rbm_tables[5]))
"""),
        markdown("rbm-observation-comparison", r"""
### 多觀察兩個 0，問題會變成什麼？

若已知 x3=x4=0，分母剩下 F(1000)+F(1100)，分子只剩 F(1100)。下面把這個答案和「只知道 x1=1」的答案並列。實際資料若是缺值，就沿八列加總；實際量到 0，就把那兩個 0 放進條件。

最後固定 x=1100，比較 h=10 和 h=01 這兩種解釋。它們的機率比值等於權重比值，因為 Z 會抵消：

\[
\frac{P(1100,10)}{P(1100,01)}
=\exp\{s(1100,10)-s(1100,01)\}.
\]
"""),
        code("condition-and-hidden-comparison", """
for html in rbm_tables[6:]:
    display(HTML(html))
"""),
        code("rbm-figure", """
display(Image(filename=str(plot_paths["F03"])))
"""),
        markdown("rerun-guide", """
## 換一組參數，看哪一步跟著變

- 改 F02 的 words：句子變長，路徑數會按 2 的次方增加；每個位置的因子、路徑 joint、後驗與預期詞數都會重算。
- 改 F02 的 theta 或 beta：theta 的兩項加總為 1，beta 的每一列也加總為 1。觀察同一個詞的兩個主題貢獻如何改變。
- 改 F03 的 W、b、c：64 列分數會先改變，接著影響 Z、16 個可見機率及條件分組。可以先只改一個數字，沿同一列往下追。

完整數值在結果 JSON，表格和三張圖在 HTML。重新執行會更新目前 case 的輸出。要保留自己的一組結果，可以把參數格中的 case 改成新的簡短名稱。
"""),
        code("saved-artifacts", """
print("JSON：", OUTPUT / "results.json")
print("HTML：", OUTPUT / "tables-and-plots.html")
print("圖檔：", [p.name for p in plot_paths.values()])
"""),
        markdown("sources", """
## 接回講義

[2015 秋季原課 PDF](../sources/pdf/mlds2015-rbm-v2.pdf) ·
[RBM 講義](../index.html#/lesson/rbm-inference-learning-2015) ·
[深度信念網路與預訓練講義](../index.html#/lesson/deep-belief-pretraining-2015)

這三個算例的數值函式在 [fall2015_examples.py](../assets/labs/rbm2015/fall2015_examples.py)；表格與圖使用 [notebook_tools.py](../assets/labs/rbm2015/fall2015/notebook_tools.py)。F02 的路徑乘積與後驗以精確分數計算，F03 保留完整浮點結果，表格顯示 12 位有效數字。
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    suffix = "" if config["case"] == "default" else "-custom"
    path = ROOT / "notebooks" / f"20261123-rbm-fall-2015-examples{suffix}.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    (HERE / "inputs").mkdir(parents=True, exist_ok=True)
    for config in [tools.DEFAULT, tools.CUSTOM]:
        (HERE / "inputs" / (config["case"] + ".json")).write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(build(config))
