# Advanced Tips 2017 QA：機制實算包

這個包直接重算講義中的向量與分布，所有輸入數字都在 mechanisms.py 裡。
包含 15 個已執行 code cells 的 notebook、十張計算圖、完整 JSON 結果與 SQuAD 1.1 官方 scorer。

## 執行

在本目錄開啟終端機，安裝 requirements.txt 的套件：

    python -m pip install -r requirements.txt

重建十張圖與 examples.json：

    python experiments/advancedtips-qa-2017/mechanisms.py

開啟 notebook：

    jupyter notebook notebooks/20261121-advancedtips-qa-2017.ipynb

## 檔案

- experiments/advancedtips-qa-2017/mechanisms.py：所有算例與繪圖
- experiments/advancedtips-qa-2017/results/examples.json：保存的完整數值
- notebooks/20261121-advancedtips-qa-2017.ipynb：逐步說明、運算與輸出
- sources/code/advancedtips2017-qa/evaluate-v1.1.py：BiDAF 作者倉庫保存的官方 scorer
- assets/figures/advancedtips-qa-2017：十張講義用圖

## 算例與來源

BiDAF（2017 v5）：https://arxiv.org/pdf/1611.01603v5
DCN（2017 v3）：https://arxiv.org/pdf/1611.01604v3
R-Net（2017）：https://aclanthology.org/P17-1018/
S-Net（2017 v4）：https://arxiv.org/pdf/1706.04815v4
AoA（2017）：https://aclanthology.org/P17-1055/
RMR（2017 v3）：https://arxiv.org/pdf/1705.02798v3
DCN+（2017 v2）：https://arxiv.org/pdf/1711.00106v2
ReasoNet（2017 v3）：https://arxiv.org/pdf/1609.05284v3
FusionNet（2017 v1）：https://arxiv.org/pdf/1711.07341v1
EntNet（2017 v3）：https://arxiv.org/pdf/1612.03969v3
QRN（2017 v6）：https://arxiv.org/pdf/1606.04582v6
SQuAD 1.1 scorer：https://github.com/allenai/bi-att-flow/blob/master/squad/evaluate-v1.1.py

算例輸入是為了解釋機制而指定的向量、分數與候選答案。這個包的輸出包括注意力、
有效 span、詞機率、梯度、記憶更新與停止分布。原論文的 benchmark 結果與設定另見講義。
