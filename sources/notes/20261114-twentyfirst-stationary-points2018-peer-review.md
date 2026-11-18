# Stationary Points 2018 — full peer review

Status: **passed**  
Reviewer: /root/resume_transfer_peer_rl18  
Completed: 2026-11-15T08:09:07.098920+00:00

## 完整閱讀與圖像核對

已完整讀完 72 節、48 題開放題與 24 題互動題、167 段全片 ASR、43 格 Notebook 與 22 格程式及文字輸出。官方 Optimization 與 HW1-2 的 PDF／PPT、線性代數講義及原書共 284 頁，另有 18 頁講者備註；Rong Ge 文章及 SciPy 官方說明也已全文核對。

逐張看完 74 張正文圖（51 原片、7 官方／TA、16 實算）、16 張 Notebook 輸出、10 張原始來源圖。原片動畫尚未揭露的二階式、圖上的箭頭與兩個誤植 Hessian，均已依實際畫面修正圖說與替代文字。

## 獨立數值

- 5,962 組檢查、7,671,193 個數值通過。
- 100 組模型、70,000 次 Adam 更新、400,000 次梯度殘差評估、1,600 個 Hessian 快照與 100 個最終 Hessian 全核對。
- 1,228,800 個隨機擾動與 5,005 個負特徵向量探測點皆重算。
- Notebook 保存的 100 組重跑結果：1,800 個陣列、10,154,100 個數值與原結果完全一致。
- 另獨立核對二次函數 Newton／GD、Taylor、退化駐點、monkey saddle、雙井、兩種比例、梯度範數反例及 PCA。

65 組達到梯度範數 10⁻⁶。5 個負曲率候選約為 1.66×10⁻⁶ 至 1.76×10⁻⁶，並保留在門檻外的分類。全部求解器都因 4,000 次評估上限停止；結果及正文保留這個實際原因。seed 43 沿負特徵向量的小範圍下降約 3.48×10⁻¹⁰，與所有隨機方向上升的結果一起呈現。

## 修訂與排版

修了 9 張資產的圖說或替代文字；恢復實驗段落的數學分隔符、tau 與範圍兩端的指數，並同步題解、獨立題庫與分段稿。實驗和 Notebook 數值保留。更新後 **449 條 KaTeX，0 error、0 warning**；所有分段稿與主稿一致，本地連結與圖片均可找到。

## 完整紀錄

- 20261114-twentyfirst-stationary-points2018-peer-reading.json
- 20261114-twentyfirst-stationary-points2018-peer-numerical.json
- 20261114-twentyfirst-stationary-points2018-peer-notebook-replay.json
- 20261114-twentyfirst-stationary-points2018-peer-native-review.json
- 20261114-twentyfirst-stationary-points2018-peer-qa.json
- 20261114-twentyfirst-stationary-points2018-peer-review.json

後續由 root 接入網站與進行共用 UI 檢查。
