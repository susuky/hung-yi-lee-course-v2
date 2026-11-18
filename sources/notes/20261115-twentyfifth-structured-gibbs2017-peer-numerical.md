# Structured／Gibbs 2017：獨立數值互審

主實驗、有限狀態機制與 Notebook seed 73 三組模型均已通過。全部保存訓練輸出保持原值。

## 覆核範圍

- 9 組 fit、15 個選定估計；92,160 次樣本呈現、52,419 次非零參數更新。
- 6 條 perceptron 訓練軌跡逐步核對所有權重、特徵差、精確 argmax、score gap 和更新內積；3 條 Gibbs 訓練軌跡另依保存亂數重算 5 個 sweep 的每個座標，再核對全部 153,600 個 sweep 終點。
- 3 組條件似然模型共 960 個 batch 的完整 512-state softmax、NLL、期望特徵、梯度與 SGD 更新。
- 所有 epoch 的 train／dev 六種指標與選模順序；15 個選定估計的 train／dev／test 全部候選分數、機率、MAP、像素 marginal、log partition。
- 16-state 的 4 個單座標 kernel、5 種轉移 kernel、穩態與 detailed balance；Metropolis 接受樣本偏差、半耦合目標、3 起點共 300,000 個鏈狀態、4 種尖銳程度的完整 mixing curves。
- 51 步 perceptron 角度反例、三階 parity 特徵、完整 512×512 聯合分布與所有模型的母體風險、hard-constraint kernel。

## 數值結果

- 8,419 組、44,021,458 個值；未解決差異 0。
- 連續數值最大絕對差 4.44319026016e-11，最大按 1+|reference| 縮放差 2.22159513023e-11。
- 兩個未選中的 train checkpoint 有 10 筆數學平手：用平均權重的整數分子可證兩個候選分數完全相同；逐項加總產生 7.11e−15 或 1.42e−14 差距，原 NumPy 矩陣乘積保持同分。以獨立矩陣乘積重算後，3 個原指標全部完全相同。兩組實際都選 epoch 1，選模與測試結果未變。

## 執行與資料範圍

審查程式重新建立 512 個狀態、格邊、特徵與機率公式，未 import 作者模組，未重跑訓練，未改保存模型或正文。所有 likelihood batch 梯度與所有 perceptron 特徵差都有保存，已逐步覆核。Gibbs 原檔保存每個 sweep 的終點與逐座標亂數；審查重算了座標過程，與保存值直接比較的粒度為 sweep 終點。

- 獨立程式：.qa/20261115-twentyfifth-structured-gibbs2017-peer-independent.py
- 平手明細：sources/notes/20261115-twentyfifth-structured-gibbs2017-peer-tie-detail.json
- 完整數值紀錄：sources/notes/20261115-twentyfifth-structured-gibbs2017-peer-numerical.json

## Notebook 補核完成

41 格／20 個程式格已全文閱讀；3 個 seed 73 模型的全部 2,568 次非零更新、4,608 次樣本呈現、5 個選定估計及全 split 數值均核通。另完整重播 6,000 輪逐點 Gibbs、20,000 步 Metropolis 與 8,761 次接受紀錄，核對第三批 NLL 的 3 座標中央差分和 5 組母體期望。

Notebook 新增 1,080 組／6,987,238 值，最大差 1.7701116406e-09，出現在不同 log-partition 加總次序的中央差分。解析梯度與 SGD 更新均通過。

合計 **9,499 組／51,008,696 值，12 個模型、20 個選定估計、54,987 次非零更新，未解決差異 0**。Notebook 補核程式與明細為 .qa/20261115-twentyfifth-structured-gibbs2017-peer-notebook.py、sources/notes/20261115-twentyfifth-structured-gibbs2017-peer-notebook-numerical.json。
