# 2025 生成策略四篇：交叉覆核範圍

日期：2026-11-10
本紀錄由 learning_methods 依 root 與 math_lessons 的交叉覆核回報整理。

## Root 全文覆核

- visual-tokenization：17 節、8 題全文，受審草稿 SHA 5d6fe4411915accec8abf7de08f76104ee6278894345a5c9def5963a35176620。通過。
- autoregressive-image-generation：18 節、8 題全文，受審草稿 SHA fffec9615b59b9b40fe058a2c8af63ed8ede17370fbd4775022ce579a2291617。通過。
- flow-matching：19 節、10 題全文，受審草稿 SHA ae9deaa8b478191a551b8f94974661593ea3373ae9d9e56ac789bbd55c7a881d。Heun 說明已改為先由 k1 試走，再用 k1、k2 的平均修正位移；公式與數值未變。
- continuous-token-generation：17 節、8 題全文，受審草稿 SHA bd208854580bb334725894e9910982d1677a530eed307d2029e9cc05b0ae71f6。改正 conditional-mean 圖說左右順序與站內深連結 ?section=video-cascade；推導與數值未變。
- Root 另獨立讀原論文：TiTok §3.3、Fluid 表示與評估、VAR Algorithm 1/2、MAR 的隨機外層 64 輪、NextStep 的模型尺寸／space-to-depth、FlowAR 尺度內 attention。

## 圖像覆核

Root 全尺寸查看 4 張實驗圖，核對座標、曲線、圖例與數值；conditional-mean 確認為左 loss 曲線、右雙峰機率。原片圖抽查 2444、3050、3854、4319、4578、6416、6520、7052、7263 秒，皆通過。

learning_methods 逐張原尺寸查看全部 70 張候選，採用 47 張不同原幀。完整選圖與圖說理由在 sources/notes/generation2025-frame-review-20261110.json。

## Math 獨立數值覆核

sources/notes/math-cross-generation-flow-numerics-20261110.md（SHA d97090a6d28bca93147f280e2db49189139a99e93d8986469a0ee46a32a5f3b6）。

範圍：generation_strategy_examples.py 全部 311 行與 721 行結果，flow_matching_workshop.py 全部 283 行與 512 行結果；官方 Flow cells 2/4/10/13；既有 Euler lab 22–39 行。32+22 檢查、VQ/STE、六種 AR 順序、head 梯度、混合高斯 posterior、CFM 不可消去 MSE、全部 Euler 步數通過。有限 heldout 的交叉項已明寫，不以三個樣本 MSE 作精確等號。

## 最終正式稿

- content/lessons/visual-tokenization.json：SHA 4d217e8af8a86a9902e216ad4a44c8b8a783b3853130980715c7776d359120ac；58 個公式實際 KaTeX 渲染、14 圖，0 errors，0 draft dependencies。
- content/lessons/autoregressive-image-generation.json：SHA ed9c4d18ee9f6fb36a6ad5a528b0ce144acdecfdab148e098a40fcd4cccdb9b9；50 個公式實際 KaTeX 渲染、12 圖，0 errors，0 draft dependencies。
- content/lessons/flow-matching.json：SHA 5be0dd1ee3ab95d07c275e685ccf2f1c91d5671ff63e6cf285728b47a6eaf015；104 個公式實際 KaTeX 渲染、12 圖，0 errors，0 draft dependencies。
- content/lessons/continuous-token-generation.json：SHA 190469fc6b267acb2a4d51cabf4a0248651ae8f3dbba83c5f98d18ef5352d9ad；66 個公式實際 KaTeX 渲染、13 圖，0 errors，0 draft dependencies。

正式檔較受審稿另將 status 改為 ready；原 Flow 五個 anchors 及 data-lab 保留。
