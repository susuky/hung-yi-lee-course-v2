# Attention 兩篇交叉覆核

日期：2026-11-10。覆核者：math_lessons。結論：兩篇正文、題目、數值程式與結果通過；語音長度公式已補完整視窗條件 N≥400，覆核後無未解決的數學問題。

## 全文範圍

- .qa/root-attention-basics-draft.json：20 節與 12 題完整閱讀。SHA256 a753b1f64b361bde26a979655f61e1f1553cc678b4488e4c98abc75e22a54e21。
- .qa/root-attention-applications-draft.json：12 節與 10 題完整閱讀。初稿 SHA256 893980d6f3b6a88b786eb6aabe0fe41a595fbf10b4dbecaa8f5efaec6181b56f；修訂版 cbb08673ac43c04c5c7407c4207eb4b3119906018e2a1b99e564547bcead7001 的 speech-frames 已再讀。
- experiments/attention_examples.py：全 253 行。SHA256 f9eeb88abddde35f012eddcc83d22079a531f5ea44a307b8743bde1842ba8c43。
- experiments/output/attention/results.json：全 996 行。SHA256 4d41d137f6edbcac2645291eebd38575e63c7c4068f4180f868f04296dde2e7a。
- 實驗程式與既有 exit 0 輸出逐組核對；沒有重跑已通過的同一實驗。

## 主要核對

- 每 token 一列、W[out,in]，Q=XW_Qᵀ；課程欄向量表示 Sc=KcᵀQc、按 query 欄做 softmax，與列表示互為轉置。矩陣例、逐位置內積與逐 head 版本一致。
- 相同 saw 在全可見、沒有位置向量的設定得到相同混合；加入位置向量後 query 和整列權重改變。排列等變與固定因果遮罩的條件寫得清楚。
- 多頭輸出數字 (.192215,4.406673,1.412233,−2.011121)、d=64/H=8 的 16,640 個含偏差參數正確。
- masked softmax 重新正規化、穩定 softmax、Value 改變、dL/ds_j=a_j gᵀ(v_j−o) 與 dq=(.40500669,−.54380451) 正確；有限差分最大誤差約 1.51e−10。
- 一秒 98 幀、十秒 998 幀、局部 98,450 配對（9.845%）、224×224 像素完整分數 2,517,630,976 個與約 9.379 GiB、196 patches 加 CLS 得 197 正確。
- 三個 head 以硬遮罩各選一個相對位置，再用輸出係數 (1,−2,1) 組成卷積 −3；與原片引用的多頭、相對位置構造相符。
- ViT 圖的縱軸是 Linear 5-shot ImageNet Top1、橫軸是 JFT 預訓練資料量；正文把預訓練與後續凍結表示評估連接清楚。
- 三節點兩跳例第一層 (1.5,4,5.5)、第二層 (2.75,11/3,4.75)，節點 3 增加 90 後兩跳對節點 1 增加 15；A² 第一列 (5/12,5/12,1/6) 正確。
- 全部 22 題的正解與解析符合各章設定。

## 本次實際逐圖檢視範圍

以 view_image 原尺寸逐張查看以下 16 張原影片幀，並對照文中圖說：

- hYdO9CscNes：170、290、508、704、857、1008、1195、1249、1366、1465、1531 秒。
- gmsMY5kc-zw：1660、1925、2050、2570、2665 秒。

已確認詞性例、局部視窗、Q/K 點積與 additive attention、self key、25ms/10ms 聲音窗、局部注意力、卷積構造、5-shot 比較圖、圖鄰接位置與 LRA 座標軸均與圖說一致。

另完整讀取 assets/math/attention-saw-positions.svg 的 XML，將 32 格數字、列/欄標籤與實驗兩組權重逐格對照；SVG SHA256 f71887cdd4790aeef6eb914c05401942a99796bd6c5fc5f5d3768fdf66ee2175。SVG 的實頁顯示與其餘原幀由作者 root 完成視覺驗收。本紀錄的圖像 peer 範圍為上述 16 張，作者已另外完成全部 38 張原幀檢視。

## 修訂確認

原應用篇把 L=floor((N−400)/160)+1 寫為一般 N；我指出完整視窗公式需 N≥400。Root 已在 speech-frames 加上「不補邊界、只保留完整視窗，而且 N≥400」，保留正確的 98/998 算例。修訂版已實讀並通過。
