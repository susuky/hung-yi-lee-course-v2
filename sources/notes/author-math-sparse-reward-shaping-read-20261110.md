# Sparse Reward／Reward Shaping：實際閱讀與製作紀錄

日期：2026-11-10  
作者：math_lessons  
講義：sparse-reward-shaping

## 原課閱讀

原片 pibO_5JhQ4U，容器長度 1003.6361 秒。公開英文字幕 379 段逐段讀完，範圍 0–1003.52 秒；閱讀副本按 1–135、136–270、271–379 三段讀取。共用 DRL PDF 64 頁全文已讀，本篇對應 47–51 頁。744–813 秒 Mario 與 889–954 秒 VizDoom 的嵌入示範，另外依畫面切出關卡、設定與結果，配合示範前後口述理解。最後字幕到容器尾僅差 0.1161 秒，995 秒原幀為研究片尾標題，最後口述為參考論文。

## 原片影像

共抽 39 幀，從中採用 16 幀；16 張全部以個別完整尺寸查看。其餘候選以各批 contact sheet 或個別畫面核對。選用秒數：52、128、243、372、535、620、650、675、716、771、784、805、908、932、936、951。全部採用理由及未採用理由在 frame-review JSON。

原影片目前可取得的最高格式為 640×360，Deno 格式查詢亦相同；沿用既有下載。共享抽幀程式輸出 1280×720，紀錄明列 upsampled。獎勵表在正文重新排成文字表格，保留原片畫面與時間定位。

## 第一手資料閱讀

- Ng、Harada、Russell 1999：PDF 第 1–4 頁視讀；抽出的文字有缺字，公式與定理採原頁核對。
- ICM／Pathak 2017：PDF 第 1–10 頁全文；forward、inverse、內在獎勵、策略對 forward model 的梯度邊界與遊戲設定均讀完。
- Reverse Curriculum／Florensa 2017：PDF 第 1–6 頁；起點重設、目標種子、適中成功率與目標起點分布。
- Wiewiora 2003：全 4 頁；另實看第 2、3 頁 PNG，核 Q 更新增量與 advantage-based policy 條件。
- BAIR Reverse Curriculum 網頁全文；Wu/Tian Doom 作者出版頁。Doom 原論文 PDF 取得回傳 403，七項獎勵的來源依據是課程原片及原投影片，未記為已讀完整 Doom 論文。

## 數字與可執行內容

330 行 helper、2,450 行 results 已全文讀完。最終主 run 19 組、43 checks，exit 0。12 步走廊三方法各 600 局；同時報每組互動步數。shaped-zero 與 raw-Phi 逐筆軌跡相同，整張 Q 表的平移差最大 4.44e-16。另一組負距離 potential 在同樣條件內 0 次成功，保留為 transient／初始化對照。

ICM 是平衡 16 筆轉移、800 步的獨立小模組；Doom 七權重引用原課，其餘五狀態、走廊、概率與內在獎勵算例均明示為本篇構造。原遊戲與機械手臂畫面沿來源示範解讀。

3 張實算圖均實際顯示檢視。距離圖僅調標籤的 y 位置，從已存 results 重畫，未再跑數值或訓練；原 run SHA 與目前 plot-only SHA 分別保存。

## 呈現檢查

草稿 29 節、18 題，16 原幀＋3 實算圖。3 段本文 Python snippet 已逐段執行，218 式以站內 KaTeX 實際渲染，65 內文參照存在性與 HTML 數學保留全通過。選項正解分布已輪替，正解文字保持一致。root 圖說修訂只把 learn-feature 結尾換成正面描述，數學、程式、連結與圖片均未變。

最終 peer／formal／production 由同批交接紀錄補齊。


## 最終交付與獨立覆核

Root 已完整讀完29節與18題、330行程式與2450行結果（19組43checks），另實看6原幀與3實算圖；Wiewiora4頁、Ng1–4頁、ICM2–4／6–7頁、Reverse2–5頁第一手內容已核。最終peer：sources/notes/root-sparse-reward-shaping-peer-20261110.md，SHA 37e06b586996cc1b1b1b590e421a177baedb013b07e62eaf36f7b5157b9a6380。

正式稿只對通過的9962ae61草稿做status: draft → ready，正文／圖片／題目完全相同。正式SHA：e60a4980fbfcdb63e11b049cefdc96b459f464677e998edf24fb561848872aab。218式／65引用／3snippet已通過，之後圖說的純文字修訂未改數學／程式／引用；完整原始gate與精確修訂分別保留。
