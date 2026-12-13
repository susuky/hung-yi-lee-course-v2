# 機器學習入口與神經網路建模：來源閱讀與製作紀錄

日期：2026-11-10；作者：math_lessons。

## 實際閱讀範圍

完整讀完 2021 預測頻道觀看人數上、下兩片的公開繁中字幕，合計 2,589 cues；回歸講義 61 頁與分類銜接講義 9 頁全文皆已閱讀。閱讀方法是字幕逐段全文、原課 PDF 與原片關鍵幀對照，未把連續播放全片列為已完成。

| 影片 | 實際長度 | cue 全文範圍 | 字幕時間 |
|---|---:|---|---|
| Ye018rCVvOo | 2998.926803 秒 | 1–1240 | 1.52–2998.66 秒 |
| bHcJCp2Fyxs | 3514.618776 秒 | 1–1349 | 0.04–3514.51 秒 |

完整分段閱讀邊界、原字幕與閱讀副本 SHA 見 author-math-modeling-source-read-20261110.json。上集最後字幕距片尾 0.267 秒、下集 0.109 秒；原片與字幕皆已保存。

## 原片畫面

共抽取 58 張候選幀；8 張 contact sheets 全部實際檢視。33 張不同原片畫面進入正文，共引用 34 次；2315 秒的 batch 圖在兩篇各用一次。採用畫面全數逐張全尺寸查看，另逐張讀過下集 1004 秒後，因公式下標問題改選 1289 秒。總計 34 張單獨全尺寸檢視。

影片原生解析度 960×720；沿現有抽幀腳本輸出為 1280×960，紀錄明列放大。候選採捨理由、逐張 SHA、圖說、章節與來源秒數均在 author-math-modeling-frame-review-20261110.json。

## 原課脈絡與正文處理

- 公開 zh-TW 字幕均取自 yt-dlp subtitles 欄位；acquisition 初始分類為 creator。講義使用『公開繁中字幕』，保留下載時 metadata 以便追查。
- 上集 4.8k/4.9k/7.5k 是講者明說的教學數字；.48k/.58k 與 lookback 表為原課回報的頻道結果。
- 日期 2017/01/01–2020/12/31 是四個曆年；正文以實際有效樣本數 N 表示，未沿用口述三年筆數。
- MAE 使用絕對值，MSE 使用平方，誤差和平方誤差的單位分別保留。
- 一般非凸梯度圖是最佳化示意；仿射模型的 MSE/MAE 對參數為凸函數。
- 七日權重的負係數描述固定其他 lag 的偏導數，與各 lag 的時間關係分開說明。
- 下集 1004 秒原式的輸入下標與求和索引不一致；採 1289 秒正確的 x_j。單筆向量以欄表示，批次每筆一列，W 使用 [out,in]。
- 硬斜坡由兩個 ReLU 精確構造；sigmoid 提供平滑形狀，正文分別列出其公式與逼近條件。
- 原課 2021/01/01–02/14 用來反覆比較模型，正文按這項用途稱驗證區間。
- 片尾已觀測資料只到 2/24；2/25 預測 5250 再回餵得到 2/26 預測 3960，原片未提供這兩天真值。
- 84 天日曆資料為自建合成例，holiday[t] 是預測時已知日曆。測試採固定 train 係數的 rolling one-step；一次站在 t=69 預測後 14 天時改用 recursive 輸入。
- 程式保存三個事先固定候選的 train/validation/test 比較；選擇運算只讀 validation MAE，正文與實際運算時序一致。
- 61 點訓練與 60 個區間中點評估是自建分段線性函數實驗；seed、模型、初值、權重與完整訓練記錄均存檔。

## 可重現的計算

共用 experiments/math_modeling_examples.py：478 行、21 組語義結果、75 項核對通過；CPU 2 threads、Torch 2.15.0+cpu、float64。作者與 root 均完整閱讀程式及各語義結果。原始執行 SHA 與後續只移動圖例的 SHA 分開保存。

完整計算包括：MAE/MSE 與單位；同步更新／依序重算；2000 步線性回歸；七日係數；softmax/交叉熵；batch 計數；84 天日曆合成資料；四 ReLU 精確分段構造；x² 弦線誤差；sigmoid 幾何；2→3→1 全 13 參數前後向與差分；56 輸入的寬深參數數量；寬 2 的三角函數組合；37 參數網路完整訓練；[B,1] 與 [B] 的廣播反例。

五張實算圖均從保存的結果產生並逐張查看；root 另全數實看。chronological-models 圖例移到圖外下方，未重跑主實驗。plot-only 紀錄和五組 SVG/PNG SHA 見 author-math-modeling-plots-20261110.json。

五份文章程式另外逐段執行成功：linear-run、forecast-run、calendar-run、dense-run、train-run；輸出保存在兩份 render-check。172＋242＝414 式經 vendored KaTeX 實際渲染；HTML 公式保存、138 個本地引用、選項／解釋純文字與控制字元檢查皆通過。

## 交叉校閱與正式保存

Root 全文讀完入口 23 節／14 題及建模 24 節／16 題；全文程式與 21 組／75 checks 通過；實看 5 張實算圖及來源 2407／3426／1425 秒。獨立紀錄：root-ml-problem-peer-20261110.md 與 root-neural-network-modeling-peer-20261110.md。

最後校閱修正為：表頭補數學分隔符、字幕用語改為公開繁中、smooth-approximation 標題改成「想更貼近曲線，就把線段切得更細」。兩份通過最後渲染的草稿轉正式時僅 status 從 draft 改 ready，內文、題目、答案與圖說均相同。

ml-problem 保留 task／choices／update／classification／network／loop 六個原 anchor 及 gradient 互動。neural-network-modeling 為新頁；共用目錄、路線及 UI 由 root 整合。
