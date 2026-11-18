# 計算圖講義交叉審查

審查通過。全文 68 節、68 題與 45 格 Notebook 已閱讀；原片 125 段 ASR 全文核對。

獨立重算 12 個保存模型、16,800 次更新，51,633 組比較涵蓋 3,386,882 個值，無失敗。所有檢查由獨立公式與 PyTorch 重建，未匯入作者訓練程式。

## 內容與圖表

- All 68 sections and all 68 interactive questions, choices, answers and explanations read.
- All 45 Notebook cells including 22 code cells and all text outputs read; 8 of the 12 Notebook figure outputs independently inspected at native size.
- All 125 ASR cues read. 2018 official Graph 35 PDF pages, 35 PPT slides and notes; all 22 HW1-2 PDF pages read.
- Forward JVP and reverse VJP orientation, repeated parent edges, shared parameters, batch bias summation and mean CE scale checked.
- All 12 saved main and fresh Notebook models independently recalculated at every one of 16,800 updates, including gradients, losses, Adam weight transitions and final states.
- RNN loss-by-occurrence lower triangle and shared Wh summation independently reproduced; full and detach training retain every seed outcome.
- Detach uses the same forward hidden states and changes backward paths; whole-sequence finite differences agree with full BPTT.
- Initial/final 51x51 Hessians, eigenspectra, HVPs and nine explicit softmax translation null directions independently reproduced.
- HW1-2 positive-eigenvalue fraction and perturbation-uphill probability correctly distinguished with diag(-100,1) example.
- HVP differentiation keeps v fixed; Pearlmutter author manuscript 1993 date distinguished from 1994 publication.
- Original 1670s frame has second-layer x label; official 2017 and 2018 PDF pages 16-17 have correct x then a1 inputs. Fresh native page17 images independently inspected.
- Native selected video/computed/source/Notebook figures were readable with no clipping or incorrect plotted values found.

## 已修正

- Frame 890 caption now identifies white numbers on black labels as derivatives of e.
- Define delta as loss derivative with respect to layer preactivation; call delta times input the weight gradient.
- Remove false first-layer a1 misprint claim from source metadata and reading note; current official 2017/2018 PDF page17 formulas are correct.
- Notebook heading uses 李宏毅.

逐項閱讀範圍、原尺寸圖與數值報告路徑列於同名 JSON。網頁整合與桌機／手機驗收由批次整合接續。
