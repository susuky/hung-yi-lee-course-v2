# Experience 數學與實作交叉覆核

- 覆核者：math_lessons
- 日期：2026-11-10
- 結果：通過；67 項獨立核對全部成立。
- 作者程式：experiments/self_improving_experience_examples.py
- 程式 SHA-256：5adb585a4b6b6feaf6237a3f8d71fafda68f05c3861087142f9b4455a5a69b43
- 作者結果：experiments/output/self-improving-experience/results.json
- 結果 SHA-256：875d991d5cb45aa305348d117bff924cb1f6c4fa0aa0fae12b0384e143ecfaa9
- 獨立計算：.qa/math_experience_independent_review.py
- 獨立報告：.qa/math-experience-independent-review-20261110.json
- 報告 SHA-256：4738b2f0e02b772b852ba479843c1369a5f4c1d4084dbe3990123ec379fcdb3b

## 實際閱讀與執行範圍

程式 321 行已全文讀過。結果檔解析並逐組讀完 archive_before_measured_candidate、fast_weight_memory、intrinsic_motivation、selection 與 checks；其餘 PDF 產物與座標回讀由 root 覆核。獨立程式讀取既有結果，以欄最大值、嚴格支配、二階矩陣計算、有限差分和熵公式重新核算指定群組，process e8fe225a93e844d3a059ba0c74468667 已 exit 0，輸出已收完。作者主實驗沿用既有成功執行紀錄。

## 每題最佳候選與取樣質量

八題的欄最大值為 (1,1,1,1,0,0,1,1)。portrait、landscape、shrink、column_count 的並列最佳次數依序為 6、5、6、6，總質量 23，因此抽樣機率依序為 6/23、5/23、6/23、6/23。逐對比較後四者均保留。

D05、D06 的四個分數都是 0，四個候選在這兩題都並列最佳；計數名稱使用「每題最佳次數」。portrait 與 shrink 的分數完全相同，在「每一題至少一樣好，且至少一題嚴格較好」的支配定義下會同時保留。這些條件與程式一致。

## 快速記憶的外積更新

使用 L = 1/2 ‖Wk−v‖²，梯度為 (Wk−v)kᵀ。兩個正交單位 key 寫入後：

W = [[1,−1],[2,3]]。

對第一個 key 寫入新值 (4,−2)，當前梯度為 [[−3,0],[4,0]]；獨立有限差分最大差約 4.2×10⁻¹⁰。步長 1 得到 [[4,−1],[−2,3]]，新值損失為 0，舊值損失為 12.5。步長 0.25 得到 [[1.75,−1],[1,3]]，舊值損失 0.78125，新值損失 7.03125，皆與輸出一致。

其他 query 的讀取改變量為 −η(Wk−v)(kᵀq)。第二個 key 與本次 key 正交，所以第二個值維持。本文步長 1 精確寫入的數字使用 ‖k‖²=1；一般非零 key 的精確步長為 1/‖k‖²。

## 互資訊與預測誤差

另以 I(A;Y)=H(Y)−H(Y|A) 計算三個通道：

- 可控制的二元 identity 通道，在均勻 action 下為 1 bit。
- 固定輸出的通道為 0 bit。
- 與 action 獨立的均勻隨機輸出為 0 bit。

在 action 機率 0、0.1、0.5、0.9、1 的獨立計算也與原程式相符。隨機輸出的熵為 1 bit，而互資訊仍為 0，與文中以可控制性解釋數字的方向一致。

固定目標 1、初始預測 0、以半平方誤差更新且 η=0.5 時，預測為 1−2⁻ᵗ，文中報告的平方誤差為 4⁻ᵗ。獨立均勻 ±1 雜訊的最佳常數預測為 0，期望平方誤差為 1。兩種 loss 尺度在程式中的角色已核對。

## 結論

指定三組數學機制、選擇規則與輸出全部通過。可在 production 引用本紀錄與 67 項獨立核對報告。
