# ml-problem：獨立內容覆核

日期：2026-11-10
校閱：整合者

## 實際閱讀範圍

- 草稿 .qa/math-ml-problem-draft.json，SHA a6922a59b7bb04f2dc7c496d1310c44b69c934ac44c3752b866bac1dcb923f33；23節與14題全部讀完。
- experiments/math_modeling_examples.py 原478行全文；初讀SHA 0155ae1920611e19899cd5304ad8070190cd165747e52c0e4acfef0ad25cea84。現版68bcdd5a3f226550ec5810bf398bc46c0cb5b762a74043a094a1bd28e792f70c只有chronological-models圖例移到圖外，精確差異已核對。
- experiments/output/math-modeling/results.json，SHA b0cda6699d9e2232522f1c46a8f4c7f683eaf5bb54b428beab91a0fa2a42a323；21組語義結果、75項檢查名稱與誤差皆讀完。長密集陣列以尺寸、首尾、極值與彙總核對；小矩陣、參數和逐次訓練紀錄完整閱讀。
- 實際檢視recursive-forecast、chronological-models兩張完整實算圖；原片Ye018rCVvOo的2407秒與bHcJCp2Fyxs的3426秒全尺寸圖。
- 作者的全片字幕閱讀與全部選幀範圍由作者另留來源紀錄；本覆核列出整合者實際看過的範圍。

## 核對結果

兩筆原課示範的MAE為1.25、MSE為2.285（千次與千次平方）；1、2、9的平均數／中位數風險、單位換算與損失平移均正確。MSE一次同步更新得到w=1.8、b=0.5、loss=0.65；依序重算偏差則為b=0.26、loss=1.0916。2000次更新、七日原課權重、lookback比較與softmax／交叉熵數字吻合保存輸出。

日期切分以目標時間定義，輸入皆嚴格取過去。片尾5250→3960逐欄說明已觀測值與前次預測的移動；合成例子的遞迴誤差−3→−2.4→−1.92與MAE2.44一致。84天資料以49／14／14筆切分，模型參數只使用訓練資料。正文如實記錄三個固定候選都保存測試數字、選擇式只讀驗證MAE；rolling取得後續真值與固定起點recursive亦已清楚說明。

14題正解及解析逐題核對，圖說和原課數字能對應，保留舊anchor與gradient互動的設計適合續讀。

結論：內容覆核通過，無新增正文修正。與neural-network-modeling一起正式化，再由整合者完成嚴格建置和桌機／手機閱讀檢查。
