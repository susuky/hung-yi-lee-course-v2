# Generalization Capability 作者交接

60 節、60 題、62 張正文圖已完成：32 張原片、22 張實算、5 張 HW1-3、3 張論文原頁。149 個公式以專案 KaTeX 嚴格模式通過；148 個圖與連結項目完成本地路徑檢查。

## 主檔

- 草稿：sources/notes/20261115-twentyfirst-generalization-capability2018-lesson.json
- 六段來源：同 base 的 part01–06.json。
- 已執行 Notebook：notebooks/20261115-generalization-capability2018.ipynb
- reading-progress、selected-assets、native-review、author-qa、notebook-execution、katex 皆使用同 base。

## 來源與影像

全片 1,537.594 秒、53 段本地 ASR 已讀。原片 2018-03-24 公開，錄影日期未知；示範畫面日期不推成錄影日期。63 張候選原幀逐張看過，採用32張。

官稿14頁PDF、14張PPT與6則備註全讀；HW1-3的30頁PDF與30張PPT全讀。七篇論文共118頁，含附錄及參考文獻，全讀；23張關鍵論文原頁看過。62張採用圖與17張Notebook輸出逐張原尺寸檢查。

## 已完成實驗

MNIST固定分層抽樣1,000張訓練、官方10,000張測試。十種共同寬度各三個seed，再加固定洗牌與逐epoch重洗各三組，共36組、72,000次Adam更新。Notebook另外用seed73、寬度64、50epochs從頭跑三種標籤，共1,500次更新。

完整權重、13個檢查點、第一批前向／梯度／Adam狀態、每次更新loss與gradient norm、固定與逐輪標籤、批次順序均保存。Notebook用NumPy重算36模型、396,000筆預測，最大logit差1.42e-13；手寫第一批反向梯度差1.39e-17。

## 重要結果

寬度12起三次train accuracy全部100%，平均test accuracy從83.63%提高至寬度256的90.9133%。保留seed11寬度12→16的回落，以及寬度64→128平均accuracy提高、CE卻上升的結果。最窄模型的初始化差異與未啟動ReLU統計均保留。

固定亂標籤三次都記住100%；逐epoch重洗保持約ln10的CE。另以獨立均勻測試答案比較期望10%accuracy。乾淨w256/seed11的915張錯題貢獻97.4743%總測試CE，附最高loss十張原圖。

原片784→100→100→100→10有99,710參數；改1000後2,797,010，約28.051449倍。使用994秒完成修改的畫面，以及1054、1070秒的90.34%、90.18%測試結果。

## 互審提示

逐篇保留原實驗條件：Neyshabur2015使用100像素與validation early stopping；Neyshabur2017該寬度圖無BN/dropout；PoggioFigure5是CE、Figure6是classification error；Novak使用2,160種成功設定、bias-free網路與24×24標準化輸入；Wu高振盪曲線是另加攻擊目標建構。

有限集合上界、VC上下界、ReLU下三角插值、交叉熵四題例子、線性零空間與最小範數解都可獨立手算。HW1-3插值、敏感度與bonus由Generalization Indicator承接。

請以已存模型核對，主訓練已完成。只需同步必要修正至draft及parts；正式網站與手機桌機UI由root整合。

## 完整互審結果

已由 /root/resume_gated_rnn18 完成全部來源、60 節／60 題、62 張正文圖、17 張 Notebook 圖、39 模型獨立數值。5,127 groups／28,129,324 values 通過，最大差 1.42e−13。Notebook stale fresh 重載與來源敘述已修，完整重跑後 81 arrays 變化 0。詳細修正與證據見同 base 的 peer-review.json／.md、peer-native-review.json、peer-numerical.json、peer-notebook-rerun.json 與 peer-final-qa.json。
