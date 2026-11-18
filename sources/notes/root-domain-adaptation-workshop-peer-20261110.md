# HW11 Domain Adaptation：root 交叉審閱

- 日期：2026-11-10。
- 正式稿 content/lessons/domain-adaptation-workshop.json，SHA-256：8df41ea0efc59e206530dc5b214e950b9030e921e92555a286e817e5831c8a74。
- root 已完整讀完 27 節與 12 題。最終正式稿只比已讀草稿增加 OriginalFeatureExtractor 的明確 import 與 ready 狀態，差異已逐項核對。
- experiments/domain_adaptation_workshop.py 共 572 行全文已讀，SHA-256：59b0f69519f252767cc87283f2b427556b276f5a7af6e08e15d14bb39d7f0462。
- checks.json 共 1954 行、19 組結果與三條件共 60 個 step 全部已讀，SHA-256：3b1132ab4775643955216f458406ed8002d1b2d76cc6ec9c721862d5d5473733。原實驗 process e84f56d983eb4a12b27dc135a6f187a2 exit0，cursor547，輸出讀完。
- 原 Notebook 三個 class 由 AST 取得，F/C/D 參數量與形狀核對；F 僅將 squeeze 改為 flatten(1)，實際通過最後一張的 batch=1 推論。
- D 先更新、F/C 再使用更新後的 D，原寫法與暫時凍結 D 參數的結果完全相同；F BN+1、D BN+2。train/detach/no_grad/freeze/eval 五種操作的梯度與 buffers 均逐項讀取。
- GRL 的特徵梯度 -λ 與 D 參數梯度、尾批 8+32 的樣本比例與 balanced BCE、epoch loss 的 batch/樣本平均都已核對。
- 三條件使用同一初始化與 source batchplan；兩個 mixed 條件使用相同 target 配對與 BN 組成，160 train/40 valid/64 target、4 epochs×5 steps、無 augmentation。依 source valid CE 選模包含 epoch0；三個被選 checkpoint 都4/40，source-only 最後 epoch4 的6/40另有清楚說明。
- target entropy、max probability、predicted counts、domain分開正確率都有實際分母；未引入未提供的 target 物品答案。
- 固定下一批的 checkpoint 比較：恢復 F/C/D 與三個 Adam 得到參數差0；重建 Adam 有差異。固定張量、已選索引與沒有 dropout 的條件已明寫；延伸隨機增強的 RNG/sampler 恢復另列。
- CSV 的64個抽樣ID、反向順序還原、重複ID拒絕與所有預測class9結果已核對。
- root 實際看過 real-data-preprocessing.png、mini-training-curves.png 以及原片 frame-002835.webp、frame-002748.webp。2835秒的lamb=0與已取得Notebook的lamb=.1在圖說分開；2748秒只將橫向捲動後可見的負號列為圖說內容。
- 497行 acquisition 與153行來源 reading紀錄完整讀取。作者完整閱讀1250段ASR、21頁PDF、ZH21cells/EN22cells及各200輪保存輸出；43候選原幀逐張檢視，正文27張。英文影片3B64TxGhZ54維持未讀。
- 資料鏡像經2023官方PDF→官方Notebook→release取得，正文說明與2021模型／流程搭配的範圍；完整ZIP名單105000張，實取200source與64target。
- root 另讀 OpenCV4.13 Canny梯度/threshold文件、PyTorch2.15 autograd的requires_grad/no_grad/eval段落與BatchNorm1d的running variance/momentum說明，和本文操作相符。
- 正式稿KaTeX紀錄34式、reference/HTML紀錄34式保留/29圖/27時間碼/39本機引用、snippet紀錄11段可解析及6段依序實接已全讀，全部通過。snippet程序791682d4584b4b34952c2651efcc1ca2 exit0/cursor929由作者讀完。
- 內容交叉審閱：通過。桌面與手機瀏覽器驗收另記。
