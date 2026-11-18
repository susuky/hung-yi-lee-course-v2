# Attention：FusionNet／R-NET 獨立來源互審

結果：passed。審閱者 /root/resume_transfer_peer_rl18；本報告涵蓋兩份原論文與對應正文，完整講義 peer 由 /root/resume_gated_rnn18 彙整。

## 閱讀與原頁

FusionNet arXiv1711.07341v2（2018-02-04）20頁、R-NET 2017年5月技術報告11頁，全頁含附錄與參考文獻讀完。另逐張看 FusionNet pp.4、5、6、9、13、20 與 R-NET pp.3–7，共11張原頁。正文§33–50、§80–85，以及全部24互動題／48開放題已讀；本包聚焦R-NET／FusionNet與MC13、MC15、練習26、32。

## 已同步的修訂

- R-NET self-matching 在 [v_t;c_t] 串接後也有額外 input gate，接著才進 BiRNN。正文§36與練習26已補。
- Pointer 用問題 attention 摘要初始化；起點機率加權文章表示後，經 GRU 更新狀態再算終點。正文已補流程。
- R-NET原始11頁官方PDF此次取得HTTP200，保存為 sources/papers/attention2018-rnet2017-report-peer.pdf，正文來源已加精確頁碼。先前作者記錄403保留。另有10頁ACL版未混用。
- FusionNet分支獨立參數與value公式在p.6，已加連結；架構圖p.5、消融表p.9、例子p.20保留。

## 核對結果

R-NET兩層matching均有input gate，與GRU自身update/reset gate位置不同。Self-matching看整篇文章，含目前位置。2017年5月報告表2分別保留原版與March改進版；FusionNet較晚表格的unpublished R-NET屬另一時間點。

FusionNet分數為ReLU(Ux)^T D ReLU(Uy)，D對角未限定正值。低層、高層、understanding分支用完整HoW計分，各自讀相應value、各有參數。Table6的F1：81.4／80.7／82.7／83.6與正文、題解一致。France／Belgium圖左側low-level、右側high-level與說明相符。

精確版本、設定、頁碼與全部核對項目見同名JSON。主實驗與Notebook計算不變；修訂已同步draft、part04、part05、open-02，目標段落與題解一致。
