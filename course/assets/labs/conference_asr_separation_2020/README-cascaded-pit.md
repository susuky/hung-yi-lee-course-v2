# 把 PIT 的配對與三階段訓練跑完

開啟 notebooks/interrupted-cascaded-pit-2020.ipynb，選 Run All。
改參數版是 interrupted-cascaded-pit-2020-custom.ipynb。
兩本的 CONFIG 都完整列在參數格；改完再 Run All，六組中間表與四張圖一起更新。

Python 需要 numpy、matplotlib、IPython；在 Jupyter 中執行即可。
Notebook 從目前資料夾往上找到本套講義的 assets/labs，使用相對路徑讀寫。

## 可以改哪裡

| 組別 | 輸入 | 會看見什麼 |
|---|---|---|
| P01 | predicted、sources | 全部 N! 配對成本、選中配對、全部分支梯度 |
| P02 | 四格來源、預測、scales | 內積、投影、殘差、SDRi、波形梯度與縮放 |
| P03 | signals、active_masks、embedding_pairs、initial_centroids | 有效格平均能量、每輪受限聚類與中心更新 |
| P04 | labels_by_epoch、reference_epoch_index | 相鄰切換與固定參考的不同計數 |
| P05 | initial_A、initial_B、phase_steps、label_snapshot_step、learning_rate | 全部18參數更新與配對、三階段與等步數PIT |
| P06 | reference_row | 八列原表相對新基準的 valid/test 差值 |

P05 使用橫列資料。每個來源有兩格，混合輸入是兩來源逐格相加。
初始參數 A 接第一段和連續 PIT；初始參數 B 接第二段重設。
第三段沿第二段權重接續。完整18參數表會把四筆資料的梯度貢獻列在同一列。
default 4/4/4 步，custom 3/5/3 步；每個設定都另外跑相同總步數的連續 PIT。

每個詳細訓練步驟放在可展開段落中。讀到曲線轉折時，打開對應步驟，
就能檢查當時選了哪個來源順序、哪一筆資料讓共享梯度改變。

## 輸出在哪裡

六組完整數值寫入 cascaded_pit/results-notebook-{default,custom}.json。
圖檔寫入 cascaded_pit/figures/{default,custom}/。
本套講義保存的參考結果是同目錄 results-{default,custom}.json。
計算細節與梯度約定在 cascaded-pit-equations.md。

## 來源與數值的讀法

原論文：
[Interrupted and Cascaded Permutation Invariant Training for Speech Separation](../../../sources/papers/20261123-conference-asr-separation-full-pit-icassp2020.pdf)，
arXiv:1910.12706v1，5頁。

原片 RUhkc6ihyYI 結尾稱 Conv-TasNet；原文實驗設定與表格列 TasNet-v2、8.8M。
結果表沿原文保留名稱。Fig.2 的17.56/17.23標在L=40；
Table 1 的17.74在Table 2以一位小數列成17.7。

P01–P05是完整給定輸入的教學例。四筆小模型使用MSE，
本次兩個設定的連續PIT得到較低loss，完整更新過程都保留下來。
P06則使用原文WSJ0-2mix的SDRi與SI-SNRi兩欄，依各列原設定計算差值。
