# Mockingjay：六組可重算練習

從專案的 notebooks 資料夾打開 mockingjay-2020.ipynb 或 mockingjay-2020-custom.ipynb，執行全部儲存格。兩本使用同一份 NumPy 計算模組，完整輸入在本資料夾的 inputs-default.json、inputs-custom.json。每組輸入、每個矩陣、全部梯度與更新都會直接顯示。

預設版從短影格序列開始，走完堆疊、遮罩、注意力、跨層混合，再做一段聲學預訓練和三種下游訓練。自訂版改了序列、矩陣、標籤、步長和輪數，可沿同一套表格比較結果。

| 題組 | 修改位置 | 會看到什麼 |
| --- | --- | --- |
| J01 | X、R、selected_stacked、replacement_stacked；legacy_N/C/starts/donors | 堆疊尾格、三種破壞分支、連續遮罩重疊與計分起點 |
| J02 | X、selected、E/Q/K/V/R/b、eta、positional_encoding | 雙向與 causal 對照的完整注意力、22 個參數梯度和一步更新 |
| J03 | layers、weights、w/b、labels、eta | raw 與 softmax 混合的不同更新路徑 |
| J04 | X、target、selected、encoder/decoder 初值、head、labels、兩個 eta/steps | 每次重建更新、凍結／微調／初始 encoder 的逐輪分類結果 |
| J05 | sequence_frames、input_dim、hidden_dim、ff_dim、heads、variants、schedule | 形狀、參數各項、MAC 與 learning rate |
| J06 | baseline | 同一份原始研究結果相對 Mel 或 APC 的差值；original 保存全部原表 |

J01 的機率實驗與 legacy 程式索引例是兩份明列設定：前者均勻不放回選 k 格，整句共用一次 80/10/10 分支；後者固定區間起點，照舊程式依 offset 寫值。J02 固定乾淨目標，輸入側梯度與目標側梯度分開列出。J04 的分類採平均 BCE，p≥0.5 判類別 1。

在專案根目錄重新產生兩套完整數值：

    python assets/labs/conference_asr_separation_2020/mockingjay.py

Notebook 每次另寫 notebook-results-default.json 或 notebook-results-custom.json。圖放在 figures/default/、figures/custom/，每套四張：注意力、跨層權重、逐次訓練和低資源曲線。參數化、矩陣形狀、L1/BCE 分母與每一步梯度見上一層的 mockingjay-equations.md。

原研究：[5 頁論文 PDF](../../../../sources/papers/20261123-conference-asr-separation-full-mockingjay-icassp2020.pdf)、[完整原片](https://www.youtube.com/watch?v=JlOSyRNFjOw)、[作者舊版程式](https://github.com/andi611/Mockingjay-Speech-Representation)。原片的六條低資源曲線與論文 Table 2 各自保留原來的小數位。
