# LAMOL：讓同一個模型練新題，也出舊題

打開 lamol-default.ipynb 或 lamol-custom.ipynb，執行全部儲存格。程式、完整輸入與原論文數表都在 Notebook 裡。改前面的 CONFIG，後面的六組計算與四張圖會一起更新。

## 從哪裡改起

| 題組 | 可改輸入 | 會看到什麼 |
| --- | --- | --- |
| Q01 | q1 的 prompt、answer、gen_token | QA／LM 各位置的前綴、target、mask與EOS位置 |
| Q02 | q2_examples、model、lm_lambda、learning_rate | 每個token的特徵、logit、機率、加權loss、全部120個梯度與更新 |
| Q03 | q3 的機率、k、temperature、draw、quota | top-k門檻、重新正規化、CDF、整數配額與ANS篩選 |
| Q04 | tasks、steps_per_task、gamma、top_k、temperature、seed | 三任務的生成、篩選、混合資料與每次完整更新 |
| Q05 | q5 的 gamma、tasks | 共用GEN與任務專屬GEN的每個任務占比 |
| Q06 | 原表輸入、metric_example | 全部原表分數、平均、兩種Std、順序差與token F1 |

每本有12個程式儲存格、4張實際輸出的PNG，使用NumPy、Matplotlib與IPython。全部未四捨五入結果寫入 notebook-output/lamol-default 或 notebook-output/lamol-custom；畫面中的小數顯示12位有效數字。

## 120個參數怎麼共用

教學模型的特徵φ有15維：常數1、C_A／C_B／C_C的累計次數，以及最後一個input token的11維one-hot。輸出詞彙是C_A、C_B、C_C、Q、ANS、a、b、EOS。全部logit都由φ乘同一個15×8矩陣Θ產生。

QA目標計答案與EOS；LM目標從GEN後的第一個token開始計。兩者各自用target權重和作weighted-mean分母，再以 L_QA＋λL_LM 合併。ANS target權重是5，其餘為1。

default依序學A→a、B→b、C→a，每個任務8筆、8次更新；custom改成A→b、B→a、C→b，每個任務10筆、10次更新。每套都實跑QA only、QA＋LM與LAMOL replay三條分支，共72與90次SGD更新。

完整方程、初值、配額與索引約定見 [lamol-equations.md](lamol-equations.md)。

## 生成和評估怎麼讀

進入新任務前，先用上一階段的參數生成舊題，再把收錄樣本與新題混合。top-k使用第k大logit作門檻；與門檻同分的位置也會留下。生成遇到EOS即停止，保存的內容不包含EOS；ANS恰好出現一次就能切分，空prompt也會保留。

Q04的evaluate讀取ANS後第一個答案token。這三題的答案都是單token，三條分支最後都選對；目標token機率讓你看見各分支的差距。自訂回放實際生成了空prompt與錯標舊題，逐步表保留它們後續使用的答案。

Q05把每輪生成視為忠實重現舊任務比例，並假設樣本全數收錄。先求舊題占合併資料的r=γ/(1+γ)，再看共用GEN的r連乘，或任務專屬GEN如何均分舊題份額。Q04則保留實際抽樣與丟棄後的題數。

## 四張圖

1. 三個任務的第一答案token機率，標出A、B、C更新的交界。
2. 第一個任務的份額與最後一階段的完整資料混合比例。
3. 原論文Tables 4、6的五任務正序與反序平均分數。
4. 同一色階下的QA梯度、λ倍LM梯度與總梯度。

## 原表與程式版本

論文Table 3最後一列REAL的γ印成0.02，Figure 5最後一欄印0.2；講義保留各自原標記。原表Std與以六格分數重算的Std各列一欄。五任務multitask分數在論文是76.6，影片260秒表格是76.7。

保存的官方程式取自2026-11-23的main分支。論文設定每任務9 epochs、測試greedy；保存的settings.py預設n_train_epochs=3、top_k_qa=20，test.py實際走抽樣。生成回放也會經過logits_to_tokens，使用top_k_qa與temperature_qa。

- [原片：Fan-Keng Sun 的 ICLR 2020 報告](https://www.youtube.com/watch?v=cW04Sb02lU4)
- [原論文 arXiv v2，2019-12-23](https://arxiv.org/pdf/1909.03329v2)
- [保存的15頁論文](../../../sources/papers/20261123-lamol-full-arxiv-v2.pdf)
- [官方程式庫](https://github.com/chho33/LAMOL)
- [保存的官方README](../../../sources/code/20261123-lamol-full/LAMOL/README.md)

官方程式的MIT授權檔隨程式原樣保存。
