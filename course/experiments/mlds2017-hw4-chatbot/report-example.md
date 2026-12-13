# HW4 報告範例：Cornell 小型單回合聊天

## 1. 執行環境與資料

Python 3.12.14，PyTorch 2.15.0+cpu，CPU threads 2。Cornell Movie-Dialogs Corpus 以 conversation 的 line ID 建立相鄰句對，保留電影與台詞 ID。原始解析有 304,713 行台詞、221,616 個相鄰句對；長度等篩選後為 94,902 組。

Tokenization：HTML 移除、NFKD 後 ASCII 小寫，保留英文詞（含內部 apostrophe）、數字與 . ! ? ,。每邊保留 2–12 tokens，且句對至少有一個英文字 token。按電影切分為 train 496 部、dev 60 部、test 60 部，再選取 4,096 / 128 / 128 組。字典僅用 train 建立，最多 2,000 個一般詞且頻次至少 2，加 PAD / BOS / EOS / UNK 共 2,004 詞。

資料 seed 20170519。Input OOV 比例 train 6.12%、dev 9.88%、test 11.64%；reply OOV train 5.95%、dev 10.54%、test 9.20%。

## 2. 模型、reward 與訓練

GRU encoder–decoder，embedding 96、hidden 128，dot-product attention；880,980 個參數。每步使用輸入 prefix 生成分布，EOS 結束，最多 13 個生成步驟。生成時遮掉 PAD 與 BOS。

S2S 用 teacher forcing 與有效 target token cross entropy，30 epochs、batch 64、Adam 0.001、gradient clipping 5。Dev sentence BLEU-2 最佳在 epoch 4。

RL 從這份 S2S checkpoint 起跑，300 steps、batch 16、Adam 0.0002、RL seed 20170608。Reward 為 single-reference sentence BLEU-2：unigram / bigram clipped precision 各加一，配上 brevity penalty。Loss 為 −mean[(Rsample−Rgreedy) × log P(sampled sentence)] + 0.2 × XE。Greedy baseline 在當次輸入固定，reward 與 advantage 均 detach。

Dev 每 25 步評估（也含第 1 步），最佳 RL 在 step 275。BEST 由兩個 selected checkpoint 的 dev BLEU-2 決定：S2S 0.178754，RL 0.181985，故 BEST=RL。全程訓練及當時評估為 148.844 秒。

## 3. 設定比較與觀察

| 設定 | Test BLEU-2 | PPL | 回覆種類 | 最大集中次數 |
| --- | ---: | ---: | ---: | ---: |
| S2S epoch 4 | 0.208843 | 39.1731 | 4 | 106 |
| S2S epoch 30 | 0.175280 | 73.7067 | 91 | 9 |
| RL step 275 | 0.210193 | 39.8249 | 3 | 119 |
| RL step 300 | 0.212151 | 39.6212 | 3 | 122 |

以上皆為同一份 128 題 test。回覆種類數整句，Distinct-2 另存 JSON；PPL 使用 teacher-forced reference 的有效 token NLL。

觀察一：延長 S2S 訓練使 train XE 降至 1.0449，但 epoch 30 dev NLL 升至 4.7219，dev BLEU-2 為 0.1608。生成句種類增加，dev 選模仍偏好早期 checkpoint。

觀察二：加入這組 RL 更新後，selected test BLEU-2 從 0.208843 到 0.210193，最常見的「i don't know.」從 106/128 到 119/128。這次 reward 與 dev 選模偏好短、常見的句子；資料與早期 S2S 本來也已呈現集中。

觀察三：RL 最後一步的 test BLEU-2 為 0.212151，但本次 BEST 保留 dev 選出的 step 275。最後一步 test 的 122 次常見回覆也一起報告，方便看訓練尾端行為。

連續讀 test 前八題，兩個 selected 模型都大量回同一句。第一題 input「Very.」、reference「Honest?」，模型生成「i don't know.」。Attention 大多讀來源 EOS 的 encoder state；此 state 已整合前面的輸入。原始 attention 張量與圖都保留。

下一組可執行比較：從同一 S2S checkpoint 做匹配 300 steps / batch 16 的 XE continuation，固定輸入題目與相同 dev / test；再分開改 reward、混合係數或字典大小。這樣能看出更新目標本身與多訓練幾步各帶來什麼變化。

## 4. 機制實驗與分工

已執行的 notebook 共 20 個 code cells。包含 scheduled sampling p=0 / 0.5 / 1 的 backward、四個 MIXER teacher-prefix 設定的一步真實更新、兩個固定 prefix 各 8 次 Monte Carlo completion，以及 policy gradient、baseline variance、TD、reward shaping 的精確數值。

S2S / RL 各 128 題 test 已重算，BLEU 與保存結果一致。S2S / RL / BEST 命令列模式各讀八行輸入、輸出八行。

本範例為本學習專案產出的實驗，分工包含資料處理、模型實作、訓練、筆記本、講義與來源核讀。使用者自行繳交作業時，將本節改成自己的實際執行項目、修改與合作分工。

## 補充對照：固定回答與換題

同一個 test 評分函式下，固定 i don't know. 的平均 BLEU-2 為 0.213536。換題 control 保持 reference 順序，將輸入循環位移 31 格；S2S 第 4 輪、RL 第 275 步、S2S 第 30 輪各有 88、110、2 筆回覆完全沒變。換題後 token NLL 分別增加 0.040758、0.041197、0.175078。這些值與逐題原始輸出保存於 outputs/input-controls.json。

新載入 S2S 對 train 前 16 題做一次 RL 更新，sample reward 0.156546、greedy reward 0.205364，輸出層參數 L2 改變量約 0.141765；Notebook 保留完整執行輸出。
