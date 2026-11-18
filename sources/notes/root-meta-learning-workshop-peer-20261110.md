# HW15 Meta Learning：root 完整內容覆核

日期：2026-11-10
結論：內容、來源圖說與練習題 PASS。
正式檔：content/lessons/meta-learning-workshop.json
正式 SHA-256：3819137f25451e9954e61e57092632870d56923c7aa9a19e14e6aeec20e83973
最終草稿 SHA-256：587bf9997fd1b4217a5784efcb191db1d36b026cabaebed012b128f875116e81

## 實際閱讀範圍

root 逐節讀完 32 節正文、所有展示程式與 12 題題目／選項／解析。前 16 節於初版讀完，後 16 節於完整稿讀完；其後所有正文差異逐項重讀。最終正式檔與 0bce79b804541337ae437960f690ea790e96fa017be3b850d7566c6b8b1a4133 的差異核對為 status=ready 及 479 秒原幀 alt 精確化。

root 全文讀取作者來源閱讀紀錄、主 acquisition 的來源／版本／資料／執行／原幀語意欄位、12 段展示程式執行報告及 math 的完整獨立覆核紀錄。作者負責完整 330 段 ASR、兩年 33 頁 PDF／107 個 Notebook cells、34 張候選原幀與主程式／結果的全文閱讀。root 的來源原頁閱讀範圍與圖片抽核列於下文。

## 修正與最終差異

1. toy packing 程式加入 import torch；啟動命令的語言標記改為 PowerShell。
2. 145 秒原幀的 phi0→phi1→phi2 表示連續兩次 outer update；圖說先交代畫面，再連到本篇每次四任務平均的 meta-batch。
3. 100 outer updates／400 episodes 的範圍改為「五組主要訓練」。checkpoint 與 source 對照的額外驗證更新由實跑紀錄列明。
4. ANIL 的選模說明直接依最低 CE 選 update15，報該 checkpoint 的 52% valid accuracy；沒有用 update5 的 59% 拼接結果。
5. related 使用現有 gradient-optimization ID。
6. 479 秒圖中只列 MAML，alt 已刪除「或ANIL」。其餘 ANIL 正文維持經程式／原論文核對的表述。
7. 題目正解位置固定為 2,0,3,1,3,2,0,2,1,3,1,0；逐題驗證 question、正解文字、explanation、選項集合全數不變。
8. 最終展示程式字串逐段與已執行版本 ecbe3e228e17d7acdf3ee15bbcdfd8fee33de2e9c8e46ccf413c7db07e6d8349 核對一致。

## root 實際原尺寸圖片抽核

下列八張原片畫面均實際顯示並閱讀。450／850 秒的第一次批次輸出被截斷，已從原回傳重新顯示後才記入本表。

| 秒數 | 檔案 | SHA-256 |
| --- | --- | --- |
| 145 | assets/frames/QIsd7ceYhNM/00145.webp | c0b55ca5d1e6ba9ac2b7ce9b0704c73a024a74ceec3833c8e84cff646cd010b0 |
| 450 | assets/frames/QIsd7ceYhNM/00450.webp | 4b024bec3158b8f07f38b948447ef78ae496253f1ad861ef59c638ca841847d1 |
| 479 | assets/frames/QIsd7ceYhNM/00479.webp | f112e6e8b933b581609e11865a7d38ecfc9ea18324564a5a3f620863fc9e4bb4 |
| 850 | assets/frames/QIsd7ceYhNM/00850.webp | 43a2cfe3c849088fb1d10317c298e4932aba40792d2a0be537f7d0d7553efd8e |
| 861 | assets/frames/QIsd7ceYhNM/00861.webp | d4707375968b37caf81cb1ba471368b82a36fe6be4e39fdc756016477c0886b6 |
| 876 | assets/frames/QIsd7ceYhNM/00876.webp | f0c4d4784972c1ce1dc6a1accbf3ae4be68da28fb0fcc49edf078b9c41828a3e |
| 1004 | assets/frames/QIsd7ceYhNM/01004.webp | 5fff3edb47451e0a112716c8fa41a40a8b885ec348718cb7c249a7e6ef1bf390 |
| 1024 | assets/frames/QIsd7ceYhNM/01024.webp | 914160908b1bfa896eb75595601aa732c6568dd8f101a960488262dc8ff6b5c0 |

145 秒核對連續 outer update；450 秒核對旋轉 task；479 秒核對當年 baseline；850／861 秒核對 functional BN 與 Conv4；876 秒核對 repeat_interleave；1004 秒核對測試資料與原 Markdown 的 query 誤字；1024 秒核對小寫 id,class 與 enumerate 輸出。

另外四張均已實際顯示閱讀：

- assets/slides/ml2021-hw15/notebook-maml-algorithm.png，dd70e6c35f43544e92eb36960a8bb9f2ff0fd0cfdfa4a4d12e52ccfb4c06ba35。Algorithm 2 第7行為快權重，第10行對原參數求 meta-gradient。
- experiments/output/meta-learning-workshop/real-episode.png，a1eaeed69493308b3cbc391b85a9a92721b2721cbe5b0b21e6c649faef77f7d1。五類各自的 support/query 與類別順序。
- experiments/output/meta-learning-workshop/methods-and-adaptation.png，a41702f8dbd70dd64200e5714f1f2102d7589ae2cf869ac9c7230012fde0c3e3。valid CE、同選定 checkpoint 的適應步數、純訓練時間。
- experiments/output/meta-learning-workshop/task-pool-and-batchnorm.png，c97ce6bb28e0f418fcd8c50d56d2e2a73f4b77c5f5ce663472ac06278b06951c。固定預算類別池與相同 query 在不同同伴下的 logits。

## root 原始論文頁段全文

- sources/text/hw15-maml.json，576d22994af84596d366e7525a3c6852e500c30e5ad2d56bba8df48fe0ce0746：PDF 第2–4頁全文，任務／inner-outer／Algorithm 2。
- sources/text/hw15-first-order.json，53cca5d3cc84de599eaf937c33477a0319e3bbc7adf8a8976769b8561d7a35f0：PDF 第2–4、8–10頁全文，FO identity Jacobian、Reptile 更新與 k=1、transductive BN。第9頁 non-transductive 參考以 support 加一張 query 計統計；正文的小實驗則直接標示單張 query 組成。
- sources/text/hw15-anil.json，472590649f59d40c6b9be9fab6db05e7a6efedca0847d43b85aadad1a316c0b3：PDF 第5–6頁全文，feature reuse、ANIL 內層只改 head，outer 仍優化完整 meta-initialization。
- MAML++ 第4–6頁的完整閱讀由作者來源紀錄提供；root 對照正文中 per-step BN、inner LR 與原作業設定的分界。

## 數值、程式與結果覆核分工

math peer：sources/notes/math-cross-meta-learning-workshop-20261110.md
最終 SHA-256：511338a997885f606e02c5e0fbc8ecc5803b956a6751cfbc4962e304cd928325。

math 全讀 624 行主 helper，抽讀指定 10 節高風險正文，完整核對五組訓練更新與 35 組共 700 筆 episode 評估，238 項獨立數值通過，最大絕對差 4.440892098500626e-16。root 已全文讀該 peer 紀錄及最後文字修訂收訖段。

主要核對包括：MAML 兩步梯度 -0.4896、FO -1.36，ANIL feature/head 梯度 3.04/1.71；Conv4 的112261參數；functional BN 的固定 training=True／無 running statistics；五組主要更新預算；valid CE argmin 與 heldout 評估順序；不同 inner steps 使用同一選定 checkpoint。

Adam 由保存狀態及固定下一批梯度獨立閉式計算，下一批 loss 1.2846012115478516，保留／重置 state 的最大參數差 .001794639680857555，與原 float32 實跑差 1.7168631e-10。此 peer 沒有呼叫 optimizer.step，也沒有重跑主要訓練。

root 已完整讀 .qa/meta-learning-workshop-snippet-check.json（10cf41ff75d32e89df36b09f42e5881b4711519dcd1238d5afa065f3f165293e）：12 段展示程式實際串接執行；另1段 functional BN 為呼叫引數摘錄，由完整 functional model 路徑覆核。固定下一步與30列 CSV 檢查通過。最終稿的程式字串未變。

## 整合範圍

本紀錄通過正文／來源圖說／數值 peer／練習題內容關卡。正式 KaTeX、全站 strict build 與桌機／手機實際閱讀檢查另存各自的 render／browser／integration 紀錄。
2021 課表未提供有效助教影片；2022 QIsd7ceYhNM 的全片來源掛回 2022 row。mxqzGwP_Qys 維持原本來源進度。
