/* Original worked scenarios connected to the local lecture corpus. */
window.REASONING_CASES = [
  {
    "id": "gradient-step",
    "routeId": "foundations",
    "route": "機器學習基礎",
    "title": "梯度方向對，loss 為何反而變大？",
    "teaser": "用兩步更新，分清學習率太大與梯度算錯。",
    "lessonId": "gradient-optimization",
    "sectionId": "step-size-and-curvature",
    "minutes": 8,
    "stages": [
      {
        "title": "先預測一次更新",
        "scenario": "損失 L(w)=(w−3)²，梯度 g(w)=2(w−3)。從 w=0 開始，以學習率 η=0.75 做一次 w←w−ηg(w)。",
        "fields": [
          {
            "id": "w",
            "label": "更新後的 w",
            "answer": 4.5,
            "tolerance": 0.001,
            "hint": "先在 w=0 算 g，再代入 w−0.75g；梯度為負，這一步的 w 應增加。"
          },
          {
            "id": "loss",
            "label": "更新後的 L(w)",
            "answer": 2.25,
            "tolerance": 0.001,
            "hint": "將更新後的 w 代入 (w−3)²；這裡求的是新參數的損失。"
          }
        ],
        "reasonPrompt": "參數跨過了最佳點，為什麼這一步仍有效？寫出你會一起記錄的兩個量。",
        "derivation": [
          "g(0)=−6，因此 w₁=0−0.75×(−6)=4.5。",
          "L(w₁)=(4.5−3)²=2.25，低於初始的 9。",
          "跨過最小值仍可讓距離縮短；同時追蹤 loss、梯度或參數位移，才看得見這種震盪。"
        ]
      },
      {
        "title": "換一個條件",
        "scenario": "仍從 w=0 開始，把 η 改為 1.2，連續做兩次更新。",
        "fields": [
          {
            "id": "w",
            "label": "第二次更新後的 w",
            "answer": -2.88,
            "tolerance": 0.001,
            "hint": "第二步需在 w₁ 重新計算 2(w₁−3)，再從 w₁ 減去 1.2 倍梯度。"
          },
          {
            "id": "loss",
            "label": "第二次更新後的 L(w)",
            "answer": 34.5744,
            "tolerance": 0.001,
            "hint": "用第二次更新後的 w₂ 計算 (w₂−3)²；先求與 3 的距離，再平方。"
          }
        ],
        "reasonPrompt": "用 e=w−3 推出 e 的更新倍率。什麼學習率範圍會收斂？",
        "derivation": [
          "第一步 w₁=7.2；第二步梯度為 8.4，w₂=7.2−1.2×8.4=−2.88。",
          "L(w₂)=(−5.88)²=34.5744。",
          "eₜ₊₁=(1−2η)eₜ。要讓 |1−2η|<1，需 0<η<1。η=1.2 的誤差倍率為 −1.4，震盪且放大。"
        ]
      }
    ]
  },
  {
    "id": "pca-units",
    "routeId": "linear-algebra",
    "route": "線性代數",
    "title": "只換單位，PCA 為何換了方向？",
    "teaser": "追蹤縮放後的變異與重建誤差，找出前處理的影響。",
    "lessonId": "pca",
    "sectionId": "eigen-solution",
    "minutes": 10,
    "stages": [
      {
        "title": "壓到一個維度",
        "scenario": "資料已中心化，協方差矩陣為 diag(9,1)。PCA 只保留一個主成分。測試點 x=(3,1)。重建誤差定義為 ‖x−x̂‖²。",
        "fields": [
          {
            "id": "variance",
            "label": "保留的變異比例",
            "unit": "%",
            "answer": 90,
            "tolerance": 0.01,
            "hint": "最大特徵值除以全部特徵值之和，再乘以 100 轉成百分比。"
          },
          {
            "id": "error",
            "label": "測試點重建平方誤差",
            "answer": 1,
            "tolerance": 0.001,
            "hint": "保留第一座標軸時，重建點的第二座標為 0；平方誤差來自被丟掉的座標。"
          }
        ],
        "reasonPrompt": "哪個特徵被保留？為什麼「保留 90% 變異」與這一筆點的誤差不是同一個數字？",
        "derivation": [
          "最大特徵值為 9，主方向是第一座標軸。",
          "保留變異比例為 9/(9+1)=90%。",
          "x̂=(3,0)，所以平方誤差為 0²+1²=1。"
        ]
      },
      {
        "title": "把第二欄放大四倍",
        "scenario": "只把第二個特徵乘以 4，不做標準化。新的協方差是 diag(9,16)，同一測試點的座標成為 (3,4)。重新訓練一維 PCA。",
        "fields": [
          {
            "id": "variance",
            "label": "保留的變異比例",
            "unit": "%",
            "answer": 64,
            "tolerance": 0.01,
            "hint": "第二軸變異已變成 16；用新的最大特徵值除以 9+16，再轉成百分比。"
          },
          {
            "id": "error",
            "label": "新座標中的重建平方誤差",
            "answer": 9,
            "tolerance": 0.001,
            "hint": "新的主方向是第二軸；將 (3,4) 投影到這條軸後，再計算被丟掉座標的平方。"
          }
        ],
        "reasonPrompt": "你的任務若重視原始單位的誤差，會先標準化，還是保留尺度？說明取捨。",
        "derivation": [
          "特徵乘以 4，變異會乘以 4²，第二軸的變異變成 16。",
          "新的主方向是第二軸，保留 16/25=64% 變異。",
          "x̂=(0,4)，誤差為 3²=9。前處理尺度決定了 PCA 優先保留的方向。"
        ]
      }
    ]
  },
  {
    "id": "attention-mask",
    "routeId": "local-llm",
    "route": "語言模型與推論",
    "title": "遮住一個 token，輸出會怎樣？",
    "teaser": "親手改動注意力分數，驗證 softmax 與遮罩放置位置。",
    "lessonId": "attention-basics",
    "sectionId": "scores",
    "minutes": 8,
    "stages": [
      {
        "title": "算出這個 query 讀到的內容",
        "scenario": "已縮放的 attention logits 為 [0, ln(3)]，對應的一維 values 為 [2,6]。對 logits 做 softmax，再加權 values。",
        "fields": [
          {
            "id": "weight",
            "label": "第二個 token 的權重",
            "answer": 0.75,
            "tolerance": 0.001,
            "hint": "對 logits 取指數後再正規化：第二項為 exp(ln 3)，分母需包含 exp(0)。"
          },
          {
            "id": "output",
            "label": "輸出值",
            "answer": 5,
            "tolerance": 0.001,
            "hint": "先取得兩個加總為 1 的權重，再分別乘以 values 2 與 6 後相加。"
          }
        ],
        "reasonPrompt": "如果把兩個 logits 同時加上 100，結果會如何？說明運算中的抵消。",
        "derivation": [
          "exp(0)=1，exp(ln 3)=3，softmax 權重為 [1/4,3/4]。",
          "輸出為 (1/4)×2+(3/4)×6=5。",
          "共同加上的常數會在分子與分母相消；穩定 softmax 可先減去最大 logit。"
        ]
      },
      {
        "title": "排除第二個 token",
        "scenario": "第二個 token 是 padding。正確做法是在 softmax 前將其 logit 設為 −∞。另一個實作先算原來的 softmax，再把第二個權重改成 0，沒有重新正規化。",
        "fields": [
          {
            "id": "masked",
            "label": "正確遮罩的輸出",
            "answer": 2,
            "tolerance": 0.001,
            "hint": "在 softmax 前排除第二個 token 後，第一個 token 的權重會成為 1。"
          },
          {
            "id": "wrong",
            "label": "未重新正規化的輸出",
            "answer": 0.5,
            "tolerance": 0.001,
            "hint": "這個實作保留第一個 token 原本的 1/4 權重；直接乘以它的 value 2。"
          }
        ],
        "reasonPrompt": "寫出一個單元測試條件，能抓出這個 padding bug。",
        "derivation": [
          "softmax([0,−∞])=[1,0]，正確輸出為 2。",
          "先 softmax 後歸零得到 [1/4,0]，輸出為 0.5。",
          "只要還有有效 token，正確的權重總和應為 1；單一有效 token 的輸出應等於它的 value。"
        ]
      }
    ]
  },
  {
    "id": "batch-weighting",
    "routeId": "train-small-model",
    "route": "模型訓練與調整",
    "title": "最後一個小 batch，偷偷改了你的梯度",
    "teaser": "一次更新算到參數，檢查梯度累積是否等價。",
    "lessonId": "pytorch-training-loop",
    "sectionId": "one-batch",
    "minutes": 9,
    "stages": [
      {
        "title": "合成一個大 batch",
        "scenario": "兩個 microbatch 的樣本數為 3 與 1，各自的平均梯度為 2 與 8；都在同一組參數上計算。總損失是四筆樣本的平均。參數 w=10，以 SGD、η=0.1 更新一次。",
        "fields": [
          {
            "id": "gradient",
            "label": "四筆樣本的平均梯度",
            "answer": 3.5,
            "tolerance": 0.001,
            "hint": "先以樣本數 3、1 將各批平均梯度還原成總和，再除以全部 4 筆樣本。"
          },
          {
            "id": "w",
            "label": "更新後的 w",
            "answer": 9.65,
            "tolerance": 0.001,
            "hint": "從 10 減去 0.1 倍的合併平均梯度；這題只做一次參數更新。"
          }
        ],
        "reasonPrompt": "把兩個 batch 的 mean loss 直接相加再除以 2，會讓哪個 batch 的樣本被放大？",
        "derivation": [
          "總梯度是 (3×2+1×8)/4=3.5。",
          "w_new=10−0.1×3.5=9.65。",
          "直接平均兩個 batch mean 得到 5；只有一筆的 batch 被賦予一半權重，原本應為四分之一。"
        ]
      },
      {
        "title": "交換 batch 大小",
        "scenario": "平均梯度仍為 2 與 8，但樣本數變成 1 與 3。仍從 w=10 出發，只更新一次。",
        "fields": [
          {
            "id": "gradient",
            "label": "四筆樣本的平均梯度",
            "answer": 6.5,
            "tolerance": 0.001,
            "hint": "梯度 2 現在代表 1 筆，梯度 8 代表 3 筆；按新樣本數加權後除以 4。"
          },
          {
            "id": "w",
            "label": "更新後的 w",
            "answer": 9.35,
            "tolerance": 0.001,
            "hint": "使用交換 batch 大小後的合併平均梯度，從原本的 w=10 做一次 SGD 更新。"
          }
        ],
        "reasonPrompt": "你會如何修改 gradient accumulation loop，讓不等長 batch 與完整 batch 一致？",
        "derivation": [
          "g=(1×2+3×8)/4=6.5。",
          "w_new=10−0.1×6.5=9.35。",
          "累積各 batch 的 summed loss，最後除以總樣本數；或讓各 mean loss 乘上 batch_size/total_size。所有梯度累積完才 step。"
        ]
      }
    ]
  },
  {
    "id": "retrieval-ranking",
    "routeId": "coding-agent",
    "route": "Agent、RAG 與評估",
    "title": "重排分數上升，真的找回更多證據了嗎？",
    "teaser": "分開檢驗證據覆蓋與排序，選對下一個實驗。",
    "lessonId": "rag-workshop",
    "sectionId": "find-evidence",
    "minutes": 10,
    "stages": [
      {
        "title": "讀懂一次檢索",
        "scenario": "某查詢共有 4 個相關段落。系統回傳 4 個不重複段落，其相關性按排名為 [0,1,0,1]。Precision@4=命中的相關數/4；Recall@4=命中的相關數/全部相關數；RR=1/第一個相關結果的排名。",
        "fields": [
          {
            "id": "precision",
            "label": "Precision@4",
            "answer": 0.5,
            "tolerance": 0.001,
            "hint": "數出回傳清單中的相關段落，再除以回傳的 4 個段落。"
          },
          {
            "id": "recall",
            "label": "Recall@4",
            "answer": 0.5,
            "tolerance": 0.001,
            "hint": "分子是已命中的相關段落數，分母是查詢全部 4 個相關段落。"
          },
          {
            "id": "rr",
            "label": "Reciprocal Rank（RR）",
            "answer": 0.5,
            "tolerance": 0.001,
            "hint": "第一個 1 出現在第 2 名；RR 取該排名的倒數。"
          }
        ],
        "reasonPrompt": "若答案需要的證據正好不在這四段，你要先改生成模型，還是檢索候選？請說出可測試的判斷。",
        "derivation": [
          "命中 2 個相關段落，所以 Precision@4=2/4=0.5。",
          "全部相關段落為 4，所以 Recall@4=2/4=0.5。",
          "第一個相關結果在第 2 名，RR=1/2=0.5。"
        ]
      },
      {
        "title": "只改重排器",
        "scenario": "重排器沒有加入或移除任何段落，將相關性次序改為 [1,1,0,0]。",
        "fields": [
          {
            "id": "recall",
            "label": "新的 Recall@4",
            "answer": 0.5,
            "tolerance": 0.001,
            "hint": "重排沒有改變候選成員；命中的相關數與全部相關數都維持原值。"
          },
          {
            "id": "rr",
            "label": "新的 RR",
            "answer": 1,
            "tolerance": 0.001,
            "hint": "重排後第一個 1 出現在第 1 名；用這個新排名計算倒數。"
          }
        ],
        "reasonPrompt": "這次改動改善了什麼？下一次實驗要記錄哪個指標，才能知道缺失證據有沒有補回？",
        "derivation": [
          "候選集合沒變，命中的相關數仍為 2，因此 Recall@4 仍是 0.5。",
          "第一個結果已相關，所以 RR=1。",
          "排序改善讓已找回的證據更早出現；擴大候選或改查詢時，追蹤證據 Recall，並檢查實際回答所需片段。"
        ]
      }
    ]
  },
  {
    "id": "diffusion-error",
    "routeId": "generation",
    "route": "影像生成",
    "title": "同樣的噪聲預測誤差，哪一步更危險？",
    "teaser": "把 ε 的偏差追到 x₀，理解訊噪比如何放大誤差。",
    "lessonId": "diffusion-basics",
    "sectionId": "combine-noise",
    "minutes": 10,
    "stages": [
      {
        "title": "加噪再估回原圖",
        "scenario": "單一像素 x₀=2、ε=−1、累積 ᾱ=0.64。加噪 xₜ=√ᾱ x₀+√(1−ᾱ)ε。模型預測 ε̂=−0.5，再用 x̂₀=(xₜ−√(1−ᾱ)ε̂)/√ᾱ 還原。",
        "fields": [
          {
            "id": "xt",
            "label": "加噪後的 xₜ",
            "answer": 1,
            "tolerance": 0.001,
            "hint": "加噪時使用真實 ε=−1；ᾱ 與 1−ᾱ 都先取平方根，再乘上對應的 x₀、ε。"
          },
          {
            "id": "x0",
            "label": "估計的 x̂₀",
            "answer": 1.625,
            "tolerance": 0.001,
            "hint": "還原時使用預測 ε̂=−0.5；從 xₜ 減去 0.6×(−0.5)，最後除以 0.8。"
          }
        ],
        "reasonPrompt": "ε̂ 比真實 ε 大了 0.5，為何 x̂₀ 反而小於 x₀？沿著還原公式說明正負號。",
        "derivation": [
          "√0.64=0.8，√0.36=0.6，因此 xₜ=0.8×2+0.6×(−1)=1。",
          "x̂₀=(1−0.6×(−0.5))/0.8=1.625。",
          "誤差 x̂₀−x₀=−√((1−ᾱ)/ᾱ)×(ε̂−ε)=−0.375。"
        ]
      },
      {
        "title": "訊號更弱時",
        "scenario": "其他值全部相同，改用 ᾱ=0.36，重新加噪並還原。",
        "fields": [
          {
            "id": "xt",
            "label": "新的 xₜ",
            "answer": 0.4,
            "tolerance": 0.001,
            "hint": "ᾱ 改變後重新加噪：訊號係數為 0.6，噪聲係數為 0.8，真實 ε 仍是 −1。"
          },
          {
            "id": "x0",
            "label": "新的 x̂₀",
            "answer": 1.3333333333333333,
            "tolerance": 0.001,
            "hint": "先使用新的 xₜ，再減去 0.8×(−0.5)，最後除以新的訊號係數 0.6。"
          }
        ],
        "reasonPrompt": "推導 x̂₀ 的誤差倍率，解釋為何相同 ε 誤差在不同時間步有不同後果。",
        "derivation": [
          "√0.36=0.6，√0.64=0.8，xₜ=0.6×2+0.8×(−1)=0.4。",
          "x̂₀=(0.4−0.8×(−0.5))/0.6=4/3。",
          "ε 誤差倍率從 0.6/0.8=0.75 增為 0.8/0.6≈1.333；本例的像素誤差幅度從 0.375 增為約 0.667。"
        ]
      }
    ]
  },
  {
    "id": "ctc-paths",
    "routeId": "speech",
    "route": "語音與語言",
    "title": "每一幀最可能空白，整句卻最可能有字",
    "teaser": "列出 CTC 對齊路徑，找出 greedy 解碼錯過的機率。",
    "lessonId": "asr-ctc-transducers-2020",
    "sectionId": "sum-valid-alignments",
    "minutes": 10,
    "stages": [
      {
        "title": "兩幀的所有可能",
        "scenario": "每幀只有 blank 與 A，機率各為 0.6 與 0.4；路徑機率為各幀相乘。CTC 先合併連續重複符號，再移除 blank。考慮兩幀。",
        "fields": [
          {
            "id": "a",
            "label": "輸出文字 A 的總機率",
            "answer": 0.64,
            "tolerance": 0.001,
            "hint": "把 A,A、A,blank、blank,A 三條路徑的機率相加；每條路徑內各幀相乘。"
          },
          {
            "id": "empty",
            "label": "輸出空字串的機率",
            "answer": 0.36,
            "tolerance": 0.001,
            "hint": "空字串需要兩幀都是 blank；將兩個 0.6 相乘。"
          }
        ],
        "reasonPrompt": "逐幀取最大機率會輸出什麼？為何那個結果與總機率最高的文字不同？",
        "derivation": [
          "A,A；A,blank；blank,A 都收斂成文字 A。",
          "總機率為 0.4²+0.4×0.6+0.6×0.4=0.64。",
          "blank,blank 的機率為 0.6²=0.36。Greedy 選它，但文字 A 收集了三條路徑的機率。"
        ]
      },
      {
        "title": "讓同一個字出現兩次",
        "scenario": "改成三幀，逐幀機率保持一樣。目標是文字 AA，兩個 A 都要保留。",
        "fields": [
          {
            "id": "aa",
            "label": "輸出 AA 的總機率",
            "answer": 0.096,
            "tolerance": 0.0001,
            "hint": "兩個 A 需要 blank 隔開才會保留；三幀中列出這條路徑，再將各幀機率相乘。"
          },
          {
            "id": "a",
            "label": "輸出單一 A 的總機率",
            "answer": 0.688,
            "tolerance": 0.001,
            "hint": "1−0.6³=0.784 包含 A 與 AA；再扣除 A,blank,A 的機率，求只輸出單一 A 的機率。"
          }
        ],
        "reasonPrompt": "A,A,A 為什麼不是 AA？請寫出所有能得到 AA 的三幀路徑。",
        "derivation": [
          "三幀中只有 A,blank,A 能得到 AA，其機率為 0.4×0.6×0.4=0.096。",
          "空字串機率為 0.6³=0.216。三幀只可能輸出空字串、A、AA。",
          "所以 P(A)=1−0.216−0.096=0.688；A,A,A 會先合併成一個 A。"
        ]
      }
    ]
  },
  {
    "id": "terminal-bootstrap",
    "routeId": "reinforcement",
    "route": "強化學習",
    "title": "回合已經結束，還把未來分數加進去？",
    "teaser": "一個終止旗標，讓同一筆轉移的 TD 目標完全不同。",
    "lessonId": "q-learning-dqn-2018",
    "sectionId": "temporal-difference-target",
    "minutes": 8,
    "stages": [
      {
        "title": "正常走到下一狀態",
        "scenario": "Q(s,a)=5，即時獎勵 r=2，γ=0.9，下一狀態最大 Q=8。這一步尚未到達終止狀態。目標 y=r+γ max Q(s′,a′)，以 η=0.25 做表格式 Q←Q+η(y−Q)。",
        "fields": [
          {
            "id": "target",
            "label": "TD 目標 y",
            "answer": 9.2,
            "tolerance": 0.001,
            "hint": "尚未終止時，目標是即時獎勵加上 γ 倍下一狀態最大 Q；折扣係數用 0.9。"
          },
          {
            "id": "q",
            "label": "更新後的 Q",
            "answer": 6.05,
            "tolerance": 0.001,
            "hint": "從原本 Q=5 出發，加上 0.25 倍的 TD error（y−5）；更新只向目標移動一部分。"
          }
        ],
        "reasonPrompt": "你會在 replay buffer 保存哪些資訊，才能在訓練時重建正確目標？",
        "derivation": [
          "y=2+0.9×8=9.2。",
          "TD error=9.2−5=4.2，Q_new=5+0.25×4.2=6.05。",
          "保存狀態、動作、獎勵、下一狀態及是否真正終止，才能決定是否 bootstrap。"
        ]
      },
      {
        "title": "改成真正的終止狀態",
        "scenario": "相同數字，但這一步已到達任務的真正終止狀態。終止後回報定義為 0。",
        "fields": [
          {
            "id": "target",
            "label": "終止時的 y",
            "answer": 2,
            "tolerance": 0.001,
            "hint": "真正終止後的未來回報定義為 0，目標只留下這一步的即時獎勵。"
          },
          {
            "id": "q",
            "label": "更新後的 Q",
            "answer": 4.25,
            "tolerance": 0.001,
            "hint": "用終止時的目標計算 y−5，再乘以 0.25 加回舊 Q；終止旗標不會直接把 Q 歸零。"
          }
        ],
        "reasonPrompt": "若只是資料收集到時間上限，而任務本身仍可繼續，你會如何處理 bootstrap？寫出採用的任務定義。",
        "derivation": [
          "真正終止時，未來回報為 0，y=r=2。",
          "Q_new=5+0.25×(2−5)=4.25。",
          "對持續任務的外部時間截斷，保留下一狀態價值；若剩餘時間本來就是有限任務的狀態與終止條件，依該任務處理。"
        ]
      }
    ]
  },
  {
    "id": "paired-evidence",
    "routeId": "research-engineering",
    "route": "研究與工程實作",
    "title": "同樣多答對四題，證據強度一樣嗎？",
    "teaser": "從逐題差值算標準誤，讓模型選擇有可追溯依據。",
    "lessonId": "research-uncertainty-and-selection",
    "sectionId": "paired",
    "minutes": 12,
    "stages": [
      {
        "title": "保留配對結果",
        "scenario": "同一批 N=100 題，模型 B 相較 A 救回 10 題、改錯 6 題，其他相同。每題差值 dᵢ 為 +1、−1 或 0。平均差 d̄=(救回−改錯)/N；樣本標準誤 SE=√[(救回+改錯−N d̄²)/(N(N−1))]。",
        "fields": [
          {
            "id": "delta",
            "label": "平均準確率改善",
            "unit": "百分點",
            "answer": 4,
            "tolerance": 0.001,
            "hint": "以救回 10 題減去改錯 6 題，除以 100 題，再乘以 100 轉成百分點。"
          },
          {
            "id": "se",
            "label": "標準誤",
            "unit": "百分點",
            "answer": 4,
            "tolerance": 0.001,
            "hint": "公式中代入 d̄=0.04、救回＋改錯=16；開根號後才乘以 100 轉成百分點。"
          }
        ],
        "reasonPrompt": "若只保留 A、B 兩個總分，你會失去哪一項對判斷改善有用的資訊？",
        "derivation": [
          "平均差為 (10−6)/100=0.04，即 4 個百分點。",
          "SE=√[(16−100×0.04²)/(100×99)]=0.04，即 4 個百分點。",
          "救回與改錯共有 16 題，決定配對差值的變異。總分相同的改善可能有不同的逐題變異。"
        ]
      },
      {
        "title": "換成較一致的改善",
        "scenario": "另一個候選模型在同樣 100 題救回 4 題、改錯 0 題，其餘相同。沿用相同的配對公式。",
        "fields": [
          {
            "id": "delta",
            "label": "平均準確率改善",
            "unit": "百分點",
            "answer": 4,
            "tolerance": 0.001,
            "hint": "淨改善是救回 4 題減去改錯 0 題；除以題數後，再轉成百分點。"
          },
          {
            "id": "se",
            "label": "標準誤",
            "unit": "百分點",
            "answer": 1.9694638556693238,
            "tolerance": 0.01,
            "hint": "這次救回＋改錯=4，d̄ 仍為 0.04；分子需扣掉 100×0.04²，再除以 100×99、開根號並轉成百分點。"
          }
        ],
        "reasonPrompt": "你下一步會追加哪些獨立資料或訓練種子？指出這 100 題中是否有群組相關，會如何重抽。",
        "derivation": [
          "平均差仍為 4/100=0.04，即 4 個百分點。",
          "SE=√[(4−0.16)/9900]≈0.019695，即約 1.9695 個百分點。",
          "淨改善相同，第二個候選的配對差異較一致。本公式的樣本單位是獨立題目；同一使用者或文件的相關題應以群組重抽。"
        ]
      }
    ]
  },
  {
    "id": "loaded-divider",
    "routeId": "circuits",
    "route": "電路學",
    "title": "接上量測裝置，分壓為何掉了？",
    "teaser": "用節點電流追出負載效應，預測實際量測值。",
    "lessonId": "circuit-node-analysis-2014",
    "sectionId": "currents-from-potentials",
    "minutes": 9,
    "stages": [
      {
        "title": "未加負載的分壓器",
        "scenario": "12 V 理想電壓源經 2 kΩ 電阻連到節點 V，節點再經 4 kΩ 接地。電源地與節點參考地相同。",
        "fields": [
          {
            "id": "voltage",
            "label": "節點 V",
            "unit": "V",
            "answer": 8,
            "tolerance": 0.001,
            "hint": "用 (12−V)/2=V/4 寫電流平衡；電阻以 kΩ 代入時，兩側電流的單位都是 mA。"
          },
          {
            "id": "current",
            "label": "由電源流出的電流",
            "unit": "mA",
            "answer": 2,
            "tolerance": 0.001,
            "hint": "電源電流流經上方 2 kΩ，使用兩端電壓差 (12−V) 除以 2；結果為 mA。"
          }
        ],
        "reasonPrompt": "不背分壓公式，直接寫出節點的 KCL，標明電流方向。",
        "derivation": [
          "取流出節點為正：(V−12)/2k+V/4k=0。",
          "乘以 4k 後得 2(V−12)+V=0，因此 V=8 V。",
          "電源電流=(12−8)/2k=2 mA。"
        ]
      },
      {
        "title": "接上輸入阻抗有限的裝置",
        "scenario": "裝置輸入阻抗為 4 kΩ，接在節點 V 與地之間。原有兩個電阻仍保留。",
        "fields": [
          {
            "id": "voltage",
            "label": "接上裝置後的 V",
            "unit": "V",
            "answer": 6,
            "tolerance": 0.001,
            "hint": "原有 4 kΩ 與裝置的 4 kΩ 並聯，先求下方等效電阻，再與上方 2 kΩ 分壓。"
          },
          {
            "id": "current",
            "label": "由電源流出的總電流",
            "unit": "mA",
            "answer": 3,
            "tolerance": 0.001,
            "hint": "總電流流經上方 2 kΩ；以新的節點電壓算 (12−V)/2，也可把下方兩條支路電流相加。"
          }
        ],
        "reasonPrompt": "若希望量測幾乎不影響這個節點，裝置的輸入阻抗應往哪個方向改？用 KCL 解釋。",
        "derivation": [
          "下方兩個 4k 並聯，等效為 2k。",
          "節點方程：(V−12)/2k+V/4k+V/4k=0，因此 V=6 V。",
          "總電流=(12−6)/2k=3 mA。提高裝置輸入阻抗可減少新增支路電流。"
        ]
      }
    ]
  }
];
