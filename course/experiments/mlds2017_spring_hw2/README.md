# 2017 春季 HW2：影片描述跟做包

先執行推論，再打開 companion.ipynb，沿著特徵、兩層 LSTM、attention、訓練和 BLEU 看完整流程。

## 執行

本包已在 Windows、Python 3.12.14、TensorFlow 2.16.1、CPU 上完整執行。使用 Python 3.12 的環境，在這個資料夾執行：

    python -m pip install -r requirements.txt
    python infer.py data/testing_id.txt data/features
    python run_notebook.py

產生的 output.json 包含 50 支公開測試影片，欄位為 caption、id。原作業的 shell 形式也有保留：

    bash run.sh data/testing_id.txt data/features

run.sh 使用目前環境的 python。模型已包含在 weights，推論會載入 attention-best.weights.h5。

要重新訓練、評分及畫圖：

    python train.py --epochs 100
    python evaluate.py
    python plots.py

兩個模型各做 100 輪、400 次更新。每輪對 64 支影片各抽一句描述；驗證使用 16 支影片。train.py 會保存最佳與最後權重，evaluate.py 再處理原始全部 50 支公開測試影片。core.py 預設使用兩個 TensorFlow CPU 執行緒。

## Notebook 會帶你做什麼

companion.ipynb 保留 16 個 code cells 的完整執行結果：讀取真實特徵、整理 BOS/EOS/PAD、逐步與整段 forward 對照、LSTM/attention 小數值例子、兩個模型各 100 輪訓練、全部測試與控制組、三支原始影片、scheduled-sampling 輸入路徑、一次真正的 GradientTape 參數更新、九張實算圖、逐字解碼與 CLI。

run_notebook.py 使用目前的 Python 執行全部 cells，將輸出存成 companion.executed.ipynb。預設會重新訓練兩個 100 輪模型並重做評分；只想先看保存權重的輸出，執行 infer.py 即可。要單獨重跑接線、梯度與一步訓練，用 python mechanics.py。

## 資料

原始來源：
https://speech.ee.ntu.edu.tw/~yangchiyi/MLDS_hw2/MLDS_hw2_data.tar.gz

原包為 2017 版本，有 1,450 支訓練影片與 50 支公開測試影片。原標籤共 24,232 與 840 句。本包固定 seed 20170324，使用 64 支訓練、16 支驗證與全部 50 支公開測試。

- data/dataset.json：ID 切分、全部選用影片的原參考句、527 項詞表與建立規則。
- data/features：130 份 80×4096 特徵，原 float64 轉為 float32。
- data/videos：三支講義示範的原始 AVI。
- original：原始訓練／公開標籤、ID 清單與 bleu_eval.py。
- figures：實算圖與三張各含 12 幀的原片連續圖。
- frames：36 個原始畫面，保留影片 ID 和畫面次序。
- outputs：每輪訓練、完整逐影片預測、每個 reference 的分數、控制組與 attention 權重。
- weights：S2VT／attention 各一份最佳與最後權重。

詞表只讀訓練 split，普通詞至少出現兩次。文字 tokenizer 轉小寫、保留詞內 apostrophe；評分保留原 scorer 的空白切詞及標點行為。

## 模型

兩層 LSTM 各有自己的權重，同一層在編碼和解碼兩段重用。影片投影 64 維、文字 embedding 64 維、hidden size 96。編碼讀 80 格，解碼再接最多 29 步。第一層在解碼時持續吃投影空間零向量。

attention 版本使用 Luong general global attention，memory 為第一層的 80 個編碼狀態，query 為第二層目前狀態；context 與 query 串接後用 tanh 融合，再產生詞表分布。

完整的 100 輪訓練採 teacher forcing。scheduled_inputs() 固定訓練後權重，比較三條輸入路徑；mechanics.py 的 scheduled_training_step() 另載入 attention 模型，取八支訓練影片，做一次 teacher probability 0.5 的參數更新。該步更新留在模型物件內，保存的四份 h5 仍對應原訓練結果。

## 評分讀法

原 bleu_eval.py 的 CLI 接收單一候選與單一參考句。本包的 caption_average 定義為：每支影片先對所有 references 的單句 BLEU-1 取平均，再對影片等權平均。

joint_multireference 另算多參考最大 clipped count 與最近參考長度。兩欄並列，方便查看聚合方式造成的差異。7,560 個非空候選／參考配對已和原函式逐對比較，差異為零。

本次公開結果：

| 方法 | Caption average | Joint multi-reference |
|---|---:|---:|
| 固定訓練常見句 | 0.277421 | 0.599751 |
| S2VT greedy | 0.268659 | 0.580748 |
| Attention greedy | 0.270204 | 0.577192 |
| Attention beam 3 | 0.270086 | 0.594901 |
| Beam 3，長度 alpha=0.6 | 0.271192 | 0.584701 |

固定句是 a man is playing a flute。S2VT 有 44/50 支輸出 a man is playing a unk，attention 有 29/50。先看 outputs/evaluation.json 的實際句子，再和原影片對照。

## 原作業與論文

- 原投影片：https://docs.google.com/presentation/d/1OtD_BD6_Ljvr3aqLjHnnNX_h55BirD3cxhExq9wySmI/edit
- S2VT：https://www.cs.utexas.edu/users/ml/papers/venugopalan.iccv15.pdf
- 原 attention 圖：https://arxiv.org/abs/1509.06664v4
- Luong attention：https://aclanthology.org/D15-1166/
- Scheduled Sampling：https://arxiv.org/abs/1506.03099
- BLEU：https://aclanthology.org/P02-1040/

原 2017 作業要求 TensorFlow r1.0、master 與 best 兩個分支、四頁中文報告。master 的模型範圍是 S2S with attention。資料限原提供版本，預訓練 word embedding 可用並要註明來源。完整原規則及數值例子見網頁講義；report-template.md 可直接填寫。
