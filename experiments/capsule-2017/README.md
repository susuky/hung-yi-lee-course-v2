# Capsule 2017 實驗

本資料夾保存課堂的三種 coupling 比較：uniform、static、dynamic，各 3 個 seed；另外有 seed 20171116 的 dynamic 無重建模型。10 組均完成 20 epochs，不需重新訓練即可讀取結果、載入權重重建。

## 使用

解壓縮後保留 experiments、assets、notebooks 的相對位置。以 Python 安裝 NumPy、PyTorch、Matplotlib；執行 notebook 另需 Jupyter。原執行環境使用 CPU 與 2 個 threads，版本會在 notebook 第一格印出。

- 閱讀已執行輸出：notebooks/20261120-capsule2017.ipynb
- 重新分析與畫圖：python experiments/capsule-2017/analyze.py
- 完整重訓：python experiments/capsule-2017/train.py --epochs 20 --threads 2

重訓會重新寫入同名 weights 和 results。若要保留本次實測資料，請先複製資料夾。

## 設定

來源資料檔包含原始MNIST訓練集前10,000張圖與完整10,000張測試圖；訓練部分以seed20171026分為8,000 train、2,000 dev。像素除以255，雙線性縮放28×28到16×16，align_corners=False，無augmentation。20epochs、每epoch63次更新、batch128、Adam0.001、重建係數0.0005乘像素SSE。最後epoch評估test。

MiniCaps：Conv1 1→32,k3；Primary 32→32,k3,stride2；6×6個位置各8組4維capsule，總計288×4；DigitCaps10×8；decoder80→128→256。Uniform/dynamic145,120參數，static148,000。

Dynamic每張圖重置logits，做3輪，softmax沿parent軸，full unroll梯度。Static學全域288×10 logits，所有輸入共用。Uniform每個child均分給10個parent。

## 實測結果

三個seed20171116、20171117、20171118：
- Uniform test accuracy：96.50%、96.52%、96.21%；平均96.410%。
- Static：96.50%、96.51%、96.23%；平均96.413%。
- Dynamic：96.91%、97.08%、96.62%；平均96.870%。
- Dynamic無重建：seed20171116為96.92%。

results/runs.json保存每組計時、參數與指標；*-history.json保存每epoch訓練與dev；*-predictions.npz保存dev/test預測及capsule長度；weights保存實際權重。重建評估reconstruction_sse_true_mask使用真實標籤。analyze.py另畫預測mask，並保存前8個錯誤與逐維perturbation。

## 課堂與論文

- 2017-11-16 Advanced Tips：https://www.youtube.com/watch?v=vVUkEbxltBw
- 2017-11-20 Advanced Tips：https://www.youtube.com/watch?v=eX7CgtabGj4
- 課件：https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171116+171120_Tip.pdf
- Sabour, Frosst, Hinton, Dynamic Routing Between Capsules, v2：https://arxiv.org/abs/1710.09829

本實驗用縮小的16×16單一數字MNIST研究coupling；論文完整架構、affNIST、MultiMNIST的設定與數字另列於講義。

## 資料來源

MNIST 由 Yann LeCun、Corinna Cortes、Christopher Burges 提供。本次資料沿用已保存的 SELU 實驗資料，取自 Keras 公開快取：https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz 。包內資料保留 uint8 的28×28原圖；16×16縮放由train.py載入時執行。
