# 2019 HW7：PCA、人臉重建與 autoencoder 分群

打開套件最外層的 index.html 可以離線閱讀完整講義。Notebook 與所有實驗檔案位於 assets/labs/ml2019_hw7。

## 執行

在本資料夾安裝 requirements.txt，然後開啟 hw7-follow-along.ipynb。Notebook 已保留全部執行結果。你可以直接更換圖片、保留方向數、配對，觀察數字與圖怎麼變。

    python -m pip install -r requirements.txt
    python pca_lab.py fit
    python cluster_lab.py reference

只讀已附模型：

    python pca_lab.py predict --image data/Aberdeen/1.jpg --output output/1.png
    bash pca.sh data/Aberdeen 1.jpg output/1-reconstruction.jpg
    bash cluster.sh data/cluster-reference results/clustering/ae128/reference-test-case.csv output/prediction.csv

Windows 可在 Git Bash 使用兩支 shell script；也可直接用 pca_lab.py / cluster_lab.py 的 Python CLI。cluster.sh 預設使用 AE128 加 PCA16 whitening。直接分群比較則將 --cluster 指向 results/clustering/ae128/cluster-model.npz。

## 資料與結果

Part A 的 data/Aberdeen 保存原 2019 更新版 415 張 600×600 RGB JPEG。PCA 用全部原像素，先扣每一像素的資料平均，再以 NumPy eig 分解 415×415 Gram matrix，回推出五個 1,080,000 維主方向。results/pca-model.npz 包含平均臉、主方向、所有 singular values；投影運算不使用為顯示而縮放的 eigenface。

Part B 的 reference-images.npz 與 data/cluster-reference 是明確列名的公開練習資料：415 張原 Aberdeen 縮成32×32，加官方 CIFAR-10 data_batch_1 前415張。source_labels 只用於分群完成後的評估。原2019作業是40,000張CelebA/CIFAR-10混合圖，這個830張套件有自己的資料來源和實驗數字。reference-provenance.json 提供全部檔名、原始來源與洗牌順序。

兩個 autoencoder 的 latent 維度為16、128，各訓練45輪、batch64、Adam0.001；seed19，747張訓練、83張驗證。所有830張無標註code都可用於K-means。驗證集以重建MSE選checkpoint。

| 流程 | 逐張來源正確率 | 5,000配對正確率 |
|---|---:|---:|
| PCA32 + KMeans | 87.95% | 78.64% |
| AE16 + KMeans | 96.27% | 92.76% |
| AE128 + KMeans | 93.86% | 88.48% |
| AE128 + PCA16 whitening + KMeans | 98.67% | 97.48% |

逐張正確率將兩個群集名稱整批對齊來源；配對直接比較兩張是否同群。完整模型、參數、曲線、32組重建圖、2D圖、原始JSON與NPZ均在results/clustering。

## 原始來源

- 2019作業頁：https://ntumlta2019.github.io/ml-web-hw7/
- 原31頁投影片：https://docs.google.com/presentation/d/1A_o2m6_bMFtOur660ZpBT162kB5B8DI_iHQaWYUMMQc/edit
- PCA助教程式：https://hackmd.io/nBZQRocKSe204LRdlO5XUQ
- 分群助教程式：https://hackmd.io/9tpCZvCdTGKH2aUwspSSlQ
- 報告七題：https://docs.google.com/document/d/1EkFVGq8g5DIMLD0IMnx8wqF_gGyQjH5INw181JpMDHg/edit
- 原Aberdeen更新版：https://drive.google.com/file/d/1AlvYniZ6bkrCDMOxD1qTi8P3BiAU_7l5/view
- CIFAR-10資料：Alex Krizhevsky、Vinod Nair、Geoffrey Hinton；https://cave.cs.toronto.edu/kriz/cifar.html
- CIFAR-10技術報告：Alex Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009.

原投影片、原TA兩份全文、report與作業頁都放在同一套件的sources目錄。講義保留當年期限、計分與版本；本次執行版本另存runtime-versions.json。
