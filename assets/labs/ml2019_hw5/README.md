# 2019 HW5：從輸入梯度到能存成PNG的對抗圖片

先打開離線包根目錄的 index.html。講義沿29頁原作業、五題report、原200張圖片與三篇方法論文，逐式說明FGSM、BIM、MI-FGSM、雙proxy、機率圖與平滑防禦。

## 重跑

在這個資料夾安裝 requirements.txt，開啟 hw5-follow-along.ipynb。Notebook已執行8格程式，包含三格像素手算、三張原圖的真實梯度、分類機率、完整200張的指標重算、平滑與PNG/tgz輸出。

    python -m pip install -r requirements.txt
    jupyter notebook hw5-follow-along.ipynb
    bash hw5_fgsm.sh data/images output/fgsm
    bash hw5_best.sh data/images output/best

完整12組攻擊與兩種filter：

    python attack_lab.py experiment --out my-results

只產生某個設定的圖片：

    python attack_lab.py export --input data/images --output output/custom --config results/best-config.json

程式自動使用可用的CUDA，亦可加 --device cpu。模型權重已放在 models；原200張224×224 RGB圖片、categories.csv與labels.csv在 data。

## 這次實驗的設定

DenseNet121與ResNet50提供梯度，DenseNet169在改圖完成後做本地評估。三個模型都使用torchvision ImageNet1K V1固定權重，RGB像素除以255，mean/std正規化在模型forward內。原224×224圖片保留尺寸與構圖。

FGSM選DenseNet121、ε16；best選雙proxy平均logits的MI-FGSM、ε8、10步、α0.8、μ1。兩者的平均L∞為16、8；本地目標全200張誤判率68%、88.5%；固定原本答對183張的ASR為119/183、160/183。

所有指標先round成uint8 PNG後才計算。results/results.json保存12組完整結果，results/logits.npz保存各模型與所有方法的logits，results/attack-traces.json保存各批每步損失與擾動距離。每組均使用全200張。

## 檔案

- attack_lab.py：完整攻擊與評估程式。
- hw5_fgsm.sh、hw5_best.sh：原作業兩個路徑參數的介面。
- results/fgsm-config.json、results/best-config.json：已選定的設定。
- results/fgsm、results/best：各200張實際PNG。
- results/fgsm-images.tgz、results/best-images.tgz：各200張PNG直接位於壓縮檔根目錄。
- results/example-probabilities.json：三張例圖的前後top3、正確類別機率及照片出處。
- results/*png：ε曲線、轉移矩陣、三張圖、機率圖與防禦比較。
- models：三個公開權重；原網址在model-provenance.json。
- original-data.npz：原圖、標籤、檔名的方便載入版。
- data-provenance.json：原Google Drive來源、資料形狀與原授權欄位。
- runtime-versions.json：本次實際執行版本。

三張範例圖片保留照片作者與CC BY 2.0連結；全部200張的作者、原網址及授權在原labels.csv。攻擊圖為本配套的像素修改版本。

## 原作業

原投影片、report題目、官方GitHub頁和三篇方法論文隨離線包保存於 sources。原HW5的候選架構、禁止使用現成attack套件、JudgeBoi上傳、2019期限及評分，均在reader後段逐項整理。實驗表格使用上面列明的本地DenseNet169。
