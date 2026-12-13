# ML2020 HW6：對抗攻擊跟做包

從三張原作業圖片開始，追完輸入梯度、Normalize、PNG 存檔、跨模型轉移與平滑。完整的 200 張測量已放在 results.json，Notebook 會直接讀出每一組分子分母。

## 開始

建議使用 Python 3.12，解壓縮後在這個資料夾執行。CPU 環境：

~~~bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
~~~

開啟 hw6-follow-along.ipynb，選擇上述環境的 Python kernel，由上到下執行。VS Code、JupyterLab 或其他 Notebook 編輯器都能開啟。Notebook 共 25 格、12 格程式；三張快速樣本的結果會寫到 notebook-output/。

模型第一次載入時會從 Torchvision 官方位置下載 VGG16 與 DenseNet121 的 ImageNet V1 權重，後續使用本機快取。若先準備權重：

~~~bash
python -c "from attack import load_model; load_model('vgg16'); load_model('densenet121')"
~~~

## 包內內容

| 檔案 | 用途 |
|---|---|
| hw6-follow-along.ipynb | 三張圖的完整跟做，含已執行輸出 |
| attack.py | 手寫 FGSM、I-FGSM、原碼慣例對照、PNG 與距離計算 |
| run_study.py | 完整 200 張、七設定、兩模型、兩平滑實驗 |
| make_figures.py | 用保存結果重新畫圖 |
| hw6_fgsm.sh / hw6_best.sh | 原作業的兩參數介面 |
| results.json | 本篇完整實測數字，含每張預測與 L∞ |
| data/ | 200 張 224×224 RGB 原圖、labels.csv、categories.csv |
| examples/ | 完整實驗選出的三張 I-FGSM PNG |
| figures/ | 六張可直接用於學習與報告的 PNG／WebP 圖 |
| REPORT_TEMPLATE.md | 原四題報告的欄位、範例與圖表 |

資料來自[原 HW6 公開保存目錄](https://github.com/hansxiao7/ML2020/tree/main/HW6/data)。原片可見的前四筆 OriginId、ImgId、TrueLabel、OriginalURL 已對上；前五張圖也和原 Colab 的既有輸出對上。圖片的來源與授權欄位保留在 labels.csv。

## 產生正式 200 張圖片

現存官方 PDF 第 15 頁採用 **data 根目錄**作第一參數、輸出圖片資料夾作第二參數：

~~~bash
bash hw6_fgsm.sh "./data" "./fgsm output"
bash hw6_best.sh "./data" "./best output"
~~~

shell 預設呼叫 python3。需要指定環境時，設定 HW6_PYTHON，例如 Windows Git Bash：

~~~bash
HW6_PYTHON="C:/path/to/environment/Scripts/python.exe" bash hw6_fgsm.sh "./data" "./fgsm output"
~~~

shell 從自己的位置找 attack.py，資料與輸出依參數指定；路徑可含空白。FGSM 使用 VGG16、CE、8 個色階的一步攻擊。best 範例使用同模型的 I-FGSM，總預算 8、每步 2、四步。

原影片 04:30 的第一參數仍寫圖片目錄；現存 PDF 改成包含 images/ 和 CSV 的 data 目錄。本包採現存 PDF 的介面。

要換模型或參數，直接呼叫 Python：

~~~bash
python attack.py data/images dense-output --labels data/labels.csv --model densenet121 --method fgsm --epsilon 8
python attack.py data/images iter-output --labels data/labels.csv --model vgg16 --method ifgsm --epsilon 8 --alpha 2 --steps 4 --archive images.tgz
~~~

epsilon、alpha 都以 PNG 的 0–255 色階表示。攻擊函式收到 [0,1] RGB 張量，Normalize 在模型內部。PNG 寫出前 clamp、round 成 uint8；重新讀回後才計算本文的分類率。

## 完整重跑與重畫

~~~bash
python run_study.py --data data --output full-study --threads 4 --batch-size 4
python make_figures.py
~~~

第二行直接使用包內保存的 results.json、examples/ 和 data/，重畫到 figures/。若要畫剛重跑的數字：

~~~bash
python make_figures.py --results full-study/results.json --png full-study/png/vgg16-ifgsm-8 --data data --output new-figures
~~~

200 張完整研究的工作包括七組產圖、兩模型評分與平滑，這次約 1001.15 秒。每支繳交 shell 只產一組；CPU 四執行緒、batch 4、權重已快取時，FGSM 為 75.23 秒、I-FGSM 為 271.78 秒。原作業每支程式時限為 300 秒。

## 先看這幾個結果

VGG16 原圖答對 173/200，DenseNet121 答對 185/200。下表的錯誤率全部使用磁碟上的 PNG：

| 產圖方法 | VGG16 錯誤 | DenseNet121 錯誤 | 平均 L∞ |
|---|---:|---:|---:|
| VGG16 FGSM 2 | 195/200 | 39/200 | 2 |
| VGG16 FGSM 6 | 198/200 | 74/200 | 6 |
| VGG16 FGSM 8 | 197/200 | 92/200 | 8 |
| VGG16 I-FGSM 8，4×2 | 199/200 | 75/200 | 8 |
| DenseNet121 FGSM 8 | 118/200 | 192/200 | 8 |

四步攻擊在來源 VGG16 上多改錯兩張，轉到 DenseNet121 卻少改錯十七張。選方法時要先決定評估哪個模型。

原 Colab 的 NLLLoss 直接吃 logits，ε 用標準化座標，且先跳過原圖答錯者。本次照這個慣例得到浮點 accuracy：ε=.1 是 6/200，ε=.01 是 54/200，對上官方保存輸出。存 PNG 後，小步長那組變成 30/200；約 .58 個色階的改動被 round 成 1，輸入因此變了。

全體錯誤率和條件式攻擊成功率使用不同分母：

- 全體錯誤率：攻擊後答錯張數 / 200。
- 條件式成功率：原圖答對、攻擊後變錯的張數 / 原圖答對張數。
- 平均 L∞：每張圖先取最大的 RGB 整數像素差，再對 200 張平均。

## 打包

~~~bash
cd "./best output"
tar -zcvf ../images.tgz *.png
~~~

tgz 最外層直接是 000.png 到 199.png。原規格的 GitHub repository 放 report.pdf、兩支 shell 和實作程式；dataset 與 output images 不放入繳交 repository。預訓練模型由程式從官方權重位置取得。

## 原教材

- [官方課程頁](https://speech.ee.ntu.edu.tw/~hylee/ml/2020-spring.php)
- [作業影片](https://www.youtube.com/watch?v=etW_kpTYetE)
- [25 頁投影片](https://docs.google.com/presentation/d/1aQNgb0dA6aAplW3U8l1wxc6LDjo7gpEOyEL5zlLJwcg/edit)
- [官方 Colab](https://colab.research.google.com/drive/1ePbuJwBwVsHkfztpXKjKuqaEZ3h27F_A)

本次環境：Python 3.12.14、PyTorch 2.15.0+cpu、Torchvision 0.29.2+cpu、NumPy 2.5.4、Pillow 13.0.0、Matplotlib 3.11.2。12 個 Notebook 程式格皆已執行；兩支 shell 各完整產出 200 張，從不同工作目錄與含空白的路徑執行，輸出圖片和同設定完整研究逐張一致。
