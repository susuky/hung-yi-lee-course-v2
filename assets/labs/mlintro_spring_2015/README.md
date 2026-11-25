# 2015 春季機器學習入門：講義與實驗

先開啟解壓縮資料夾中的 index.html。兩篇講義從課程安排、選函數、神經元與深度，走到未標籤資料、回饋學習及結構化輸出；原稿逐頁索引可直接回到相應講解。

想自己算一次，從 fixed Notebook 開始；想看網路如何真正訓練，接著開 training Notebook。四本都已保留完整執行輸出，可以先直接讀，再改參數。

## 四份 Notebook

| 檔名（都在 notebooks/） | 本次保存的內容 | 修改入口 |
| --- | --- | --- |
| 20261122-mlintro-spring-2015-fixed.ipynb | 32 組預設算例，24 張圖、642 份 CSV | CHANGES、GRADE_SCENARIO |
| 20261122-mlintro-spring-2015-fixed-custom.ipynb | 改過設定並重算的 32 組，24 張圖、642 份 CSV | CHANGES、GRADE_SCENARIO |
| 20261122-mlintro-spring-2015-training.ipynb | 15 個模型，每個 2,000 次更新；12 張圖、1,165 份主表 CSV，以及指定步數的 inspection CSV | MODE、CONFIG、MODEL_ID、STEP |
| 20261122-mlintro-spring-2015-training-custom.ipynb | 另一組資料與參數，15 個模型、每個 400 次更新；12 張圖、1,165 份主表 CSV，以及 inspection CSV | MODE、CONFIG、MODEL_ID、STEP |

表格保留全部列，較長的表放在可展開區塊中。CSV 使用 17 位有效數字；Notebook 顯示表格使用 9 位有效數字，完整訓練狀態另存 NPZ。

## 執行

以下命令都在含有 assets/ 與 notebooks/ 的資料夾執行。本次使用 Python 3.12.14；requirements.txt 列出已執行的套件版本。PyTorch 在本次環境使用 CPU。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe assets/labs/mlintro_spring_2015/run_notebook.py --input notebooks/20261122-mlintro-spring-2015-fixed.ipynb --output notebooks/my-fixed.ipynb
~~~

在 VS Code 或 Jupyter 開啟 Notebook 時，選取這個 Python 環境，修改第一個程式格，再執行全部儲存格。OUTPUT_NAME 決定 assets/labs/mlintro_spring_2015/runs/ 下的輸出名稱；例如改成 my-experiment，就會把這輪的表格與圖寫進該處的 my-experiment/。

固定算例也可以只用命令列重算：

~~~powershell
.\.venv\Scripts\python.exe assets/labs/mlintro_spring_2015/intro_examples.py --data assets/labs/mlintro_spring_2015/data.json --output my-fixed-results.json
~~~

要重訓原始 15 模型設定，並保留原來的結果：

~~~powershell
.\.venv\Scripts\python.exe assets/labs/mlintro_spring_2015/intro_training.py --output assets/labs/mlintro_spring_2015/runs/my-training
~~~

## 32 組算例怎麼接回講義

| 組別 | 可以追到的計算 |
| --- | --- |
| 01 | 四項配分、加權總分、倒推專題分數 |
| 02–04 | 三個候選函數、一次梯度更新、最小平方解、三個多項式的選模 |
| 05–08 | sigmoid、XOR、線性層合併、九個參數的完整前傳與反傳 |
| 09–17 | 參數數、階梯、凸起、二維與三維塔、ReLU 近似、三角函數組合、導數乘積 |
| 18–21 | softmax、PCA、k-means、共用權重 autoencoder |
| 22–24 | 策略更新、延遲回饋、門檻與錯誤成本 |
| 25–30 | 六種排序、八條標籤路徑、十六種分割、結構化更新、樹距離、候選框與 IoU |
| 31 | Le 等人 2012 年原表的全部 36 個數字與三種改善量 |
| 32 | 九個輸入的菱形分類函數 |

data.json 的 original 區塊保存原課配分與 Le2012 表格；added 與 grade_scenario 保存講義新設的完整算例。每組結果也附上自己的來源與輸入。

固定算例先在第一格合併修改，再重算全部 32 組。自訂版改動了課程分數、神經元、學習率、凸起範圍、溫度、策略回饋、結構化權重等設定；20 組結果隨之改變。圖與表都讀取該輪計算出的結果。

## 實訓的每個條件

原始實訓使用明列的菱形函數，資料種子 20261122。訓練集有 128、512、2,048 筆；較小集合是同一訓練池的前綴。validation 與 test 各有 1,024 筆，規則網格是 81 × 81 點。

五種架構分別是線性、單隱藏層 35、三隱藏層各 7、單隱藏層 119，以及三隱藏層各 14。參數數依序是 3、141、141、477、477。隱藏層使用 ReLU，輸出是 logit，損失取每批平均 BCE。

每個模型做 2,000 次更新，每批有放回抽 64 筆；同一資料量下的五個架構共用批次順序，同一架構跨資料量共用初始化。Adam 使用學習率 0.01、β₁=0.9、β₂=0.999、ε=10⁻⁸，ε 放在平方根外。

每 50 步評一次 validation，連初始化共有 41 個 checkpoint。選 validation BCE 最小的權重；完全相同才取較早步數。test 用來解讀選定後的表現。Notebook 會保留選中初始化的實際結果。

自訂版使用 96、384、768 筆訓練資料，validation/test 各 256 筆，61 × 61 網格；400 次更新、每 20 步評量、batch 48、學習率 0.007、ε=10⁻⁷，並更換資料、初始化、批次種子與探查列。詳細設定在該本第一格及保存的 results.json。

MODE="saved" 讀取 training/ 的原實訓結果，再重建圖表；MODE="train" 依 CONFIG 重新訓練，後續全部儲存格會讀同一輪的 TRAINING_DIR。

## 到哪裡追某一步

所有路徑以 assets/labs/mlintro_spring_2015/ 為起點。

| 路徑 | 內容 |
| --- | --- |
| data.json、results.json | 固定 32 組的原始輸入與完整結果 |
| intro_core.py、intro_examples.py | 固定算例的公式與組合 |
| intro_training.py | 五架構、資料、逐步訓練與選模 |
| training/data.npz | 原始實訓的全部資料與網格 |
| training/batches.npz | 每個資料量的完整批次索引 |
| training/模型名稱/trace.npz | 每一步參數、梯度、一階動量、二階動量與實際位移 |
| training/模型名稱/checkpoints.npz | checkpoint 步數、train/validation logits |
| training/模型名稱/stages.npz | 初始、選中、最後三階段的四份資料輸出 |
| training/模型名稱/probes.npz | 固定探查點的各層狀態與輸入梯度 |
| runs/fixed-default/、runs/fixed-custom/ | 各輪固定算例的輸入、結果、圖與 CSV |
| runs/training-default/ | 原實訓對應的圖表與分析 |
| runs/training-custom/training/ | 自訂版真正重新訓練的完整狀態 |
| runs/training-custom/ | 自訂實訓對應的圖表與分析 |

training Notebook 的「檢查任意保存步數」程式格可以修改 MODEL_ID 與 STEP，讀取那一步的全部參數座標，並輸出 inspection CSV。trace 的 update 是帶正負號的實際位移，下一步參數等於這一步參數加上 update。

所有參數索引由 0 開始，矩陣以 row-vector 方式相乘，展平順序是 row-major。ReLU 在 0 的導數取 0。輸入 BCE 梯度是單筆損失的導數；batch 梯度則使用整批平均損失。原始 float64 結果、網格零線與小乘積診斷都隨實驗保存。

## 原稿與閱讀入口

Rule v2 17 頁、Announce3-20 7 頁、Brief Introduction 46 頁，以及 22 份非空講者備註，皆接到講義的原稿逐頁索引。Nielsen 的原構造動畫、當時 HTML/JavaScript、Le2012 原表與其他引用研究另附來源卡及實際閱讀範圍。

兩篇講義附 80 題選擇題與 27 題完整計算。看完一段後可直接作答，解析會連回對應推導。完整數值核對與四本 Notebook 的獨立執行紀錄保存在 reports/。
