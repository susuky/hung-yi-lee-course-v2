# 2016 Fall HW3：CIFAR-10 半監督分類

從 RGB 排列、卷積反傳與偽標籤開始，完成有標資料 CNN、self-training、autoencoder 預訓練後微調三條流程。index.html 提供76節講義、48題測驗及12題手算。

## 直接重算十組例子

在解壓後的根目錄執行：

~~~bash
python -m pip install -r requirements.txt
python run_notebook.py
~~~

也可用 JupyterLab 開啟 notebooks/20261122-ml2016fall-hw3-math.ipynb，再 Run All。前段 CFG 可改 logits、目標、更新步幅、偽標籤門檻、top-k、權重及校準門檻。OUTPUT_NAME 決定輸出目錄；更換名稱就能保留兩次結果。

預設輸出 runs/ml2016fall-hw3-math-default/ 包含 results.json、config.json、66個CSV表及9張圖。assets/labs/ml2016fall-hw3/results.json 保留固定十組算例的基線。原稿的影像示意、本文自訂數字與真實資料流程在講義中各有來源。

## 原作業資料與三種方法

原題給定三個檔案：

| 檔案 | 原作業內容 |
| --- | --- |
| all_label.p | 10類，每類500張，10×500×3072 |
| all_unlabel.p | 45000×3072 |
| test.p | ID與data，共10000張 |

將原檔放入 assets/labs/ml2016fall-hw3/data/，或修改原資料 Notebook 的 DATA_DIR。程式依三個連續 R/G/B 平面還原為3×32×32，再除以255。

~~~bash
python run_notebook.py --notebook notebooks/20261122-ml2016fall-hw3-original.ipynb
~~~

前段 CFG 控制 seed、validation比例、batch、learning rate、weight decay、各階段epochs、confidence threshold及pseudo weight。OUTPUT_NAME 控制本輪目錄，預設為 runs/ml2016fall-hw3-original/。

三條流程使用同一個 CNN、共同分層切分與相同初始分類頭。直接監督與 self-training 以 validation accuracy 選模，平手比較較低 CE；AE先以 validation reconstruction objective 選encoder，再微調分類器。原始epoch0也參與選模。refit=True會以選定epoch數在全部有標資料上重訓，最後輸出三組test CSV。

命令列也可直接執行：

~~~bash
python assets/labs/ml2016fall-hw3/train_experiments.py --data "原資料目錄" --out "runs/hw3-original/training" --config assets/labs/ml2016fall-hw3/experiment-config.json
~~~

## 原作業 train／test 介面

submission/master、submission/method2、submission/supervised 各包含可獨立搬移的程式與設定。master使用self-training；method2使用AE預訓練；supervised提供只用標籤的基線。這些資料夾對應不同方法的檔案內容，沒有執行Git分支或遠端提交。

在選定方法資料夾中：

~~~bash
bash train.sh "原資料目錄" "trained_model"
bash test.sh "原資料目錄" "trained_model" "prediction.csv"
~~~

train.sh固定接受資料目錄及輸出模型兩個參數；test.sh接受資料目錄、既存模型及輸出CSV三個參數。需要指定Python時，先設定PYTHON。experiment-config.json控制這個方法的固定訓練設定；若採validation選定epoch數，請將相應epoch數寫回這份設定，再產生提交模型。

test程式只讀test.p，CSV欄名為ID,class，依原ID順序輸出。模型旁的.training目錄保存設定、初值、首批、每epoch、最佳及最後權重，以及批次順序和梯度。

## Report

原題要求2頁，四個問題依序是supervised、semi-supervised方法一、方法二、比較。Report-template.pdf／HTML提供完整章節與待填成績欄。原資料Notebook完成訓練後會讀本輪results，自動產生2頁Report.pdf與可閱讀HTML。

~~~bash
python assets/labs/ml2016fall-hw3/make_report.py --run "runs/hw3-original/training" --output "Report.pdf" --student "Name / ID" --discussion "Discussion partners"
~~~

Report表格使用本次的三組validation正確數、CE、選定epoch及分類訓練階段秒數；AE預訓練另列時間。原題時間限制為train24小時、test5分鐘；以shell啟動到結束量完整wall time。程式分別保存supervised、student、fine-tune、AE預訓練、整條workflow、純推論和test入口的時間。

## 已執行與原資料狀態

十組固定數值已經獨立重算通過。數值Notebook預設與11項參數修改都執行36格／19程式格／9張圖，全部文字與18張實際輸出圖均讀回。三條程式流程和六個shell介面使用明列的30張人工RGB、12張無標籤、5個指定ID完成載入／更新／存取／CSV測試；這份紀錄的用途是軟體介面驗證。

原all_label.p、all_unlabel.p、test.p目前尚未取得。本包的原資料訓練成績、提交模型與10000筆CSV尚未產生。原資料Notebook當前已執行資料狀態和Report模板分支，23格／12程式格／2張原頁圖／0錯誤。完整來源查讀在reports/20261122-ml2016fall-hw3-independent-data-sourcing.json。

## 文件與來源

- index.html：完整離線講義，圖片可放大，公式及目錄可離線使用。
- notebooks/：數值與原資料兩本Notebook。
- assets/labs/ml2016fall-hw3/：程式、固定數值、圖、Report、提交介面。
- sources/pdf/ml2016-hw3.pdf：原23頁作業。
- sources/pages/ml2016fall-hw3-keras-autoencoder.html：指定閱讀完整離線文字、程式與12張原圖。
- reports/：來源、獨立數學、Notebook與作業介面執行紀錄。

原作業依2016年課程規則保留；指定Keras文章使用保存頁上標示的2017-03-14 Keras2版本。本文的可執行CNN使用PyTorch，模型與每個目標式均在講義和程式中明列。
