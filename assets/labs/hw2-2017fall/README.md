# 2017 Fall HW2：收入分類完整學習包

先開 lesson.html 看完整講義，或在 Jupyter 開 notebooks/20261121-ml2017fall-hw2.ipynb。

## 執行

在解壓後的根目錄執行：

    python -m pip install -r assets/labs/hw2-2017fall/requirements.txt
    jupyter notebook notebooks/20261121-ml2017fall-hw2.ipynb

Notebook 預設以保存權重重新計算：16組小算例、14份best/last checkpoint的三種split、13組×5次排列、指定樣本與完整CSV。預設訓練更新數為0。

cell3 可以改 MODEL_ROLE、DECISION_THRESHOLD、CASE_IDS。CASE_IDS 是官方 test 的1起算id。小算例的輸入在 hw2_examples.py；改完從「重新產生16組算例」往下執行，該格會 importlib.reload。

## 六參數腳本

從包的根目錄：

    bash assets/labs/hw2-2017fall/hw2_best.sh \
      "sources/datasets/ml2017-fall-hw2/raw_data/train.csv" \
      "sources/datasets/ml2017-fall-hw2/raw_data/test.csv" \
      "sources/datasets/ml2017-fall-hw2/feature/X_train" \
      "sources/datasets/ml2017-fall-hw2/feature/Y_train" \
      "sources/datasets/ml2017-fall-hw2/feature/X_test" \
      "my prediction.csv"

換 hw2_logistic.sh 或 hw2_generative.sh 可切角色。Windows 使用 Git Bash，HW2_PYTHON 可設成安裝好依賴的 Python 完整路徑；預設命令為 python3。每個路徑引數都保留雙引號。

## 重新訓練

    python assets/labs/hw2-2017fall/prepare_data.py
    python assets/labs/hw2-2017fall/classification_lab.py train

此操作重新寫入 training/。固定seed17分層切出26049 training、6512 validation。五個logistic各1500次全批次更新；四個Gaussian為pinv與三種ridge。原始test答案不進擬合、normalization或選模；prepare_data另做答案ID／計數盤點，模型固定後才用答案評估。

## 檔案地圖

- lesson.html／lesson.json：73節講義、40MC、16題完整手算。
- notebooks/20261121-ml2017fall-hw2.ipynb：56格、27個執行格。
- assets/labs/hw2-2017fall/hw2_examples.py：16組精算。
- assets/labs/hw2-2017fall/prepare_data.py：原始14欄→106欄與固定split。
- assets/labs/hw2-2017fall/classification_lab.py：九模型訓練／評估。
- assets/labs/hw2-2017fall/predict.py：保存transform與模型的CPU推論。
- assets/labs/hw2-2017fall/training/：資料、設定、第一步、61個保存評估、best/last、完整預測及診斷。
- assets/labs/hw2-2017fall/Report-example.pdf：依原題五題順序寫成的兩頁範例。
- sources/datasets/ml2017-fall-hw2/：原始資料與截止後公布答案。
- sources/pdf/、sources/pptx/、sources/code/：19頁作業、21頁TA、Report與兩套原範例。
- sources/notes/20261121-ml2017fall-hw2-full-reading.md：完整來源範圍、版本差異及閱讀路線。
- sources/notes/20261121-hw2fall-independent-*.json：獨立來源、數值、保存權重重算紀錄。

## 原作業版本

李宏毅 ML2017 Fall HW2。Kaggle 截止2017/10/26 23:59:59、GitHub截止10/27 23:59:59（台灣時間）。correct_answer.csv於10/27 10:52:14加入。這份學習包保留當年投影片、程式與要求，新增實驗明列自己的split／loss／保存規則。
