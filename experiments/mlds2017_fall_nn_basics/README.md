# Neural Network Basics：把每一步算出來

1. 解壓縮整個資料夾。
2. 在資料夾開啟終端機，執行 python -m pip install -r requirements.txt。
3. 執行 jupyter lab，再打開 Neural_Network_Basics.ipynb。
4. 依序執行全部儲存格。

Notebook 包含手算、一次新的梯度更新、完整訓練結果的重算與 17 張數值圖。
各節會重算顯示的數字；show() 顯示包內保存的原設定圖，第 4 節的 ridge/bump 曲面則依當格 k 與 halfwidth 即時重畫。第 10 節會重新計算全部九個 XOR 有限差分，PyTorch 自動微分數值讀取已保存的獨立核對報告。
四次 XOR 完整訓練保存在 outputs/results.json。訓練條件：2→2→1、9 個參數、batch=4、Adam、learning rate=0.05、每次2000次更新。三組隨機權重 seed 為3、7、19，bias全部從0開始；另有一組權重與bias都為0。
從頭重做四次訓練：python numerics.py，接著 python extensions.py。
重新繪圖：python plots.py。Windows 使用 Microsoft JhengHei 與 DejaVu Sans；其他系統可把 plots.py 的中文主字型改成已安裝的繁中字型。

outputs/autograd-check.json 保存 PyTorch2.15.0+cpu、float64 的獨立梯度核對。要重做此核對，安裝 torch 並執行 python verify_gradients.py。
inputs/mythbusters-results.json 是本專案已完成的18列MNIST batch實驗；本包用這些結果做兩種訓練預算的對照。完整MNIST資料、15個checkpoint與原實驗程式收在 Mythbusters 講義的跟做包。

原課：
- Yun-Nung (Vivian) Chen，ADL×MLDS，2017/9/18、9/21；原投影片致謝 Hung-Yi Lee。
- https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/170918+170921_NNBasics.pdf
- https://www.youtube.com/watch?v=LH1XGGx5FIo
- https://www.youtube.com/watch?v=-M41WaGzbMU

本包的手算、數值圖與程式是依原課概念製作的伴讀練習。原課歷史圖與本次實驗的參數、資料及數字在講義中各有標示。
