2019 HW6：完成版

安裝 NumPy、Pillow、Matplotlib 後，於這個資料夾執行：
python run_current.py

run_current.py 以 RGB 陣列讀取原圖，再執行原 main.py。
todo.py 已填入兩行 SVD 分解／截斷重建，後續保留2019原有的逐通道min–max與uint8。
main.py、utils.py 維持官方原文。原main會得到9張result_K.jpg與curve.png；入口另保存actual-run.json。

原圖：img/vegetable_english.jpg，1200×2285人物插畫。
來源：https://github.com/LinearAlgebraLee/HW6
官方Notebook：https://colab.research.google.com/drive/17GbZ9vt2qyEzf2WNYCWkx6N8SRfbTcrm
原Notebook保存的是另一張坐姿人物照片；本程式使用此資料夾中的原圖。
