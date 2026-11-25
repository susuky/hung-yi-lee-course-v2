# 跟做資料

本包 384 張 Crypko 圖片來自 2022 官方 HW6 連結的公開保存檔。

來源鏈：2022 官方 HW6 PDF 第 26 頁 → 官方 Colab cell 3 → https://huggingface.co/datasets/LeoFeng/MLHW_6 的 faces.zip。

原保存檔列出 71,314 張 JPEG。既有教學資料取 ZIP 實體順序前 384 張，每張 96×96、RGB。本實驗讀取這 384 張的完整 JPEG，依檔名排序，再用獨立亂數產生器有放回抽樣。

2020 程式來源：https://github.com/shannon112/MareepLearning/blob/master/hw11_gan_img_generation/doc/hw11_GAN.ipynb 。本包模型架構依這份 2020 範例保存版整理。

本包的資料標記為 2022 保存來源；2020 原作業資料 ID 與取得紀錄另保存在課程專案來源紀錄。
