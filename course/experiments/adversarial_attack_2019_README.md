# 2019 對抗攻擊跟做

解壓後保留資料夾結構，在根目錄執行：

    python -m pip install torch numpy matplotlib notebook
    python experiments/adversarial_attack_2019.py
    jupyter notebook experiments/adversarial_attack_2019_follow_along.ipynb

程式會重新訓練MLP/CNN、產生每種攻擊、跑五組ε與防禦對照，更新results.json、predictions.csv及七張圖。Notebook已保存完整執行輸出，並把投影、交叉熵目標與分母各自拆成程式格。

資料是MNIST原始四個gzip檔，模型訓練使用原訓練集8,000張，另512張校準；測試從原測試集取512張，索引保存於results.json。固定seed2019，像素[0,1]。預設ε=.2，PGD20步、2個起點。共用δ使用1,024張訓練圖的平均CE更新。

主要結果：MLP乾淨471/512、FGSM與PGD在ε=.2為0/512；ε=.05時FGSM268/512、PGD243/512。指定目標命中343/512，共用δ後MLP115/512、CNN422/512。MLP多做3輪對抗訓練後，獨立PGD下137/512。Feature squeezing門檻由校準集選出，乾淨誤報16/512、PGD抓到19/512。

逐張預測表能重算16張被隨機擾動改錯、13張改對，總正確數淨減3張。所有比例都能追到分母；完整來源、原課數值與圖說請見網站講義。
