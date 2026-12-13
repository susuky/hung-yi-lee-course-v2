# GAN 語音應用：完整離線講義

開啟根目錄的 **index.html**，再選「閱讀講義」。

這份包件包括：

- 82 節正文、3 節完整算例與來源支援，82 張正文圖。
- 64 題練習、256 個選項解析；每題可回到對應段落與原頁。
- 官方 75 頁 PDF、原 PPTX、逐頁文字與依關聯檔對好的 71 頁實質講者備註。
- 14 篇補充論文的完整 PDF／74 頁文字，39 張採用的原論文頁圖。
- S01–S16 兩套完整輸入、中間值、梯度與更新結果。
- 兩本已執行 Notebook，各 18 個程式格、17 張計算圖，共 34 張 PNG。
- 原始 Python 計算、繪圖、Notebook 建立與執行程式。

## 閱讀路線

聲音增強從 SEGAN、Pix2Pix、FSEGAN 到遮罩與 MVDR，再接 CycleGAN。合成與換聲把過度平滑、MGE、音素判別、VAWGAN、LSM、多目標模型分開算。辨識從 GRL 走到口音、遠場、說話者、情緒與唇語。

每節來源連結都能連到本包原頁。圖片可點開放大，按 Escape 關閉；表格可在自己的範圍橫向捲動。來源讀本中的 PDF 原圖旁另有 PPTX 文字與講者備註。

## 重算十六組

在解壓縮根目錄執行：

~~~powershell
python -m pip install -r requirements.txt
python assets/labs/gan_speech_2018/speech_examples.py --input assets/labs/gan_speech_2018/data/inputs-default.json --output assets/labs/gan_speech_2018/data/results-default.json
python assets/labs/gan_speech_2018/speech_examples.py --input assets/labs/gan_speech_2018/data/inputs-custom.json --output assets/labs/gan_speech_2018/data/results-custom.json
~~~

只算一組並另寫輸出：

~~~powershell
python assets/labs/gan_speech_2018/speech_examples.py --group S04 --input assets/labs/gan_speech_2018/data/inputs-default.json --output assets/labs/gan_speech_2018/data/results-S04.json
~~~

## Notebook

notebooks/gan-speech-signal-processing-2018.ipynb 是預設版；檔名含 -custom 的版本使用替換輸入。每組都有輸入表、完整計算表與圖，儲存輸出均來自實際執行。

重新執行並保存兩本輸出：

~~~powershell
python execute_speech_notebooks.py .
~~~

從頭建立 Notebook 時，先執行 python create_speech_notebooks.py，再執行上面的命令。

## 算例定義

- S01–S14 用明列低維教學模型。原研究配置列在正文來源段落。
- S02 保存全部複數 STFT、窗平方和與重疊相加。
- S04 用 rank-one 目標協方差展示兩種 MVDR 協方差寫法。
- S07 在單步內固定由外部期望估計的 ASV 尺度比。
- S09 依 Algorithm 1 分開 encoder 的 VAE 更新、decoder 的對抗更新與 critic 上升；線性 critic 單位球投影是本例設定。
- S12 的任務與 VAD mask 都以整個 batch 的 N 作分母。
- S15 的編輯距離同分時依對角、刪除、插入選路徑；EER／DCF 的成本、先驗、閾值全部明列。
- S16 保留原表數字，包括 GAN／BLSTM 偏好總和 101%。

修改 inputs-custom.json 後可重跑替換輸入版。矩陣尺寸與索引依各組輸入，Python docstring 說明模型。

## 原頁對照

正文將來源差異放在相應段落：遮罩協方差的時間求和、CycleGAN 雙向判別項、VAWGAN ELBO 方向與角色更新、GRL 微分參數、LSM 自然度／清晰度表名、多目標殘差的內容輸入。原圖與完整論文都保留，可直接對照。

## 檔案位置

- 主講義：gan-speech-signal-processing-2018.html
- 原頁讀本：assets/readers/20261124-mlds2018-speech-full-sources.html
- 講義資料：sources/drafts/gan-speech-signal-processing-2018.json
- 完整計算：assets/labs/gan_speech_2018/data/
- 閱讀記錄：sources/notes/20261124-mlds2018-speech-full-source-reading.json
- Notebook 記錄：sources/notes/20261124-mlds2018-speech-full-notebook-execution.json


S07 的 estimated_adv 表示生成端將合成參數判成自然的平均 −log D(ĉ) 之期望估計；estimated_mge 是 MGE 的期望估計，兩者的比在單步更新內固定。
