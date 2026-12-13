# HW4 報告模板

原作業要求最多四頁。每段填實際做過的設定與結果，數字可從 outputs 的 JSON 回填。

## 環境與資料

- Python / framework 版本、運算設備：
- 資料來源及下載網址：
- 對話配對規則、tokenization、長度篩選：
- Train / dev / test 切分單位與筆數：
- 字典建立方式、OOV：
- Seed：

## 模型與 reward

- Encoder / decoder / attention：
- 各維度、參數數量：
- Supervised loss、batch、learning rate、epochs：
- RL reward 完整公式或程式入口：
- Baseline、detach 位置、EOS / padding 處理：
- RL 起始 checkpoint、步數、learning rate、XE 混合係數：
- Dev 選模規則：

## 設定比較與觀察

下表預留三組設定供練習，可依實際實驗增減。

| 設定 | 相較起點改了什麼 | Dev 指標 | Test 指標 | 回覆種類 / 集中度 |
| --- | --- | --- | --- | --- |
| A | | | | |
| B | | | | |
| C | | | | |

固定抽取幾題 input、reference、prediction，包含有改善與仍不理想的例子。用曲線解釋何時出現差異，再寫下一個能辨別原因的實驗。

## 執行與分工

- run.sh / generate.py 實際指令：
- 輸入與輸出行數、時間：
- 筆記本或重跑紀錄：
- 每位成員實際完成工作：
