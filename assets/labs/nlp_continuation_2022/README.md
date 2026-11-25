# NLP 攻擊延伸：生成器、防禦、模仿與後門

這個目錄有四本已執行的 Notebook。每本先印完整輸入，再重算 12 組固定算例與所有訓練更新，最後顯示表格和曲線。`default` 對應正文的主要算例；`custom` 改動溫度、門檻、學習率或訓練步數，讓你追蹤哪些中間值跟著變。

| 講義 | 預設 Notebook | 自訂 Notebook | 完整更新次數 |
| --- | --- | --- | --- |
| 生成器與防禦 | `nlp-a-default.ipynb` | `nlp-a-custom.ipynb` | 240／180 |
| 模仿與後門 | `nlp-b-default.ipynb` | `nlp-b-custom.ipynb` | 790／635 |

## 開啟與重跑

在這個目錄安裝套件後，用 Jupyter 選擇 Python 3 kernel，從上到下執行。

```sh
python -m pip install -r requirements.txt
```

也可以從命令列用標準 nbclient 跑四本：

```sh
python run_notebooks.py
```

只跑其中一個設定：

```sh
python run_notebooks.py --group a --setting custom
```

命令列執行後的 Notebook 放在 `executed/`。計算程式使用此目錄作工作目錄，完整數值寫入 `notebook-output/`，PNG 寫入 `plots/`。原本四本已執行 Notebook 保留在目錄最外層。

## 從哪裡改參數

Notebook 的「改參數」格會把 `config-a-default.json` 等檔案讀進 `CONFIG`。你可以直接改 `CONFIG` 後接著執行，也可以編輯 JSON 再由上到下重跑。完整初始矩陣、標籤、損失權重與步長都在檔案中。

幾個有清楚比較方向的改法：

- A02 固定 uniform noise，只改 `temperatures`，觀察軟權重和 Jacobian；正溫度會保留這一次 hard argmax。
- A06 改 L₂／L∞ 半徑、步長與迭代數，逐步比較投影後的位置與閉式最優點。
- A08 分開看 ASCC 內圈與外圈；外圈把選好的權重固定，clean 與 adversarial 的 KL 兩條參數路徑都求導。
- A11 改詞頻和機率下降到剛好等於門檻，直接核對嚴格不等號。
- B05／B06 固定 logits，比較 Nasty 的 `KL(nasty‖reference)` 與學生的 `KL(teacher‖student)`。
- B09 把門檻從 −10 改成 −5，第三個差值 −6 的刪詞判定會改變。
- B 的後門訓練改投毒權重或乾淨微調步數，再同時看 clean accuracy、原標籤非 target 子集的 ASR，以及 trigger 那一列權重。

## 固定算例

| 組別 | 算例 |
| --- | --- |
| A01 | 重建、語意、攻擊與防禦 loss 的完整權重 |
| A02 | 四種溫度的 Gumbel-softmax 與全部 Jacobian |
| A03／A04 | soft 和 straight-through 的 forward、所有梯度與一步更新 |
| A05 | 兩位置五動作的 25 種結果、十個梯度座標與三種 baseline |
| A06 | L₂／L∞ PGD 的三次更新與閉式最優點 |
| A07 | CE−entropy 凸包攻擊的一步上升 |
| A08 | ASCC 內圈 KL、外圈 clean／adversarial 兩路梯度 |
| A09 | Mixup 的 CE、entropy、KL、全部參數梯度及 λ 的兩條路 |
| A10 | DISP detector、向量回歸與五個近鄰距離 |
| A11 | FGWS 詞頻替換與三種嚴格邊界 |
| A12 | 乾淨 validation 門檻、test 混淆矩陣與任務 accuracy |
| B01 | soft／hard 模仿目標與線性學生的一步更新 |
| B02／B03 | 原翻譯表差值、歷史費用假設與轉移率分母 |
| B04 | 溫度與明定裁切、正規化的輸出噪音例 |
| B05／B06 | Nasty KL 第一參數與兩位老師的學生更新 |
| B07 | 乾淨／投毒 MLM 小模型的 16 個參數 |
| B08 | 目標式後門的適用樣本、ASR 與完整預測 |
| B09／B10 | ONION 原圖三個差值、條件機率與逐詞 PPL |
| B11 | BadPre 42 個原始結果及逐項差值 |
| B12 | magnet option、實際錯選項替換與閱讀理解原表 |

## 訓練日記怎麼讀

A 每輪先更新生成器一次，再做兩次防禦更新。每次更新都保存當下 forward、全部梯度、更新前後參數，以及固定受害模型和防禦模型的 soft／greedy 評估。預設 80 輪，自訂 60 輪。

B 先訓練 Nasty 老師，再固定 normal／Nasty 的輸出，從相同初值訓練四個學生。soft 學生的 `objective` 是 **溫度平方乘平均 KL**；hard 學生是平均 CE。後門部分另外保存乾淨 baseline、投毒訓練、接續的乾淨微調三條完整日記。

`results-*-fixed-*.json` 與 `results-*-training-*.json` 是正文採用結果；Notebook 每次從設定重算後，寫入 `notebook-output/` 中的同名檔案。CSV 提供訓練曲線所用的逐步摘要。圖的橫軸、分母和 soft／greedy 定義各寫在正文圖說。

## 只重算 JSON

核心模組只依賴 NumPy。下面各跑一組固定算例與完整訓練；改 `a`／`b` 和設定檔名即可切換。

```sh
python nlp_continuation_lab.py --config config-a-default.json --mode a-fixed --output recomputed-a-fixed.json
python nlp_continuation_lab.py --config config-a-default.json --mode a-training --output recomputed-a-training.json
python nlp_continuation_lab.py --config config-b-custom.json --mode b-fixed --output recomputed-b-fixed.json
python nlp_continuation_lab.py --config config-b-custom.json --mode b-training --output recomputed-b-training.json
```

## 回到來源

完整講義的「原稿、論文與版本對照」有官方 157 頁、13 篇原論文、兩支原片與每個時段入口。`assets/readers/` 下的兩個 NLP 頁面可逐頁讀原稿、逐幀讀完整影片。正文 24 題詳解已把每題用到的完整輸入和計算步驟展開，結果可與這裡逐項對照。
