# 推論四篇交叉校閱與 Flash benchmark 裝置核對

日期：2026-11-10
校閱者：official_catalog
校閱檔案：content/lessons/flash-attention.json、kv-cache.json、latent-attention.json、cache-strategies.json

## 已讀範圍

四篇正文與題目全文，共 27 節；初次核圖時 Flash 12 張、KV Cache 9 張、MLA 5 張、cache-strategies 6 張，共 32 張。
接觸表保存於 .qa/catalog-review-root-*.jpg，逐張依圖說核對。
另外原尺寸讀取 Flash 43:10 的張量建立、45:00 benchmark 表，以及 KV 21:50 StreamingLLM 圖。
root 後續新增的 Flash 48:44 模型整體計時畫面由 root 自行核對。

## 數學與計數結論

- Flash online softmax 的舊分母與未正規化輸出同乘 exp(m_old-m_new)，以及 o=u/l 轉寫均正確。
- [1,2,3,4]、[2,0,4,1] 的兩塊例子正確；8倍加速套入20%工作量後，1/(.8+.2/8)=1.2121 正確。
- 8192²×2 bytes=128 MiB；32768²×2 bytes=2 GiB。
- KV：32層、8 KV heads、128維、FP16，每 token=128 KiB，8192 tokens=1 GiB；4條=4 GiB。
- Gemma示意的46層、32組=736 KiB/token，改成16組=368 KiB/token；正文將圖左表的KV heads與右側query-head示意分開核算，正確。
- 混合16全域層×32768與16局部層×4096，單序列=2.25 GiB。
- MLA共享512維latent的範例=256 MiB；加64維位置表示後=288 MiB。
- 滑窗含自己W個位置時，連續L層的最遠連通影響為L(W-1)；W=3,L=4為8格。
- 本文 Flash 完整雙層 I/O 與 HW3 計數相容：K/V全部載入一次，Q/O/l/m重複Tc輪；正文連到fast-inference-workshop做逐項計數。

## 已回報 root 的具體修改

1. MLA 的 r=512 可以大於單 head 的 dk=128。「小空間」應指多heads共用latent，而非每head內積必然變小。root已接受，會說明省下歷史展開與搬運，並保留乘加可能增加的取捨。
2. Flash 9:40/frame-000580 是倉庫與工作臺插畫，沒有圖說原本所寫的灰區／綠區。建議用左右倉庫／工作臺描述。
3. KV 9:30/frame-000570 左為MQA一組，右為GQA兩組；「由四組降兩組」應明確指相對前圖MHA，而非本圖左右變化。
4. Flash benchmark 的張量實際裝置需核對，發現官方 notebook 在CPU建立張量、卻用CUDA events包住CPU函式。細節與可執行證據如下。

## 官方 Flash notebook：完整 16 cells

來源：官方 inference.pdf 第28頁
PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/inference.pdf
Colab：https://colab.research.google.com/drive/1KoeKKIXSXI9b-pYg0kun3-uLQkP6p_hC?usp=sharing
保存：sources/code/ml2026-flash-lecture.ipynb，141075 bytes
ID中的 SXI 使用大寫 I；完整URL由官方PDF抽取後核實。

全部16個cells的source已全文讀完，索引以0起算：

| cell | 內容與裝置相關行為 |
|---|---|
| 0 | imports；沒有set_default_device或set_default_tensor_type |
| 1–2 | 檢查GPU可用與印GPU名稱／CUDA版本 |
| 3–4 | 定義MATH與FLASH_ATTENTION兩種sdpa_kernel context |
| 5–6 | 數值比較；B4,H8,L256,D64；三個torch.randn都沒有device/dtype |
| 7–8 | benchmark helper；warmup=1,repeats=3；CUDA events前後記錄並除repeats |
| 9–10 | N=64..4096掃描；每次三個torch.randn都未指定device/dtype |
| 11–12 | 載入Gemma pipeline eager與sdpa |
| 13 | 長字串輸入 |
| 14–15 | whole-model time.time計時與cuda.synchronize |

按照這份notebook初始化依序執行，cell6與10會建立CPU float32張量。cell8的CUDA events不會把這些張量搬到GPU；事件包住的是host執行CPU attention的區段。因此原影片表格保存為原示範輸出，GPU attention測速應明設CUDA張量並重跑。
Pipeline段落的實際放置由Transformers版本與裝置選擇邏輯決定，需從pipe/model讀出實際device；本次裝置結論針對前半的獨立attention微測試。

PyTorch對應文件：
- https://docs.pytorch.org/docs/2.15/generated/torch.randn.html ：device與dtype的預設行為。
- https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html ：後端依輸入選擇，GPU範例明設device="cuda"、dtype=float16。

## 原碼 CPU profiler：已實際執行

命令：
.qa/torch-env/Scripts/python.exe experiments/flash_lecture_device_check.py

程式：experiments/flash_lecture_device_check.py
結果：experiments/output/fast-inference-workshop/flash-lecture-device-check.json

環境PyTorch 2.15.0+cpu、2個CPU threads；執行原cell4與cell6。輸入與輸出都是cpu/float32，shape=[4,8,256,64]。
Profiler實際dispatcher operators：
- MATH：aten::_scaled_dot_product_attention_math
- FLASH_ATTENTION：aten::_scaled_dot_product_flash_attention_for_cpu
- 兩者共同入口：aten::scaled_dot_product_attention

最大絕對差 8.940696716308594e-7；程序exit 0，結果passed=true。
這項驗證說明後端名稱裡的flash與實際tensor device要一起讀。

## 可執行的修正版

檔案：experiments/flash_attention_benchmark_corrected.py
本機執行：
.qa/torch-env/Scripts/python.exe experiments/flash_attention_benchmark_corrected.py --device cpu --lengths 32,64,128 --repeats 7

結果：experiments/output/fast-inference-workshop/flash-benchmark-corrected.json
執行成功exit 0，passed=true。
明設device/dtype，每組印出q/k/v的實際裝置；CPU採perf_counter；CUDA分支在每次計時前後同步。
兩種後端使用同一份Q/K/V與causal設定；先驗數值，再各暖機2次、重複7次、保存全部樣本與中位數。Profiler置於計時外。
--device auto會依環境選cuda或cpu；auto dtype為CUDA float16、CPU float32。
GPU環境可用：
python experiments/flash_attention_benchmark_corrected.py --device cuda --dtype float16 --lengths 64,256,1024

本機CPU結果（B=1,H=2,D=32,float32,2 threads）：

| L | 最大絕對差 | MATH中位ms | CPU flash中位ms |
|---:|---:|---:|---:|
| 32 | 4.7684e-7 | 0.0499 | 0.0202 |
| 64 | 5.3644e-7 | 0.0740 | 0.0271 |
| 128 | 6.5565e-7 | 0.1504 | 0.0520 |

數值檢查atol=1e-5,rtol=1e-4全部通過，實際operator仍為CPU math／CPU flash。
本次執行的是CPU分支；CUDA分支的實測數字會由有CUDA的環境產生並保存。
