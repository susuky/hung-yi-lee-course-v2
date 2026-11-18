# CNN 整合交付

- content/lessons/cnn.json 已 ready，SHA 211e4710c9f8893518ad3035e4ff0c34e8e91b200156b9378762bc8b2bc08d57。
- 23 節、33 張原片幀、15 題；舊 image/local/compute/shape/pool/design anchors 全保留，舊檔沒有 lab 欄位。
- 原 routes foundations / train-small-model / generation 保留。prerequisites 加入 backpropagation，related 包含 image-classification-workshop、backpropagation、compression、attention-applications、generalization-validation。
- Root 已全文逐式讀完 23 節及 15 題、422 行實驗、1754 行輸出。圖說 tab 與一處語氣修訂已完成。
- 424 式實際 KaTeX、HTML 數學保留、108 引用、全部影像 alt 與答案索引通過；兩段正文程式實跑 exit 0。
- 本輪沒有修改 shared app / index / catalog / routes / build。

## 完整來源與紀錄

- source video：OP5HcXJg2Aw，官方 2021 CNN 中文課；1404 段 creator 字幕全文，0.20–3338.82 秒。
- PDF：ml2021-cnn-v4，35 頁全文。
- media：sources/video/OP5HcXJg2Aw.mp4，960×720，96,610,707 bytes，實際 3338.913379 秒。
- 47 張抽幀候選全部逐張完整影像查看，採 33 張；manifest sources/frames/OP5HcXJg2Aw.json。
- sources/notes/author-math-cnn-acquisition.json：提供完整 catalog video／material objects 與本機路徑、原 occurrences、47 候選、33 採用對應。
- sources/notes/author-math-cnn-read-20261110.md：實際字幕範圍、PDF 與原幀閱讀、術語更正與數值紀錄。
- sources/notes/author-math-cnn-peer-20261110.json：root 全文／數值 peer 與修訂。
- sources/notes/author-math-cnn-render-check.json：最終正式 SHA 的渲染／引用驗證。
- sources/production/author-math-cnn-20261110.json：video 與 PDF complete，lesson ready。
- sources/transcripts/OP5HcXJg2Aw.zh-TW.json 與 metadata.json 已 reviewed=true，review_path 指向本輪 readlog，字幕 cues 保持原值。
- scripts/author_acquire_math_cnn.py：沿用已存在的 PDF／字幕，只補下載原片。

## 數值

experiments/math_cnn_examples.py 與 experiments/output/math-cnn/results.json，16 組 50 項核對，float64、2 CPU threads，exit 0。原片兩個完整 feature maps 與 pooling 已逐格對照；共享梯度 FD 最大差 2.15e-9，一步 SGD 12.5→10.090525，分類器 25,578 參數，GAP 版本 5,418。

## Root 整合

將 acquisition 的 video/media/transcript 與 material 更新合入 sources/catalog.json，將 author production 的 CNN video／PDF 完整進度合入 data/production.json。2021 中文影片列與 PDF 列各連到 cnn；同列英文影片及其他年度同列來源按既有進度保留。完成主站 build 與手機頁面驗收。
