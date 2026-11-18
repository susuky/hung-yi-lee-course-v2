# Transformer 兩篇整合摘要

日期：2026-11-10；作者：math_lessons。兩篇正式 ready，root 已全文校閱；可納入建置與手機實頁驗收。

## 正式內容

- content/lessons/transformer-generation.json
  - SHA256：1e46ec75800b971b98288c62902a3b296889faab0f7ce563cb833f26a04483e5
  - 17 節、28 張原片圖、10 題；保留 next-token、block、mask、teacher-forcing、cross-attention、decoding 六個舊 anchor。
  - 預備知識 attention-basics、position-encoding；沿既有 routes。
- content/lessons/seq2seq-training-decoding.json
  - SHA256：989bcca529a0e85ebd72899b9aea007ee89eb907b07e64a513667c87375cfebd
  - 15 節、16 張原片圖、12 題；loss/PAD/beam/EOS/sampling/copy/alignment/exposure/scheduled sampling/BLEU/RL。
  - 預備知識 transformer-generation、backpropagation；routes foundations、train-small-model、speech。
- 建議閱讀順序：attention-basics → position-encoding → transformer-generation → seq2seq-training-decoding → machine-translation-workshop。
- 兩篇共 41 張不同原幀、44 次引用；全部 22 題正解位置已輪替。

## 來源與進度

- sources/notes/author-math-transformer-acquisition.json：兩片影片完整 catalog 物件、原課程 occurrences、media/字幕/metadata 路徑，及既有 60 頁 PDF/text/slides；root 可合併 sources/catalog.json。
- sources/notes/author-math-transformer-read-20261110.md：884+1676 段字幕全文範圍、60 頁 PDF、50 張候選逐圖檢視、片尾時間差與口誤修正、第一手補充來源範圍。
- sources/production/author-math-transformer-20261110.json：n9TlOhRjYoc、N6aRv06iv2g 標 complete；含逐幀 lesson/section/秒數。課表項 ml2021-spring-block-020、ml2021-spring-block-022 同步完成。
- sources/notes/author-math-transformer-peer-20261110.json：root 的完整正文／數值 peer 與最後寬表變更。
- 兩支字幕 JSON、metadata JSON 已加 reviewed=true 與 review_path，原 cues 與時間保留。
- 本輪未跑 ASR；兩支原片 native 960×720，既有 PDF 沿用。

## 實驗

- experiments/math_transformer_seq2seq.py
- experiments/output/math-transformer-seq2seq/results.json
- 15 組，CPU 2 threads、float64、Torch 2.15.0+cpu；最後執行 exit 0。
- Root 已逐行校閱程式與 827 行結果。
- NAT marginal 從 joint 推得；greedy 精確 assert [1,2,3,4,5,6]；兩層模型完整/逐前綴 logits 差6.66e−16。
- 固定一對資料120步SGD：平均loss2.708471714→0.053655887。

## 圖文與公式驗收

- sources/notes/author-math-transformer-generation-render-check.json：144 式實際 KaTeX 通過，HTML 公式保留、92引用已檢查。
- sources/notes/author-math-seq2seq-training-decoding-render-check.json：135 式實際 KaTeX 通過，HTML 公式保留、59引用已檢查。
- 正式版 audit 的唯一缺項為尚待落檔的 machine-translation-workshop 站內引用；HW5 正式檔落地後，root strict build 可一併核對。
- 較寬表有 table-scroll/min-width、tabindex=0、role=region、aria-label；沒有新增可見說明標籤。
- root 接手共享 build/catalog/routes/app、實頁圖像放大、手機寬度、鍵盤與題目解析。

## 其他交叉覆核

- sources/notes/math-cross-machine-translation-20261110.md：HW5 helper 全529行、results全509行、原notebook cells51/54/57/68/70全文，指定數學通過。
- 接續覆核 root Attention 主篇與應用篇；不修改 root 草稿。
