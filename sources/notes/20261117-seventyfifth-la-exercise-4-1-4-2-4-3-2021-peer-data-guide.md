# 第75批：基底、直和與矩陣空間

- BASE：20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021
- lesson：basis-direct-sum-exercises-2021
- 作者：/root/resume54_author
- 狀態：作者已完成，獨立 peer 正進行。

## 正式作者交接

- 完整講義：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-lesson.json
- 可開啟的 HTML 草稿：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-draft.html
- 圖說與 alt：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-selected-assets.json
- 36 詳解：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-practice-items.json
- 24 MC：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-mc.json
- 來源閱讀：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-author-source-review.json
- 原尺寸檢圖：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-author-native-review.json
- Handoff：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-handoff.json

58正文＋6練習節；31原幀、5官方頁、26實算圖；36全解、24MC。全部公式已用repo KaTeX實際渲染，1010式零錯誤零警告。

## 程式與保存資料

- 核心：experiments/basis_direct_sum2021.py
- 作圖：experiments/basis_direct_sum2021_figures.py
- Notebook：notebooks/20261117-basis-direct-sum2021.ipynb
- 41格、20 code，18 PNG；全部 code 已實際執行。

- main：experiments/output/basis-direct-sum-exercises-2021/main/calculations.json
  37 packets／1230 arrays／6172 values；56 RREF／95 row operations。
- notebook_seed95：experiments/output/basis-direct-sum-exercises-2021/notebook-seed95/calculations.json
  37 packets／1220 arrays／6082 values；56 RREF／90 row operations。
- notebook_custom：experiments/output/basis-direct-sum-exercises-2021/notebook-seed95/editable-controls.json
  18 packets／641 arrays／3372 values；32 RREF／57 row operations。
- author_controls：experiments/output/basis-direct-sum-exercises-2021/author-controls/editable-controls.json
  18 packets／578 arrays／2179 values；32 RREF／35 row operations。

合計：110 packets／3669 exact arrays／17805 values／176 RREF／277 row operations。seed95與main的生成例列運算數不同，請依各自保存矩陣計算。

## Packet schema

cases/fresh 每個 packet 有 arrays（數值）、exact（精確字串）、shapes（含零欄形狀）、info。
info.row_reductions[name] 保存主元位置、每一步 operations、state_arrays、elementary_arrays、initial_array、left_array。
每一步列運算與累積左乘矩陣都已存；n×0空基底請依shapes還原。

核心函式：basis_test、basis_change、replacement、tail_sums、basis_extension、image_basis、split_spaces、product_spaces、row_null、least_norm、norm_square、generated_direct_sum。

- basis_change 的 U 欄獨立，C 可奇異；此時新向量組可能失去方向，目標的係數可多解或無解。
- replacement 的替換欄從1起算，det(C)=該位置的替換係數。
- tail_sums 的 C 是下三角全一，逆為相鄰差分。
- basis_extension 保留 L，從原始 [L S] 取主元欄。
- image_basis 同時保存全域與限制映射的單射條件及失去的方向。
- split_spaces 的 V/W 是兩邊各自的基底矩陣，允許空基底；kernel([V W]) 與交集方向完整保存。
- product_spaces 保存欄空間／核包含係數、Im(B)∩ker(A)、秩損失、轉置秩與零度。
- row_null 使用實向量，保存基底、正交投影、分量與長度。
- least_norm 完整保存核基底，PARAMETERS 是沿第一個核方向取樣。

## 實際改參數

18格全部47欄已換值並執行，包含空基底、奇異但可表示的 C、零映射、目標超出和空間、零矩陣、矩形乘積、滿欄秩、單點最短解、零向量與一維零子空間。
- control索引：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-notebook-controls-index.json
- spec：.qa/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-notebook-spec.json
- 作者控制腳本：.qa/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-author-controls.py
- 作者控制報告：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-author-controls.json

- cell 5／basis：U, TARGET
- cell 7／change：U, C, OLD_COORDINATES
- cell 9／replacement：U, COEFFICIENTS, REPLACE_COLUMN, OLD_COORDINATES
- cell 11／tails：U, OLD_COORDINATES
- cell 13／extension：L, S
- cell 15／elimination：L, S, STAGE
- cell 17／image：A, U, COORDINATES
- cell 19／split：V, W, TARGET
- cell 21／projections：V, W, TARGET
- cell 23／overlap：V, W, TARGET, PARAMETERS
- cell 25／product：A, B
- cell 27／kernels：A, B
- cell 29／nullity：A, B
- cell 31／transpose：A, B
- cell 33／row_null：A, TARGET
- cell 35／least_norm：A, b, PARAMETERS
- cell 37／norm：VECTOR
- cell 39／generated：DIMENSION, V_DIMENSION, SEED, BOUND

## 來源與範圍

兩份官方教材21 PDF頁／21PPT頁／179個數學物件／2 notes全讀；54內嵌PNG含22 ink fallback全部native讀完。
主長片6386.764626秒174cues、短片261.990748秒9cues已完整閱讀；1111候選與38contacts全看，35個原尺寸候選讀過（含交74的6張）。
F1FctyDLW6U由76取得；本篇只讀完整0–1490.59秒Q83/84範圍，另讀到1521.12的轉場語境，共48cues，8native中採6張。source_mapping保留additional範圍，不改76的整片claim。
- 補錄詳記：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-continuation-source-reading.json
- 靜音與補錄分類：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-root-audio-review.json
- 4.1補幀交74：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-4-1-source-supplement.json

書面補解：4.2 Q74完整證明、Q78；4.3 Q76、Q78。Q83/84現有11/05續講原片。

## 新題與刊出程式

- 精確資料：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-practice-calculations.json
- 記錄：sources/notes/20261117-seventyfifth-la-exercise-4-1-4-2-4-3-2021-author-practice-checks.json
31題166 arrays／572 exact entries，110 comparison groups／278比較值；另外5題為一般證明。
正文與第36題刊出程式都直接擷取成檔執行，stdout逐字相同。

## 原程序（已親讀 actual exit 0）

- source_checkpoint：b2f2438d801046c89eb47eaa39cdd1df
- primary_asr：28223b89d2f34e4280e31a0af480568f
- primary_frames：93d87cca9e294352b6b7d2e2a5685ff3
- main：8f0f0dbb30b541df887321ade5e11146
- main_figures：d550281244e041eb81444b50983cf0ce
- notebook：e4cf57cc17da493499f4ed068e987ead
- author_controls：db807c034a694e40894c04ff7df20a5c
- figure_only_refresh：73848fa1bef04c97a5582e23c81517e5
- continuation_asr_read：55e8030c709b4c98a39a43e50be12f4b
- continuation_adoption：0c75ba87c19f4953b26a95b7f2bbd83a
- basis_matrix_notation_fix：24813ca0e6ef4131a377555846cb852c
- practice_calculations：5ea64e3e61694e66b5dfe06e02ec2203
- assembly：343fe49e8acb4c0fbdf47e2100d37060
- notebook_wording_fix：f90c07018a4a463c92b36408bf6eed3f
- katex：5a01e0afff144c1895470589fb6ca590

圖面最後局部刷新只用保存 exact packets：main1–5/12/22/23，NB5/7/9/19/31/33，author1/14/15。其餘圖保持原輸出；數值資料未重建。
Notebook的change markdown已同步spec/generator，C奇異時稱新向量組。

## 交接事項

獨立 peer 完成後由root做正式 content/catalog/routes 與真瀏覽器測試。作者未改共用檔。先備與related已用現成ready lesson IDs；74子空間篇列在pending_related，root正式整合時可接入。

作者 finalizer：b352cd0f98f540b7941b7abb57953b82，親讀 actual exit 0。
