# 86｜2023 DCT 工作流程：獨立覆核資料入口

作者主程式已實際完成：`7dd2a964ef87498681d7a2f4dde922ec`，exit 0。原 observation `b58e3ce6dc574988b23969c43859ab9e`。不需重跑 main。

## 範圍與來源

既有講義 `cosine-transform-homework-2021` 保留 DCT 完整證明、28 計算圖與49格演算法 Notebook。本批增補2023官方 Notebook、repo路徑、目前TODO與保存輸出的差別、真實執行流程。
2023錄影為 NTU COOL 登入頁：recording_read=false，completed_video_ids=[]；2021原Colab缺口另行保留。
來源包：`sources/notes/20261117-eightysixth-la-cosine-transform2023-root-source-preparation.json`。
作者全文／原尺寸閱讀：`sources/notes/20261117-eightysixth-la-cosine-transform2023-author-source-reading.json`。
原始碼：`sources/code/la2023-cosine-transform/repository/{p1.py,p2.py}`。
原始NB：`sources/code/la2023-cosine-transform/LA_2023_HW3.ipynb`。
核心直接嵌入63已執行的完成碼，未另外實作DCT。

## 核心與 main

`experiments/cosine_transform2023_workflow.py`。
`experiments/output/cosine-transform-2023-workflow/main/packets.json`，12案例。
每個packet為 kind、settings、observations、arrays（JSON數值）：
- directory：實際子程序的相對路徑第二次失敗／絕對路徑兩次成功。
- signal：官方1000點，以float32讀成(1000,1)。
- starter_p1：目前原碼在main使用未定義a，exit1。
- starter_p2：目前原碼np.float在本環境報AttributeError，exit1。
- starter_p2_compatible：只改np.float後，在未完成gen_basis的B報NameError。
- dependency_unfinished/complete：完整p2配未完成／完成p1，後者8×8全128、非零比例0。
- p1_official：真正執行完整p1，另沿同一函式保存x/a/f1/f3與五個索引。main/ p1_run/results/ 有三張640×480實際PNG。
- p2_official：真正執行512×512官方測資，比例0.15071487426757812，main/official_p2/results/reconstructed.png。原程式以float圖交OpenCV寫PNG，實際stderr保留CV_8U轉換訊息。
- p2_small：16×16圖，左上8×8為168，其餘128，比例1/256；保存輸入與實際解碼輸出像素。
- fresh_process：儲存3後執行，再儲存11後重新啟動Python。
- deliverables：兩個已完成程式放同一資料夾，仍保留sys.argv。

所有子程序保存真正argv/cwd/returncode/stdout/stderr。教學中的未完成程式故意保留實際非零結束碼；外層資料蒐集正常完成。

## Notebook

Spec：`.qa/20261117-eightysixth-la-cosine-transform2023-notebook-spec.json`。
Generator/executor：`.qa/20261117-eightysixth-la-cosine-transform2023-notebook-build-execute.py`。
Public：`notebooks/cosine-transform-2023-workflow.ipynb`。
Modified：`.qa/20261117-eightysixth-la-cosine-transform2023-notebook-modified.ipynb`。
19cells/9code、8控制18欄。所有modified欄位都實際改值（含空白路徑與負倍率）。
Default原程序 `a16a3fbc55cc429cac030d66bafc6a9c`；modified `1095ed7420d84f37912d4a006f34a8da`。兩個原程序均已親讀 actual exit 0；各4PNG、cell errors/stderr空。
資料：`experiments/output/cosine-transform-2023-workflow/notebook-{default,modified}/packets.json`。
執行紀錄：`sources/notes/20261117-eightysixth-la-cosine-transform2023-notebook-{default,modified}-run.json`。
全文輸出：同prefix `-text.json`。
圖片：同prefix `-images/cell-NNN-NN.png`。
控制索引3/5/7/9/11/13/15/17，參數依spec；每次remember只更新該名稱的packet。

獨立互審可讀現有packet；真改參數只執行初始化與8實驗格，不需重建舊63全部數據。


## Final author handoff

Assembly: sources/notes/20261117-eightysixth-la-cosine-transform2023-assembly.json; lesson: sources/notes/20261117-eightysixth-la-cosine-transform2023-lesson.json.
24 sections: 20261117-eightysixth-la-cosine-transform2023-part1.json / -part2.json.12 solutions: -practice-additions.json;8 MC: -mc-additions.json.
Actual published Q48 + math: 20261117-eightysixth-la-cosine-transform2023-author-practice-execution.json, original e9df31d2e5f546edbb10ed61b0c92089 exit0.
Native28: 20261117-eightysixth-la-cosine-transform2023-author-native-review.json. KaTeX53: 20261117-eightysixth-la-cosine-transform2023-author-katex.json.
Small p2 display width256 is metadata only, original 1cd1ea57fea849f98a4149e1ef4de597 exit0.
Source review/read and full handoff: 20261117-eightysixth-la-cosine-transform2023-author-source-review.json / -source-read.json / -handoff.json.
