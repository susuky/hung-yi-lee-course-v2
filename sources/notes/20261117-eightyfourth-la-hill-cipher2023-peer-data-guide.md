# 2023 Hill Cipher workflow：獨立互審資料

- BASE：20261117-eightyfourth-la-hill-cipher2023
- 既有 lesson：hill-cipher-homework-2021；本批新增2023操作段，不重建舊篇數學。
- 核心：experiments/hill_cipher2023_workflow.py
- 原始 main 逐字取自 sources/code/la2023-hill-cipher/LA_2023_HW2.ipynb cell3。
- 整數模運算沿用已通過的 experiments/hill_cipher2021_solution.py；MATH_SOURCE / P1_COMPLETE_SOURCE / P2_COMPLETE_SOURCE 均由原函式擷取。
- 原 main 程序 f0062660033e405bbe2b3806e1737b48，親讀 actual exit0：14 cases、82 個真實 IPython cell。
- 只刷新 history_after_must_run、complete_package 的原程序 3ea5d51dcc7747b899095f794a956eae，親讀 actual exit0。其他12案沿用。
- 主資料：experiments/output/hill-cipher-2023-workflow/main/results.json。
- 原生 IPython 9.18.1；numpy、sympy 使用既有 .qa/torch-env。
- 所有 case 記錄 settings、每個 cell 的 source/execution_count/stdout/stderr/result/error/out_keys，及 facts。
- 教學預期錯誤保留在內層 cells；外層 Notebook 不會因這些預期案例停住。

## 已實跑主案

- official_format
- official_left
- official_right
- missing_separator
- final_newline
- definition_order
- return_contract
- history_p1
- history_p2
- history_after_must_run
- dependency_p1
- dependency_p2
- complete_package
- synthetic

新 format 例：P1=OD,_A_SNOWBALL_；P2金鑰=21 6 9 2 26 20 28 23 19；P2明文=TH_VILENE。left/right沿2021同測資，在2023原main再跑。

history_export 真正執行 %history -l 1；匯出檔案的 source 供直接閱讀，未做整檔相等驗證。Must Run 案最後一格實際為 stu_id='DEMO' 與 main(stu_id) 兩行，匯出結果也是這兩行。export_dependency 另開新IPython命名空間，定義載入成功、呼叫時 NameError: mod_inv，補入原模反矩陣後再次呼叫成功。

complete_package 真實建立 ID_HW2/ID_ans.txt、p1.py、p2.py 與ZIP；列出ZipFile.namelist()和解碼後四行，再在兩個新namespace實際呼叫匯出函式。Windows原main自然寫CRLF；展示ZIP答案用splitlines()讀四行，保留原main程式。

另有一個支持參數組合的實際觀察：
sources/notes/20261117-eightyfourth-la-hill-cipher2023-both-input-flags-observation.json。
刪掉中間空行且加檔尾換行後，剛好仍有六項；main把資料錯位，回傳錯金鑰29 28 6 8 10 17 10 22 20與空末行。此項由原3ea5...實執，講義會列出具體切片結果。

## Notebook

- 生成與執行：.qa/20261117-eightyfourth-la-hill-cipher2023-notebook-build-execute.py
- 宣告：.qa/20261117-eightyfourth-la-hill-cipher2023-notebook-spec.json
- 公開本：notebooks/hill-cipher-2023-workflow.ipynb
- 變參本：.qa/20261117-eightyfourth-la-hill-cipher2023-notebook-modified.ipynb
- default原程序 a05b46af1a2c45609a5883c7ebeb28a2；modified原程序782371c7a3a34d5896ba2bfbc7759543；兩本均已親讀 actual exit0，各10個外層code、56個內層IPython cells，9組25欄全部完成，cell errors/stderr皆空。
- 21 cells、10 code（setup＋9實驗）、9組25欄參數；不硬加PNG圖。
- 保存資料：experiments/output/hill-cipher-2023-workflow/notebook-{default,modified}/packets.json
- 每格實際檔案：.qa/BASE-notebook-{variant}/hill_cipher_2023_workflow_results/
- run/text完整輸出：sources/notes/BASE-notebook-{variant}-run.json / -text.json
- 每個實驗可獨立重跑，PACKETS以名稱更新整組，不做prefix刪除。

| cell | 名稱 | 參數 |
|---|---|---|
| 3 | official | FIXTURE, STUDENT_ID |
| 5 | input_shape | FIXTURE, BLANK_LINE, TRAILING_NEWLINE |
| 7 | definition | FIXTURE, PLACEHOLDER |
| 9 | return_value | FIXTURE |
| 11 | history_definition | TARGET, FILENAME, FIXTURE, COMPLETE |
| 13 | history_other | TARGET, PRECEDING, FILENAME |
| 15 | helper_dependency | TARGET, FIXTURE |
| 17 | synthetic | P1_KEY, P1_PLAIN, P2_KEY, KNOWN_PLAIN, P2_PLAIN, STUDENT_ID |
| 19 | package | FIXTURE, STUDENT_ID |

fixture三選一format/left/right；target=p1/p2；preceding=definition/must_run/print；complete可True/False。兩個輸入格式布林可任意組合，記錄原main真正行為。合成已知明文需9字且模31可逆；文字使用31字母表，P1/P2新明文按末字補成3的倍數。KEY可用整數負數；兩把金鑰須模31可逆。

## 來源與圖片

- 根來源包：sources/notes/BASE-root-source-preparation.json / -root-video-reading.json。
- 作者全讀：sources/notes/BASE-author-source-reading.json。
- 官方PDF26頁、2023 NB22格10code、2022參考NB22格11code、原ASR71 cues全讀。
- 原434候選與15contacts：全部contacts native；作者26候選操作幀、26PDF均native。
- 最終21原幀：sources/notes/BASE-selected-frames.json；含caption、alt、1280×720與assetpath。
- 重要階段：2346是未改名中途，2502才是最終ID_HW2三檔；2046/2058實為P1畫面未採，2034採提供函式的折疊區塊；2262是P1匯出完成。
- 2023影片 owned/completed 僅legacy-la2023-fall-t02-r004-1；課表僅la2023-fall-t02-r004。正式資料由root更新。

## 作者新增題目與最後閱讀

29節新增正文、12全解（37–48）、8MC已齊，原稿 .qa/BASE-author-part1.json…part3.json、-author-practice.json、-author-mc.json。兩個刊出函式從HTML直接擷取實執，三套官方測資逐項讀回；新Q38/39/46/48逐值精算見 -author-published-code-and-numerics.json。default與modified全部輸出作者已逐格讀完，原閱讀279af450f9304dde87654aae1f780668／41197c830ebd4852b29ae7fa3dcafe5f actual0。所有新21原幀與26PDF、15contacts已native。kernel啟動層的原始警告保留在原process；兩本cell stderr均空。
