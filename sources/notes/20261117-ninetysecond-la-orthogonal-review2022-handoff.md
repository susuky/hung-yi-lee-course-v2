# 第 92 批交接：正交化後，特徵方向怎麼變？

主章 orthogonal-basis-2016 保留原本 60 節、60 題與第 93 批三張原幀，新增 12 節正文、2 節練習、12 題詳解與 8 題互動題。候選合計 74 節、80 題、60 圖。

本批共用 11 張原片幀、5 張實算圖；主章新增 9 圖，orthogonality-2016 新增 2 圖，orthogonal-complement-exercises-2021 新增 5 圖。

從 A=[[1,1],[0,2]] 出發，先算正序與倒序的 GS，再推保留條件、實對稱矩陣、重根空間，以及 QᵀAQ=RDR⁻¹ 的上三角表示。每題都有完整推導。

Notebook 有 24 格，其中 12 格程式全部執行；8 組控制、30 欄可修改，每次輸出 8 張圖。作者已完成預設與全欄改值兩組，16 張輸出逐張原尺寸閱讀。root 接獨立數值與第三組 Notebook。

正式整合請使用 available_files 中的腳本；作者尚未修改 catalog、outline、routes 或正式講義。腳本會使用當下正式檔，保留第 93 批共享來源與課表 SNT7LAGsLDY 的既有歸屬。

## 檔案

- full_candidate: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-lesson.json
- additions: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-additions.json
- new_main: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-new-main.json
- practice: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-practice.json
- mc: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-mc.json
- source_reading: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-author-source-reading.json
- selected_assets: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-selected-assets.json
- author_qa: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-author-qa.json
- native_review: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-author-native-review.json
- raw_preview: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-raw.html
- draft_preview: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-draft.html
- notebook: notebooks/20261117-orthogonal-eigen-review2022.ipynb
- notebook_spec: .qa/20261117-ninetysecond-la-orthogonal-review2022-notebook-spec.json
- notebook_runner: .qa/20261117-ninetysecond-la-orthogonal-review2022-build-notebook-resume.py
- author_changed_notebook: .qa/20261117-ninetysecond-la-orthogonal-review2022-author-changed.ipynb
- notebook_run_report: sources/notes/20261117-ninetysecond-la-orthogonal-review2022-notebook-run.json
- core: experiments/orthogonal_eigen_review2022.py
- figures: experiments/orthogonal_eigen_review2022_figures.py
- main_calculations: experiments/output/orthogonal-eigen-review2022/main/calculations.json
- main_arrays: experiments/output/orthogonal-eigen-review2022/main/arrays.npz
- figure_manifest: assets/diagrams/orthogonal-eigen-review2022/manifest.json
- default_calculations: experiments/output/orthogonal-eigen-review2022/notebook-default/results/calculations.json
- changed_calculations: experiments/output/orthogonal-eigen-review2022/notebook-changed/results/calculations.json
- integrator: .qa/20261117-ninetysecond-root-integrate.py
- finalizer: .qa/20261117-ninetysecond-root-finalize.py
