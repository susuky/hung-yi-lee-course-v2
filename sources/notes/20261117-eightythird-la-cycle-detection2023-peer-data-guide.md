# 83：2023 Cycle Detection 增補的互審資料

目標講義：`cycle-detection-homework-2021`。本批擴寫既有講義，保留既有 62 主節、60 全解與 24 MC，新增 2023 的來源、版本差異、實際程式與練習。共用正式檔由 root 整合。

## 已完成來源

- root 完整來源 checkpoint：`c4bbc186dff4427785f4b6d78ab40829`，actual exit 0。
- 作者 source checkpoint：`7782bfb5ed3e4dc1b966b4a2a712ce16`，actual exit 0。
- `sources/notes/20261117-eightythird-la-cycle-detection2023-author-source-reading.json`：26 PDF 全文／原尺寸、23 Notebook 格、40 judge 行、96 ASR cues、52 native（26 PDF＋26 原幀）。
- `20261117-eightythird-la-cycle-detection2023-source-selected-assets.json`：16 採用原幀。
- 原片 `xlBaEkP8wiY` 全長 2985.227029 秒；0–512.3 秒 Colab 教學已由 82 納入另一篇，本批擴寫 512.3 秒後 HW1。
- 官方函式的逐字來源：`20261117-eightythird-la-cycle-detection2023-official-function-source.json`。原始檔保留在 `sources/code/la2023-cycle-detection/`。
- 2023 原函式會保存第一條邊；重複抽樣仍 break；尺寸初始化在 for 外。get_p1/get_p2 各 10 張。judge 使用從 0 開始的索引。
- 影片保存的 0.132039 秒混合 AC/Bug，與官方 Notebook execution 23/24 的全 Bug 是不同保存狀態。
- 2023 原影片 2743.76 秒明確允許 DFS。兩題介面不同，判環演算法可以共用。

## 穩定核心與主資料

- 核心：`experiments/cycle_detection2023.py`，485 行。
- 主資料：`experiments/output/cycle-detection2023/main/calculations.json`。
- 主程式 `68b5ff1299074602adaa07f40c9e3b58`，actual exit 0，觀察程序 `f52847ab54524530aaa021d982347645`。
- 25 packets／243 arrays／26,669 values；232 arrays 有 exact。
- 第一次執行 `7e19d8c2e7cf4bc8abc3a52a145a53b0` exit 1，原因是記錄器給無參數 closure 多傳 m；`73d2756d14094a10bd49778ee8335aa8` 修正後才首次成功產生主資料。

### Packet schema

`cases[name]` 含 `kind, parameters, arrays, exact, shapes, types, info`。
所有 arrays 為二維；0 列矩陣的真實形狀由 shapes 保留。
integer／Fraction 的精確字串逐元素存在 exact；arrays 是顯示用數值。
judge 的實測秒數為 float，請驗證有限、非負及呼叫範圍，不要求其他機器重新得到相同時間。

### 關鍵驗算

1. generator_one/five：真的 exec 兩年官方 gen_graph，在同種 RandomState 下產生相同候選端點。
2. scripted：真的 exec 2023 gen_graph，以固定端點串注入 rng，記錄自環、重複、反向邊與保留數。
3. expectation：C=n(n−1)，期望不同邊數 C(1−((C−1)/C)^k)，以 Fraction 保存。
4. dimensions：真的 exec 官方 gen_graph_list，末端 gen_graph 改成記錄參數，確認只抽一次尺寸；沒有配置大型圖。
5. batch_fixed/redraw：小尺寸版本沿用原 gen_graph；初始化位置可切換，全部邊列表已保存。
6. seeds：真的 exec get_p1/get_p2，gen_graph_list 接十張小圖；種子 82010541/82010542。
7. deadlock：2k 節點資源環及 k 節點等待環；取消一條等待邊後無環。
8. interface：P1/P2 adapters 共用 iterative DFS，另用 Kahn 驗；小圖也執行原 convert_p1/p2。
9. queue：每輪係數非負、`coeff @ original_B = queue_B`；重複端點可由不同路線產生。
10. judge：保存的 2023 judge 原碼真的執行，以五個小圖替換產圖，原轉換器與 NetworkX 保留；stdout、返回型別、事件順序與實測時間均保存。
11. grading：這是明列時間參數的情境計算，不是硬體 benchmark。
12. memory：N=M=12000 的 CSR 實際配置，完整邊列表已保存；稠密位元組只依形狀估算。
13. retained：讀取原 Notebook 保存輸出並解析 counts/time，明列 source snapshot。

## 四套穩定資料與執行

| 資料 | 路徑（experiments/output/cycle-detection2023/ 下） | packets | arrays | values | exact arrays |
|---|---|---:|---:|---:|---:|
| main，seed103 | main/calculations.json | 25 | 243 | 26669 | 232 |
| Notebook baseline，seed107 | notebook-seed107/calculations.json | 25 | 243 | 26653 | 232 |
| Notebook default controls | notebook-seed107/editable-controls.json | 13 | 116 | 25275 | 114 |
| author modified controls | author-controls/editable-controls.json | 13 | 109 | 1486 | 107 |

- 整本 Notebook：notebooks/20261117-cycle-detection2023.ipynb，31 cells／15 code／13 PNG。原 06d6e0bc7a5746fcbc1580b0a4431901，actual exit 0；觀察 a7fd58a7c1214d5bbb7a02d1345226df。
- Notebook 預設結果：sources/notes/BASE-notebook-run.json、-notebook-text.json、-notebook-images/。BASE 換成本檔完整 prefix。
- author controls：原 c261ac4dd45144f88ae4d11fbc0da678，actual exit 0；觀察 ea16bd4b93974b019d459c7779638e67。13 格全部 35 欄均改值，實際程式取自正式 NB，未重跑 baseline。
- author report：sources/notes/BASE-author-controls.json，逐欄前後值、圖檔、原格索引全記錄；-author-controls-text.json 保留實際 stdout。
- spec：.qa/BASE-notebook-spec.json；正式控制格 5,7,...29；setup=1、baseline=3。peer 可跳過 baseline，setup OUTPUT_MODE=custom 並指定自己的輸出資料夾。
- 所有 cell errors、stderr 為空；kernel manager 啟動階段的通用提示保留於原 process output。

## 圖與局部修正

- experiments/cycle_detection2023_figures.py；19 張 main 的 manifest 在 main/figures/manifest.json，原 PNG 同目錄，WebP 在 assets/diagrams/cycle-detection2023/。
- 原 render 9f3b7eb7430d4df3a7e633df236638d7，actual 0；expectation y 標籤的 U+2212 缺字已改 ASCII 減號，只有圖06局部刷新 0a655f72f5084f0399c346b894f07564，actual 0。
- 圖15右下圖例擋住最後事件點，已移右上空白區。原 4a79214a209841fe9770a0da4183dfaf actual 0；正式 NB 與 author-modified NB embedded 同步，既有 controls 沒有 timer renderer，輸出不用改。
- 作者已逐張 native 看完19張 main、13張預設 NB與13張改參圖；圖15新版亦 fresh 通過。author-native-review.json 記錄45張計算圖與52張來源圖，共97張。
- 採用原幀16張；1506秒 alt 已把含糊的「第2欄」改成「節點2那一欄」。該原例邊為0→2、1→0、2→1、3→1，A³最後列為(0,0,1,0)。

## 正文與練習

- .qa/BASE-author-part1.json、part2、part3：25新增正文。既有主體保留，不重造完整循環證明。
- .qa/BASE-practice-items.json：新增第61–72題，12完整解答。
- .qa/BASE-mc.json：新增8題，索引[2,0,3,1,1,3,0,2]，每位置2題。
- experiments/cycle_detection2023_solution.py 是正文刊出的完整迭代 DFS 與兩個 CSR 介面；正文另一份 small_graphs 程式會直接從 HTML 抽出實執。
- 練習與刊出程式原 0cdca3577a8b467fb45721c31b87a8eb actual 0；82 arrays／959 exact values，49 比較群組／337 比較值。兩份刊出程式從 HTML 抽出實執，另外實跑原官方 judge 六次。報告 BASE-author-practice-numerics.json。

## 最終交接

- sources/notes/20261117-eightythird-la-cycle-detection2023-additions.json：27新節、8MC及精確 judge 句子修正。
- sources/notes/20261117-eightythird-la-cycle-detection2023-lesson.json：完整候選99節／72全解＋32MC／99圖。
- sources/notes/20261117-eightythird-la-cycle-detection2023-selected-assets.json：35新圖，尺寸全部取目前實際檔案。
- sources/notes/20261117-eightythird-la-cycle-detection2023-draft.html：只展示本批新增內容，第一圖 eager/high，pre與表格具鍵盤焦點。
- sources/notes/20261117-eightythird-la-cycle-detection2023-author-qa.json、sources/notes/20261117-eightythird-la-cycle-detection2023-author-math-qa.json：125式0錯0警告，所有local link／alt／尺寸通過。
- 20261117-eightythird-la-cycle-detection2023-handoff.json/.md：全部路徑、counts、原process與actual exit。
- 單點刻度修正 d9ad980db9bb47639fcb88823ac63118 actual0，peer原案刷新67ad81415d5f49f487ff874d9b8e8d81 actual0且native通過；預設／作者控制圖皆為多點，無需重跑。
