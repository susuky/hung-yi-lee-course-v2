# 第 63 篇：獨立數值與 Notebook 互審指南

BASE: 20261117-sixtythird-cosine-transform2021
Lesson: cosine-transform-homework-2021
Windows cwd: C:\Users\hpisj\learn_cs\李弘毅class

## 已穩定的成品與原程序

- 核心：experiments/cosine_transform2021.py
- 繪圖：experiments/cosine_transform2021_figures.py
- Notebook：notebooks/cosine-transform-homework-2021.ipynb
- Notebook 規格：.qa/20261117-sixtythird-cosine-transform2021-notebook-spec.json
- 主計算原 79b9f88fcf554733a5a67ef1c5cd3e33，作者親讀 actual exit 0；28 cases / 342 arrays / 1,407,020 values，含 8 fresh cases。
- 28 主圖原 c735cdada4544793b0306404bc71c832，actual exit 0。當時輸出含缺少候補 Noto family 的搜尋訊息；其後字型設定已移除該候補，使用 Windows 已安裝的 Microsoft JhengHei / DejaVu Sans。圖檔實際以既有字型產生。
- Notebook 生成原 e0b70038f4d2460a9db6c49995708f51，actual exit 0。
- Notebook 全執行原 e6bd9d91774f43e88b6cfbe0221c6ad3，作者親讀 actual exit 0；49 cells / 24 code / 24 PNG，全 24 code 執行成功，22 editable controls。
- 作者來源／題目核算原 43af53d611ee419daeba14e6ad3a4c50，actual exit 0；74 exact groups / 154 exact values；27 numeric groups / 263,921 values。包含 SciPy 正規化 DCT 對照及來源原始數據。這份可協助定位題目值，獨立 peer 請自行重算。

## 保存資料

以下每個 stem 同時有 .json 與 .npz：

| Stem | Cases | Arrays | Values |
| --- | ---: | ---: | ---: |
| experiments/output/cosine-transform-homework-2021/main/calculations | 28 | 342 | 1,407,020 |
| experiments/output/cosine-transform-homework-2021/notebook-seed83/calculations | 25 | 305 | 68,159 |
| experiments/output/cosine-transform-homework-2021/notebook-seed83/editable-controls | 22 | 257 | 108,163 |

三套共 904 arrays / 1,583,342 values。Notebook baseline 的 include_official=False，避免再次放入整張 512² 圖；可調格子另使用嵌入的官方資料，預設裁切 64²。請沿用上述既有保存結果，不重跑 core.build 或整本 Notebook。

JSON 頂層 cases 是具名 packet：kind、parameters、info、exact、arrays。每個 arrays[name] 給 key、shape、dtype；NPZ 完整 key 為 case_name + '__' + array_name。數值陣列存在 NPZ。load_bundle 方便作者讀取，但獨立 peer 可直接 np.load 與讀 JSON。

## 數學介面

- basis(N)：B[n,0]=1/sqrt(N)；k>0 時 sqrt(2/N)*cos(pi*(n+.5)*k/N)。n 為列，k 為欄。N 為正整數。
- signal(x,keep=None,top=5,fs=None)：a=B.T@x；top_indices 先按 abs(a) 由大到小取 top 個，再按索引升冪。keep=None 使用 top_indices，否則指定互異索引。0<=top<=N；keep 可為空。fs 若提供需為正有限數。
- signal 的 energy 四項依序是原訊號平方和、完整係數平方和、保留係數平方和、殘差平方和。selected_components 的第 j 欄為 B[:,top_indices[j]]*a[top_indices[j]]。basis_selected 為相同欄的單位基底。N<=64 才另保存完整 B、gram、projector。
- sparse_signal(N,indices,values,keep)：先依 indices 原輸入順序將 values 放入 a，再算 x=B@a，接 signal。indices 不重複、範圍 0..N-1；values 等長。
- ordinary_cosines：第 j 個普通成分為 amplitude[j]*cos(2*pi*n*frequency[j]/N+phase[j])；frequency 是整段中的週期數，phase 為弧度。ordinary_components 保存各原始成分，fft_real/imag 保存 rfft。
- gain_filter：T=B diag(gains) B.T；filtered=T@x；twice=T@filtered。gains 與 x 等長，可含負值。
- two_dimensional：BM.T@image@BN；columns_first=BM.T@image，rows_first=image@BN，逆轉換 BM@A@BN.T。輸入可為任何非空有限實數矩陣。
- outer_pattern(M,N,k,l)：outer(BM[:,k],BN[:,l])，兩索引需在各自尺寸內。
- quantization(values,steps)：np.rint(values/steps)，ties to even；dequantized=integers*steps。steps 正數且等長。
- block：8×8；centered=I-level；A=B8.T@centered@B8；Q=table*scale；quantized=rint(A/Q)；dequantized=quantized*Q；reconstructed=B8@dequantized@B8.T+level。rounded=clip(rint(reconstructed),0,255).astype(uint8)。scale/table 皆正；level 可為任何有限值。
- image_blocks：H/W 為 8 倍數；tiles=I.reshape(H//8,8,W//8,8).transpose(0,2,1,3)。逐塊按上式處理，coef/quantized 再依同一位置排回 H×W。level 固定 128。
- image_blocks.info 的 mse_float/psnr_float 用浮點重建；mse_rounded 用 rint+clip 後整數影像。零 MSE 時 psnr_float 為 null。pixel_error_energy 與 coefficient_error_energy 應吻合。
- quality：對每個正 scale 實際跑 image_blocks。metrics 三欄：nonzero_fraction、mse_float、mse_rounded。保留完整浮點／整數重建堆疊。
- patterns：平滑斜坡、直線邊界、棋盤格三張；保留左上 keep×keep。N>=2、0<=keep<=N。
- zigzag_case：沿 r+c 對角線往返，偶數對角線反轉列順序；保存 indices、values、nonzero_indices。info 的 pairs 是連續零個數與下一個非零值的概念表示，末尾 EOB。

## 來源對照重點

- 來源整包 sources/notes/20261117-sixtythird-cosine-transform2021-source-preparation.json/.md。
- 影片 EoG-PiHAhHI，主 69 ASR cues 已完整讀；PDF/PPT 各 34 頁。根據原片取得真正 DanielLin94144/Linear_Algebra_2021fall_Hw3 repo。
- 官方 signal top5 = [80,134,204,560,711]；signed coefficients = [22.184359136160737,21.867164810529793,21.222434973812803,14.253233715671486,-12.816871485214154]。
- 原 x 是 1000 點普通 cosine [40,67,102,280,355] 之和，和 DCT 半格取樣基底存在相位差；本篇保留這個來源差異。
- 官方 512² 圖，scale .6，nonzero 39509/262144 = .15071487426757812。float MSE 11.959108944737952；rounded MSE 12.037128448486328。
- Computerphile 8² input 保存在 core.COMPUTERPHILE_IMAGE，Q 用 Q_TABLE.T。其 9 非零係數與重建首列 [67,62,55,50,47,48,51,53] 來源精算全吻合。作者另一 table_orientation 案改用助教 Q_TABLE 做對照。
- 完整來源核算：20261117-sixtythird-cosine-transform2021-source-exact.json、20261117-sixtythird-cosine-transform2021-computerphile-source-exact.json。原始碼與資料在 sources/code/la2021-cosine-transform-official/。

## Notebook 逐格控制

| Cell | Case | 可改內容 |
| ---: | --- | --- |
| 5 | basis | 改變取樣點數，看看基底 |
| 7 | normalization | 第 0 欄與其他欄的長度 |
| 9 | roundtrip | 兩個取樣值，正轉換再逆轉換 |
| 11 | sparse | 自己指定頻率係數，再組合成波形 |
| 13 | ranking | 先比大小，再排頻率 |
| 15 | projection | 把 mask 畫成投影 |
| 17 | gain | 把 0/1 改成方向增益 |
| 19 | frequency_units | 有取樣率後，索引換成 Hz |
| 21 | ordinary | 普通餘弦與半格取樣 |
| 23 | official_filtering | 實際作業測資：分別留下 f₁ 與 f₃ |
| 25 | energy | 係數平方怎麼變成重建誤差 |
| 27 | two_d | 一張 2×2 影像的完整轉換 |
| 29 | rectangle | 長方形也能分開處理兩個方向 |
| 31 | outer | 一個二維座標，對應哪張圖樣 |
| 33 | patterns | 平滑、邊界與棋盤格 |
| 35 | rounding | 量化的 .5 邊界 |
| 37 | computerphile | 補充影片的 8×8 範例 |
| 39 | table_orientation | 把兩張量化表並排 |
| 41 | zigzag | 把零區段排到一起 |
| 43 | official_crop | 在真正測試圖上改變量化強度 |
| 45 | quality | 量化倍率、細節與誤差一起看 |
| 47 | level_shift | 亮度中心與 DC 係數 |

每格完整參數、說明、程式見 notebook-spec.json。core/figures 與官方 fixtures 直接嵌入 cell 1；baseline 在 cell 3。remember(name,packet) 只替換 CUSTOM[name]，再保存所有 CUSTOM cases，不使用 prefix 刪除。

若只重驗控制，執行 cell1 後將 OUT 指向 peer 專屬目錄，再執行指定 cell；不要執行 baseline cell3。完整控制資料如需保留，可先從既有 editable-controls.json/npz 還原 CUSTOM。cell23 的 POSITIONS 是選出頻率排序的 0-based 位置，存於 parameters.display_positions，控制圖會遵守該位置。

## 圖與作者狀態

- 主圖清單：sources/notes/20261117-sixtythird-cosine-transform2021-figures.json；28 PNG 在 assets/diagrams/cosine-transform-homework-2021/。
- NB 圖：sources/notes/20261117-sixtythird-cosine-transform2021-notebook-images/；具體24路徑見 20261117-sixtythird-cosine-transform2021-notebook-run.json，文字輸出與每格源碼見 20261117-sixtythird-cosine-transform2021-notebook-text.json。
- 選入來源與圖說：20261117-sixtythird-cosine-transform2021-selected-assets.json，主28原幀+supp8原幀+28計算圖=64張。
- 作者正文、36 詳解、24 MC、組裝與 88 張 native 已完成。正式檔案見 sources/notes/20261117-sixtythird-cosine-transform2021-handoff.json。
- sources/production/20261117-sixtythird-cosine-transform2021.json 保留 root 的課程與來源狀態，另記作者交接完成。

作者後續只增正文、題庫、來源說明、native紀錄與最後組裝；數值檔、核心及22格介面已穩定。發現圖面或措辭問題請送具體案例，局部修正後保留既有主計算。

## 最終作者交接

sources/notes/20261117-sixtythird-cosine-transform2021-handoff.json 與 .md 已保存；lesson/metadata/part1–3/practice/mc/practice-sections/selected-assets 皆已組裝。author-source-reading.json 分開記錄兩片 source_read 與原 Colab 未取回的範圍；author-source-review.json、author-native-review.json、author-math-qa.json、author-qa.json 已 passed。

最新局部刷新原程序 83facce6d9084af3a3a5b8e8f1217988、0c33f1ccaffa4b6a90fc14e6895b610c、e6f6b6c9c24f4f3db31fe24e14156307 全 actual 0。完整數值沿用原資料，未重新 build。
