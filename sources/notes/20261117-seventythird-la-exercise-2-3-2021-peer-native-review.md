# Exercise 2.3 獨立圖面互審

狀態：passed。共 81 張原尺寸圖已逐張閱讀。

| 類別 | 張數 |
|---|---:|
| 官方 PDF | 10 |
| 採用原幀 | 18 |
| 主文實算圖 | 25 |
| 預設 Notebook 圖 | 14 |
| Peer 實際改參圖 | 14 |

矩陣尺寸、分數、空基底、無解證據、秩為零、零次列運算、兩次消去及可交換矩陣的圖面都已對照保存數值。兩個圖說 finding 已在六個最終副本閉合。

## pdf

- assets/slides/la2021-2-3/page-001.webp：封面2-3，原稿手寫筆跡保留。
- assets/slides/la2021-2-3/page-002.webp：n×n方陣限定；紅框onto、藍框one-to-one，共同rank n。BA=I及AC=I條件可讀。
- assets/slides/la2021-2-3/page-003.webp：題57 Q可逆，正向取出Q後用kerQ=0，再用原欄獨立；下方兩種關係圖。
- assets/slides/la2021-2-3/page-004.webp：題62 A m×n、B n×p；非pivot欄由前k−1欄組合，同一係數左乘A，rank AB≤rank B。
- assets/slides/la2021-2-3/page-005.webp：Q66方塊A、B可不同階。右下原手寫DA需改AD；依尺寸及乘積逐格確證，已在來源包和圖說註明。
- assets/slides/la2021-2-3/page-006.webp：Q84(a)逆矩陣第j欄解Ax=e_j；(b)唯一性；(c)rank n。a/b原手寫與題意相合。
- assets/slides/la2021-2-3/page-007.webp：Q90左右消去性需讀為所有尺寸相容B,C；前向乘A逆，逆向核向量與0相等。
- assets/slides/la2021-2-3/page-008.webp：Q88 P m×m、Q n×n；PAQ^T=(QR^T)^T，二次RREF與轉置示意吻合J_r m×n。
- assets/slides/la2021-2-3/page-009.webp：Q86為RREF R，尋R^T與R^TR欄關係；頁上無手寫解，需正文補完整。
- assets/slides/la2021-2-3/page-010.webp：Q87(a)RREF(R^T) n×m前r欄為R^n標準向量，其餘零；(b)轉置rank相同。

## original_frames

- assets/frames/invertibility-rank-exercises-2021/t162000.png：可逆等價表完整，左右單側條件可讀。
- assets/frames/invertibility-rank-exercises-2021/t480000.png：正向證明五步完成，Q可逆圈記清楚。
- assets/frames/invertibility-rank-exercises-2021/t570000.png：正反兩方向皆已完成，反向下方完整保留。
- assets/frames/invertibility-rank-exercises-2021/t714000.png：下方分支圖可讀，可逆保獨立/相依說明吻合。
- assets/frames/invertibility-rank-exercises-2021/t1074000.png：B/AB對應欄，左邊主元問號尚存，圖說準確。
- assets/frames/invertibility-rank-exercises-2021/t1254000.png：非主元欄組合式完整；下方rank比較與圖說吻合。
- assets/frames/invertibility-rank-exercises-2021/t1386000.png：同係數Ab_k完整展開，末行rank不等式正確。
- assets/frames/invertibility-rank-exercises-2021/t1512000.png：分塊逆候選剛寫完，候選問號與圖說相符。
- assets/frames/invertibility-rank-exercises-2021/t1716000.png：四塊乘法與兩個單位塊尺寸完整。
- assets/frames/invertibility-rank-exercises-2021/t1878000.png：DA筆誤已由圖說明確修為AD；AC/BF逆向推導完整。
- assets/frames/invertibility-rank-exercises-2021/t2004000.png：A(A逆e_j)=e_j清楚，欄選取完整。
- assets/frames/invertibility-rank-exercises-2021/t2172000.png：每個inverse欄與單位右邊的連接都可讀，唯一性圈記清楚。
- assets/frames/invertibility-rank-exercises-2021/t2454000.png：左乘逆後消去共同A，順序正確。
- assets/frames/invertibility-rank-exercises-2021/t2568000.png：反向Au=A0已完整寫出，核零結論可讀。
- assets/frames/invertibility-rank-exercises-2021/t2778000.png：PAQ轉置恆等式和m/n尺寸完整。
- assets/frames/invertibility-rank-exercises-2021/t2868000.png：流程圖剛標出R各主元標準欄，對應caption狀態正確。
- assets/frames/invertibility-rank-exercises-2021/t2916000.png：轉置後單位列位置完整，列/欄用語正確。
- assets/frames/invertibility-rank-exercises-2021/t3066000.png：最終rank r框與J_r流程完整，未受結束對話框遮擋。

## main

- experiments/output/invertibility-rank-exercises-2021/main/figures/01-invertible.png：四矩陣與解可讀，逆/單位乘積吻合。
- experiments/output/invertibility-rank-exercises-2021/main/figures/02-singular-solutions.png：rank1/nullity1、增廣末零列、特解/核方向與殘差完整。
- experiments/output/invertibility-rank-exercises-2021/main/figures/03-inconsistent.png：無解證書z=(-2,1)、zTA=0、zTb=1並排清晰。
- experiments/output/invertibility-rank-exercises-2021/main/figures/04-left-inverse.png：左逆2×3與反向投影3×3分數完整。
- experiments/output/invertibility-rank-exercises-2021/main/figures/05-right-inverse.png：AB與BA尺寸/分數清楚，右逆與caption吻合。
- experiments/output/invertibility-rank-exercises-2021/main/figures/06-independent.png：兩張箭頭與RREF完整；第一欄不改變，caption原稱兩支方向都變需改。
- experiments/output/invertibility-rank-exercises-2021/main/figures/07-dependent.png：同向三支箭頭各端點可見；不同顏色/圖例與相同RREF完整。
- experiments/output/invertibility-rank-exercises-2021/main/figures/08-rank-loss.png：e3被消掉、前綴秩兩曲線與矩陣/legend清楚。
- experiments/output/invertibility-rank-exercises-2021/main/figures/09-rank-preserved.png：零維交集用3×0無欄向量說明；重合兩線仍見兩種樣式。
- experiments/output/invertibility-rank-exercises-2021/main/figures/10-rank-zero.png：一列零乘積/完整消掉方向/0曲線marker完整。
- experiments/output/invertibility-rank-exercises-2021/main/figures/11-block-inverse.png：2階+1階分塊、1/3逆與單位乘積清晰。
- experiments/output/invertibility-rank-exercises-2021/main/figures/12-block-singular.png：零區塊核向量e3、總rank2與乘積零一致。
- experiments/output/invertibility-rank-exercises-2021/main/figures/13-inverse-columns.png：六欄增廣分數完整，第一標準右邊/解/殘差可讀。
- experiments/output/invertibility-rank-exercises-2021/main/figures/14-cancellation-fails.png：非零B−C各欄核方向、AB−AC零顯示清楚。
- experiments/output/invertibility-rank-exercises-2021/main/figures/15-cancellation.png：空核2×0清楚註明沒有欄向量；B=C數值相同。
- experiments/output/invertibility-rank-exercises-2021/main/figures/16-normal-wide.png：3×5例P、Q、R、S、J矩陣數值與尺寸完整，沒有裁切。
- experiments/output/invertibility-rank-exercises-2021/main/figures/17-normal-tall.png：5×3原例P5階/Q3階與J2尺寸完整。
- experiments/output/invertibility-rank-exercises-2021/main/figures/18-normal-zero.png：零秩兩次identity、所有零矩陣尺寸正確，文字完整。
- experiments/output/invertibility-rank-exercises-2021/main/figures/19-gram-columns.png：兩組5×2基底逐值相同；Gram與原R座標對照完整。
- experiments/output/invertibility-rank-exercises-2021/main/figures/20-zero-gram.png：3×0/0×3空基底與係數尺寸清楚；caption零空間用語需改只有零向量。
- experiments/output/invertibility-rank-exercises-2021/main/figures/21-elementary.png：identity與前1/2/6/7逆因子部分乘積可讀；最終等A。
- experiments/output/invertibility-rank-exercises-2021/main/figures/22-inverse-order.png：正確逆序與同序候選/非零殘差明確；caption動作次序正確。
- experiments/output/invertibility-rank-exercises-2021/main/figures/23-elimination.png：初始加6次列運算全部7矩陣逐格完整，運算名稱沒有碰字。
- experiments/output/invertibility-rank-exercises-2021/main/figures/24-transpose.png：R→R^T→S→J四步清楚，行列尺寸皆正確。
- experiments/output/invertibility-rank-exercises-2021/main/figures/25-gram-selection.png：G與選欄F、GF=R^T、零殘差完整，五列矩陣無擠壓。

## notebook

- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-005-19.png：唯一解與空核2×0清楚，無裁切。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-007-08.png：預設左逆與反向投影分數完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-009-12.png：剪切兩箭頭與軸刻度/圖例清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-011-13.png：rank下降圖兩曲線與末點/legend清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-013-12.png：預設兩塊逆/乘積完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-015-22.png：更新後六欄分數可辨，右側第1欄/殘差完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-017-15.png：B/C輸入差與零輸出差表完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-019-12.png：P/Q/R/J六矩陣5欄亦完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-021-28.png：所有6步與7矩陣完整，標題/分數可讀。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-023-12.png：Gram欄基底和係數矩陣逐值清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-025-12.png：選欄F與GF=R^T逐格完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-027-38.png：初等逆因子重建部分乘積可讀。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-029-10.png：逆序與同序殘差標題完整，非零殘差清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-notebook-images/cell-031-12.png：seed93生成3×4秩2例，P/Q/R/J數值完整。

## peer_controls

- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-01-17.png：3×3 rank2無解、左核e2及zTb=1清楚，標題無誤。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-02-01.png：奇異方陣正確切到無單側逆，兩Gram表可讀。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-03-12.png：旋轉含零欄/反向相依向量，零欄marker/legend文字、箭頭端點均清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-04-13.png：主元第1/4欄變第4欄，前綴秩含三個零值清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-05-08.png：第一塊零/第二塊交換矩陣，kernel在第一座標、rank0+2=2正確。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-06-16.png：COLUMN3單位右邊、三角矩陣逆(6,-3,1)與殘差完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-07-15.png：滿欄秩 A 的核以 2×0 無欄向量呈現；B=C、兩個零差矩陣與標題相符，表格文字完整。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-08-12.png：3×1 矩陣、P、1×1 Q 及 PAQᵀ 的尺寸、分數與單位方塊清楚可讀。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-09-04.png：第二輪輸入已為 RREF，只保留初始矩陣；單張表格、完整標題與零欄清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-10-12.png：零矩陣的兩組空基底及 0×2 係數矩陣以尺寸和無列／欄文字呈現，rank 0 標題正確。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-11-12.png：前導零欄、主元選取矩陣與重建 Rᵀ 的零殘差四表都完整可讀。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-12-10.png：單位矩陣沒有消去步驟，顯示前 0 個 E 的逆之空乘積為 I；兩張矩陣與標題清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-13-10.png：可交換對角矩陣的同序與逆序乘積相同；圖稱同序候選而未誤稱必錯，零殘差、負分數清楚。
- sources/notes/20261117-seventythird-la-exercise-2-3-2021-peer-control-images/control-14-12.png：1×3 零矩陣以 rank 0、1×1 P、3×3 Q 與長方形零標準形正確呈現，文字沒有裁切。

