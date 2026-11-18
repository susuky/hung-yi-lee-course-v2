# AlphaTensor：獨立互審資料指南

BASE: 20261117-eightyeighth-la-alphatensor2022
Lesson: alphatensor-matrix-multiplication-2022
原片: KPcA8QCTm5U；2022 課表 la2022-fall-t02-r003。
這份指南先交穩定數值，正文與來源選圖正在組裝。

## 已完成的原程序

- repo 五檔取得：e448ab71031f429cb597c6b3cc45f25e，已親讀 completed / exit 0。
- repo 示範 Notebook 全部 8 格／目標因素 schema：cf92048ef91e460bb9efc49edc5f016f，actual 0。
- README、LICENSE、目標係數資料：5e37bda59a3843d6b86c4f33c598b17b，actual 0。
- 來源精算：748825ed0c904b50b301a3d5e9c9d5a0，actual 0。
- main：b2d0c3569382413f979c5ed003e5efe9，actual 0；37 cases、257 arrays、83,750 values。
- main 31 張圖：22056505d4c8401da5747236ec477194，actual 0（親讀 61c0448a8c804e0b84825602e2c0c712）。
- Notebook 規格：77dd7c6a98744542b855df49037b39a8，actual 0；23 控制、58 欄，作者 modified 全 58 欄均變更。
- Notebook default 原程序：4cb37d84e8b34055962a5d9fcf80a6a5；作者正在觀察原結果。

## 核心與保存資料

- experiments/alphatensor2022.py
- experiments/alphatensor2022_figures.py
- experiments/data/alphatensor2022_factors.json
- experiments/output/alphatensor-matrix-multiplication-2022/main/results.json
- 同目錄 arrays.npz、counts.json
- assets/diagrams/alphatensor-matrix-multiplication-2022/manifest.json
- sources/notes/BASE-author-source-exact.json（以實際 BASE 代換）
- sources/code/alphatensor2022/algorithms/explore_factorizations.ipynb
- 同目錄 factorizations_r.npz、factorizations_f2.npz

保存格式為 cases[name] = {kind, settings, facts, arrays}。
arrays[key] = {shape, dtype, data, array}；data 保留完整原值與維度，array 指向 NPZ 的 name__key。
integer 計算用 int64，cost/reward 的使用者成本用浮點。JSON 與 NPZ 都是實際結果。
源係數載入公開官方 npz 的 object arrays；只讀 algorithms，不涉及 nonequivalence。

## 重要約定

官方因素是對稱化乘法 tensor，第三軸依 (AB).T 逐列攤平：
T[i*n+j, j*p+k, k*m+i] = 1。
因此 C = (W @ h).reshape(p,m).T。
課件版 U/V/W 則直接依 [c11,c12,c21,c22] 排列。
direct_factors 會把官方 W 排回一般 C 的順序。

課件七項：
h1=(a11+a22)(b11+b22)
h2=a22(b21-b11)
h3=(a11+a12)b22
h4=(a12-a22)(b21+b22)
h5=a11(b12-b22)
h6=(a21+a22)b11
h7=(a11-a21)(b11+b12)

c11=h1+h2-h3+h4；c12=h5+h3；c21=h6+h2；c22=h5+h1-h6-h7。
原課標號及 h7 的正負號必須保留。

## 四份發布的係數

real_2x2: (2,2,2)，7 項；
real_4x4: (4,4,4)，49 項；
real_4x5x5: (4,5,5)，76 項；
f2_4x4: (4,4,4)，47 項。

前面三份按一般整數重建完整 tensor；最後一份取模二。
源精算已檢查 64+4096+10000+4096 個係數。
實數 76 與 GF(2) 47 是 2022 年發布結果，正文會明列日期與運算域。

GF(2) 原係數若當作一般整數使用，A=B=E11 會在 c13、c31 多出 2；取模二後回到 E11。
完整 47 項係數在一般整數下有 465 個差值，均為偶數，值域 0、2、4、6、8。
這是教學例子，該一般整數結果會有 equals_direct=false，屬預期保存資料。

## 函式與獨立參考方向

naive: 逐項 A[i,j]*B[j,k]、各列相加；additions=m*p*(n-1)。
strassen: 原課 U/V/W、左右線性組合、h、4×7 contributions、C。
output_coefficients: 指定 c 的七張交叉係數表，按 W 的正負號加總。
action: 單欄 u、v、w，完整 rank-one outer product。
residual: 從目標 tensor 逐項減 outer product，保存少量完整狀態與每步 support/L1/reward。
misroute: p29 的第二步錯送 c21；repair=True 加一個相反動作，再補其餘標準項，共 10 步。
sign_error: 反號某一 W 欄，保存數字差、完整係數差與第一個非零差對應的基底輸入。
official: U.T@a、V.T@b、逐項相乘、W@h，再依轉置約定排回 C。
tensor_identity: 完整 target、ordinary reconstruction、按 field 比較的 reconstruction 及差值。
output_order: 同一輸出向量的正確/錯誤 reshape 實例。
contribution: 指定官方一欄的 U/V/W 矩陣、左右值與輸出貢獻；它使用該函式 seed 產生的新矩陣。
gf2: 輸入先 mod2；保存一般乘積及 mod2 結果。
gf2_witness: 兩個單一位置 1 的矩陣，兩種運算域下的完整答案。
recursion: 按原課 h1..h7 遞迴，輸入是二次方方陣；leaf_size 停止拆分。
padded: 相容矩形補零為二次方方陣，取回左上輸出。
block: 源因素作用在小矩陣，維持 A 區塊乘 B 區塊順序；最後每個區塊取直接乘法。
cost: n=2^d，標準乘法8^d、標準加法 n²(n-1)；Strassen 乘法7^d、加法6(7^d-4^d)。
growth: 邊長4^d，乘法數64^d、49^d、47^d，最後一條為GF(2)。
batch: Y=WX+bias，與逐欄輸出直接比較。
bilinear: 四個 AiBj 及交叉項；固定 B 的加法關係。
action_count: (s^(mn)-1)(s^(np)-1)(s^(mp)-1)，計有序非零三元組，保留重複tensor動作。
reward: -steps-weight*times，times明列為可改教學示例，非真實硬體benchmark。

## Notebook

- notebooks/alphatensor-matrix-multiplication-2022.ipynb
- .qa/BASE-notebook-modified.ipynb
- .qa/BASE-notebook-spec.json
- .qa/BASE-notebook-build-execute.py
- sources/notes/BASE-notebook-{default,modified}-run.json
- sources/notes/BASE-notebook-{default,modified}-text.json
- sources/notes/BASE-notebook-{default,modified}-images/
- experiments/output/alphatensor-matrix-multiplication-2022/notebook-{default,modified}/data/results.json

setup 內嵌 core、figures、四份官方因素，無需讀本機專案其他檔案。
remember 使用 PACKETS[name] 整組更新，再保存所有 named packets，不用字串前綴刪資料。
控制 cell 3,5,...,47；default 49 cells / 24 code / 24 PNG。
published_f2 有固定 algorithm=f2_4x4，只有 A、B、modular 是宣告控制欄。
其餘 controls 及欄位以 metadata.lesson.controls 與 spec 為準。
每個參數的支援條件已寫在該格 markdown；全部矩陣欄使用整數。

## 來源分工與尚待落稿

Root 已完整讀影片 126 cues、38 PDF native，正在挑精選原幀；作者已讀全部38頁文字及重要原頁。
原片 0–3580秒完整，原 ASR ab34a40c500e4a0da585d4f85c2182f0，原抽幀 ffbe8165d27d4da387a3334728b77ddc 均由 root 收 actual 0。
影片沒有要本篇另接收的作業附件；練習是配合本課新寫，會給完整解答。
SNT7LAGsLDY 是課表相依基礎來源，由87批擁有，不重計完成。

## 2026-11-17 作者執行完成更新
Main original b2d0c3569382413f979c5ed003e5efe9 actual exit 0：37 cases / 257 arrays / 83,750 values。
Default Notebook original 4cb37d84e8b34055962a5d9fcf80a6a5 actual exit 0：23 cases / 162 arrays / 60,600 values。
Modified Notebook original ab3c9b5052d64096a16f40f6924d9e09 actual exit 0：23 cases / 164 arrays / 28,074 values。
三套共83 cases / 583 arrays / 172,424 values。兩本各49 cells / 24 code / 24 PNG；23 controls / 58 fields全數變更，cell errors/stderr為0。
Root 全片126 ASR、38PDF與45原幀讀畢；作者目前全126 ASR與38PDF文字讀畢，採用原幀及計算圖持續native。正文Part1 24節、Part2 21節可讀。

## Final author handoff

Assembled lesson: sources/notes/20261117-eightyeighth-la-alphatensor2022-lesson.json. It contains 65 main sections, 6 practice sections, 36 full solutions, 24 MC, 27 original frames and 31 computed figures.
Original numeric packets remain unchanged. Practice results: experiments/output/alphatensor-matrix-multiplication-2022/practice/results.json and arrays.npz (36 cases,72 arrays,539 values); author-practice-exact.json records36 comparisons/22736 values and direct execution of3 published programs (ea06c671973342bcaf3047c9a89405dd, actual0).
Final reports use the same BASE with -author-qa,-author-native-review,-author-source-review,-author-source-reading,-source-read,-handoff.
Latest local display edits:1a2ff178192040d4ae3f3b6789c578c6 cost range;748ded66b145422584bfd4aa8aeeba1c conditional labels/zero marker/frame1872;c46640812d1e40e0a5231967dba198ed GF2 comparison, all actual0. Both embedded renderers synchronized. All110 author images and all actual textual outputs of both Notebooks read.
