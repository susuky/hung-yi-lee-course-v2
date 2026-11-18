# Self-correction 數值交叉覆核
日期：2026-11-10
覆核者：math_lessons
結果：PASS

## 實際閱讀範圍

- experiments/self_correction_examples.py：313 行全部閱讀；SHA-256 900fa5ca20b625f03a3c4e5421feee4f34fe9024c856c9453e0d260050c1ce2f。
- experiments/output/self-correction/results.json：790 行全部閱讀；SHA-256 b18c51ead5e6b10f7b22b86401c4f8c5e8411e9d881e6f0cd38c932522383e2d。
- experiments/self_correction_playground.py：新增 83 行全部閱讀；SHA-256 3316b12c328823de2d37bff0ccda15bd0f41af7a939ea8f7a482f1364b713389。
- experiments/output/self-correction/playground.json：162 行全部閱讀；SHA-256 3c9dd626783be15348cb14155ca0b5fa4d0e16fc1e03bfe0049ed8a444e59055。
- 主實驗 29 項 checks 與 playground 4 項 checks 全為 true。沒有重跑作者訓練；使用獨立 JavaScript 枚舉及精確算術核對。
- 本紀錄涵蓋數值程式與數學，全文及原片影像的範圍由作者／root 另存。

## 主實驗的獨立核對

1. 100 題起始 80 正確。全部接受 revision 得 CC68/CW12/WC8/WW12，正確率 .76。只接受 checker 的 15 個 flags，得 CC79/CW1/WC8/WW12，正確率 .87。checker 誤標率 3/80、錯誤召回率 12/20、flagged repair 8/12 與 harm 1/3 均對上。
2. e 為看到訊號後的錯誤機率，gain=e×.6−(1−e)×.1−.02。門檻 (.1+.02)/(.6+.1)=6/35；e=.05/.25/.75 的 gain 為 −.085/.055/.405。
3. 固定 retention=.85、repair=.4 時，a_next=.85a+.4(1−a)。由 .8 開始的 8 輪全部核對，固定點為 8/11。題目／程式明定同一組轉移機率沿用於各輪。
4. 預算 3，generation/revision 成本各 1、verification 成本 .5。p=.7 的 3 次 majority 精確枚舉為 .784。兩候選各驗一次，TPR/FPR=.9/.2 得 .847，.6/.4 得 .742；對 correctness bits 與 verdicts 的 16 種組合重算，總機率為 1，平手採均勻選擇。另用封閉式 p+p(1−p)(TPR−FPR) 得相同答案。兩次 revision 以 c=.95,r=.4 得 .7→.785→.83175；兩候選 oracle 為 .91。
5. 正確答案機率固定 .4，錯答案分散 .35/.25 時，三次投票枚舉 27 組，三方平手均勻，正確率 .422；錯集中 .6 時為 .352。按 EOS 機率加權 A/B/B 為 .95 對 .8。
6. 四個實際 Python 函式先用 [1,2,3]→6 全部同分，再加 [-2,5,1]→6 選出只加正數函式。五筆 heldout 的選前通過數 2、選後 5；heldout 沒有進入 selector。
7. XOR 四列真值表、6-bit 的 5 個步驟、20 列逐步表與 64 列完整表數量正確。獨立枚舉 64 與 1024 個輸入全部吻合；001000 與 110111 的中間 states 也核對。
8. error-conditional 類型占比 [.8,.2]→[.2,.8]，修正率 [.9,.2]，整體 repair 從 .76 變 .34。
9. pass@k 先對每題算 1−(1−p_i)^k，再對題目平均。base=[.6,.6,.1,.1] 與 post=[.9,.9,.005,.005] 的 k=1,2,8,32,128,256 全部重算。n=10,c=2,k=3 的有限樣本估計是 1−C(8,3)/C(10,3)=8/15；枚舉 120 個子集也為 64/120，plug-in 則 .488。隨機十答案與單次有效推理率 .02 的 k32 值也一致。
10. 原互動參數 .7/.95/.4 得 .785；.9/.8/.3 得 .75；起始全對但 retention=.95 的一步結果為 .95，與主程式一致。

## 新增的全序列冪次抽樣與 MH

原四序列機率 [.45,.05,.25,.25]。全序列取平方再歸一化為 [81,1,25,25]/132；A-prefix 總量為 82/132。逐 token 用 T=.5 時，首 token 的兩支 .5/.5 維持相同，A 支條件機率 .9/.1 平方歸一化，得到 [.4939024390,.0060975610,.25,.25]，A-prefix 總量仍 .5。前綴之後的正規化常數造成兩種抽樣結果差異。

均勻 proposal q(i,j)=.25 時，i≠j 的 K_ij=.25 min(1,π_j/π_i)，對角包含留在原狀態的提案與拒絕量。逐格重算四乘四 K，與作者結果最大差 5.55e−17。因 π_i K_ij=.25 min(π_i,π_j)，詳細平衡兩側完全相等；πK=π 的獨立浮點誤差為 1.11e−16。作者結果在其運算次序下兩個誤差均 0。程式的 transition 每列和為 1，stationary target 使用全序列冪次分布，沒有把局部 temperature 分布代入。

完整獨立數值保存在 .qa/math-independent-self-correction-20261110.json，其中包括新增 playground 區塊。

## 結案

主實驗與新增 playground 的數學／實作均通過，沒有待修項。
