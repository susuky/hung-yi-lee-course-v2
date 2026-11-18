# Indicator of Generalization：完整互審

已通過。Root 完成全部 72 節、24 選擇題與 48 開放題、影片的 838 段發布者字幕及 90 段 ASR、54 頁官方 PDF、54 張 PPT、7 則 notes，以及另外六篇 81 頁原文。數值互審者沿用同版本 Novak 20 頁與 Neyshabur 19 頁的完整閱讀，重新核對本篇引用、相關題解與原頁。

全部 66 張正文圖與 15 張 Notebook PNG 都經原尺寸檢視；另補看 6 張原來源頁。Notebook 的 46 格內容、23 個程式格與所有文字輸出也已讀完。

## 獨立數值

| 項目 | 比較組數 | 比較值數 | 最大差 |
| --- | ---: | ---: | ---: |
| 保存模型、初始化、第一步 SGD、每輪停點 | 23,826 | 48,178,129 | 5.393e−5 |
| Jacobian、插值、平面與手算例 | 3,277 | 13,853,549 | 2.238e−13 |
| 全參數 HVP、Ritz、擾動搜尋與等函數縮放 | 651 | 15,167,416 | 1.350e−8 |
| 合計 | 27,754 | 77,199,094 | 全部通過 |

模型核算涵蓋 35 組權重與 1,903 個保存停點、26,363,200 次 forward；全部分類標籤一致。第一欄的最大差來自 NumPy float64 與原始 Torch float32 的 logits。Jacobian 核算涵蓋 106,176 筆輸入、396 個完整樣本 Jacobian、183 個插值點與四個平面狀態。

曲率用手寫方向微分重算完整 25,818 參數的 HVP，共 493 次；再以保存的 Q 重算 HQ、投影矩陣、Ritz 值與殘差。39 個 central finite-difference 方向的最大 relative L2 差為 1.565e−7。39 組 ball／scaled-box 搜尋的 1,989 次梯度計算、軌跡與找到的 loss 都對上。兩個等函數縮放在完整 10,000 張 test 上重算 logits，並核對完整 Jp、gradient 與 Hessian congruence。

主實驗的 59,080 次更新數及紀錄長度已核對；本次以保存權重分析，沒有重跑主訓練。一次 reviewer 的乘除順序比較原設成完全相等，遇到 2.78e−17 的捨入差，已改成 float64 容差並重跑曲率核算；作者資料沒有變更。

## 修正

Root 已同步路由、程式區塊鍵盤捲動、長公式排版、開頭四個資料點，以及 Keskar Table 6 的 C4 數字與 augmentation 條件。另完成兩處圖文對照修正：

- 選擇題 12 刪除不存在的「類別預測面板」一句；採用圖的下排是第二隱藏層的開關樣式。
- §21 圖後直接註明 Figure 5 的門檻：CIFAR-10、MNIST、Fashion-MNIST 為 100% 訓練準確率，CIFAR-100 為至少 99.9%，並連到原論文第 9 頁。後段 Figure 1 的 2,160 配置及題 22 維持各自的原始條件。

## 最終檢查

目前主稿 317 個公式經 KaTeX 重編譯，0 errors、0 warnings；184 個本機連結／圖片引用（113 個不同目標）、8 個講義路由與 66 張圖片尺寸皆通過。十個 parts 與主稿、互動題檔與主稿完全一致。

原文、數值、圖像與內容互審已完成，交由 root 接續桌機／手機整合。詳細紀錄在同 prefix 的 peer-root-reading、peer-numerical、peer-computed-native、peer-novak-neyshabur 與 peer-final-qa JSON。
