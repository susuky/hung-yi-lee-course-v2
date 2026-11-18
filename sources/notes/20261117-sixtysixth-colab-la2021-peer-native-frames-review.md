# Colab 原片圖說：獨立 native 互審

狀態：passed。採用的 34 張原幀與圖說全部完成覆核；本 reviewer 逐張原尺寸閱讀 30 張，452、652、668、1124 秒沿用 root 已完成的 native 審讀。沒有待修項目。

| 秒數 | 閱讀者 | 核對結果 |
|---:|---|---|
| 8 | /root/resume54_peer | 助教姓名、課程名稱與2021.09.30日期吻合。 |
| 40 | /root/resume54_peer | 瀏覽器執行Python與easy sharing皆在原頁，圖說對應。 |
| 104 | /root/resume54_peer | GitHub圖示、Notebook標題、複製到雲端硬碟按鈕可見。 |
| 184 | /root/resume54_peer | 三種語言用途與頁面清單吻合。 |
| 228 | /root/resume54_peer | Shift+Enter與圈出的播放鍵都清楚可見。 |
| 320 | /root/resume54_peer | Hello輸出、迴圈0到9全數可見，尚未執行的greeting在下方。 |
| 344 | /root/resume54_peer | 定義序號3，呼叫序號4，三個問候輸出完整。 |
| 352 | /root/resume54_peer | Circle(5.5)與95.03317777109125輸出精確吻合。 |
| 364 | /root/resume54_peer | 執行序號6、1+2與結果3在同一幀。 |
| 372 | /root/resume54_peer | 1+2與print(3)兩個原碼及輸出3皆完整。 |
| 432 | /root/resume54_peer | In[1]輸出是帶引號的原始碼字串，符合圖說。 |
| 452 | /root | 編輯區Hello但底下舊輸出3；Out[6]*5=15。現圖說已明寫改字後留下原輸出。 |
| 472 | /root/resume54_peer | Out[11]與15在上方，Out[6]*5的第11格在下方，次序吻合。 |
| 520 | /root/resume54_peer | ls/pwd/cd/mv/cp/echo/cat指令清單完整可讀。 |
| 544 | /root/resume54_peer | touch/mkdir/rm/rmdir/wget/python用途與caption吻合。 |
| 580 | /root/resume54_peer | !pwd顯示/content/sample_data，!echo hi顯示hi。 |
| 604 | /root/resume54_peer | %行magic與%%格magic及bash/time例子清楚。 |
| 624 | /root/resume54_peer | 原頁裸cd/pwd示範與圖說一致；圖說改以%cd/%pwd引導後文。 |
| 652 | /root | !cd之後Notebook工作目錄仍是/content。 |
| 668 | /root | 改用裸cd並重執後，pwd已為/content/sample_data。 |
| 700 | /root/resume54_peer | cp、返回/content與ls列出的anscombe.json副本三步齊全。 |
| 716 | /root/resume54_peer | write兩行程式尚在準備狀態，caption沒有誤稱已完成寫檔。 |
| 728 | /root/resume54_peer | cat的兩行for/print內容完整，下面python格仍保留舊輸出，caption僅指cat。 |
| 744 | /root/resume54_peer | python已完成，0/1/2/3/4全數可見。 |
| 804 | /root/resume54_peer | 左右語法／預覽，H1/H2、Gmail、粗體斜體皆齊全。 |
| 816 | /root/resume54_peer | 兩側$$與積分上下限a/b可見，圖說對應排版結果。 |
| 836 | /root/resume54_peer | 檔案側欄與Download選項在原頁右側可見。 |
| 860 | /root/resume54_peer | Drive圖示與插入的drive.mount程式以箭頭連接，圖說吻合。 |
| 1004 | /root/resume54_peer | 新增說明與移動／刪除位置標註完整。 |
| 1012 | /root/resume54_peer | File選單內Save a copy in Drive與Download .ipynb皆可辨讀。 |
| 1032 | /root/resume54_peer | 原頁main.py兩版本與Manage versions標題吻合，caption限定為原課。 |
| 1060 | /root/resume54_peer | 標題的副本與已儲存所有變更狀態可見。 |
| 1108 | /root/resume54_peer | Mounted at /content/drive與展開的drive/MyDrive可見，右側print兩行亦保留。 |
| 1124 | /root | 保留print(j)與print(j+1)兩行；cat與右側編輯器皆為三行程式。 |

重點：452 秒圖說明確區分已改過的原碼與舊輸出；652／668 秒分別展示 !cd 與改變 Notebook 目錄後的結果；1124 秒同時保留 print(j) 與 print(j + 1)，cat 讀回三行程式。

Root 另讀過的 400、640、660、1120 秒候選未計入本次 34 張採用圖的數量。程式與正文由其他既定互審工作處理。
