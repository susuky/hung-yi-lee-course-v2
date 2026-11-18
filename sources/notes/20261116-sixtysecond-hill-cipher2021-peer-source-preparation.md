# Hill Cipher：來源閱讀與作者接續

2021秋季線性代數 HW2，2021/10/15，助教劉聿珉。

13頁PDF、13張PPT、19格Notebook、4份原始程式、36段語音皆已讀完。140候選幀、5張接觸表、22原幀已閱讀。來源精算24組，原執行actual exit0。

## 來源與必須處理的細節

- 講義使用「加密矩陣A、解密矩陣A⁻¹」。原頁稱public/private key；沿C=AP直接展示由A求模反矩陣即可。
- 字母集ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!，編號0–30；空格以底線表示。每3字一組。THIS_IS_AN_APPLE.長17，末字句點重複一次成THIS_IS_AN_APPLE..。文字每組排成一欄。
- 重要來源算術錯誤：A=[[4,9,-2],[3,5,7],[1,-6,11]]，P=[[19,18,18,13,15,4],[7,26,26,26,15,27],[8,8,0,0,11,27]]。高解析PDF第4頁與影片160秒均把C第1列第5欄寫13；4×15+9×15−2×11=173=5×31+18，所以正確為18。第5頁沿用13但畫出正確明文，兩邊不一致。正確密文!YDLXM.?RHOMSLPT_P；沿用13會把PPL解成SLR。保留原幀並在旁邊展開這一步。
- detA=200；200⁻¹≡20(mod31)。adjA=[[97,-87,73],[-26,46,-34],[-23,33,-7]]。B=[[18,27,3],[7,21,2],[5,9,15]]；AB與BA取模均為I。adj是adjugate（伴隨矩陣），口述/ASR的adjacency不沿用。
- P為3×m時選3個獨立的明文欄：A=C_selected P_selected⁻¹(mod31)。原例前3欄detP=−2944≡1。完整寫出還原矩陣。已知明文秩2時，可有不同可逆金鑰同時符合觀測；source-exact有兩個具體矩陣與新明文的不同密文。
- 模31可逆條件為gcd(detA,31)=1；31為質數，等價detA不被31整除。diag(31,1,1)在實數域可逆，模31卻把e₁送到0。source-exact含完整整數Gauss–Jordan逐步增廣矩陣；可接回先前課程的列運算。
- p1.decode(cipher,key)回傳明文；p2.get_key(cipher,plain)回傳9個以空格分開的金鑰數字。key.reshape(3,3)不轉置；文字reshape(-1,3).T；轉回文字用P.T.flatten()。11到19的金鑰排版示例det=0，只用於排列示範。
- 實際main.py輸入6行：p1密文、p1金鑰、空白分隔、p2密文1、p2明文1、p2密文2。原程式split('\n')後直接拆解problems[3:]；尾端再加換行會多一項並出現too many values to unpack。輸出4行：檔名識別字、p1明文、p2金鑰、p2明文2。
- 目前匯出的PDF左側測資與影片744/800秒左側不同；使用目前PDF左側及兩版相同的右側，清楚標來源。頂端小截圖文字不夠清楚，不猜字。source-exact已完整重算兩組。左：DAMN_IT_,_HENRY；金鑰30 0 30 9 14 5 9 7 6；GET_YOUR_。右：WHYNOTJUSTGETA_；金鑰20 23 11 17 19 4 5 11 3；JUST_GET_。
- 2021/10/29期限與COOL上傳是當年課程規定，集中簡短來源說明。主線提供能直接執行的完整例子。
- 官方Notebook19格含10格程式，程式與文字輸出全讀。第10格文字沿用HW1的p1_has_cycle，但實際下載p1.py/p2.py；按真正函式介面寫。repo僅main.py、p1.py、p2.py、util.py，未含第8格所指定test1.txt。
- Notebook例IS_THAT_W：P=[[8,19,19],[18,7,26],[26,0,22]]；K=[[25,8,25],[9,9,16],[28,21,18]]；K⁻¹=[[5,27,19],[21,25,2],[28,27,25]]；C=[[2,4,24],[30,17,13],[16,28,17]]，整數驗算與往返通過。
- 原util.py的np.mod(det**29,31)在目前NumPy2.5.4，6個實際來源矩陣全部重現OverflowError: int too big to convert。保留原檔；新講義用精確整數模運算。SymPy inv_mod與逐步Gauss–Jordan已互相核對。
- 重複末字補齊會失去原長度資訊：HELLO與HELLOO都補成HELLOO、密文相同。解密保留補字；若另提供原長度，依該長度取回，不用rstrip誤刪真正的末字。

## 影片口述

- 1.52–56.77秒：助教姓名以官方課程劉聿珉為準，ASR人名拼寫不沿用；Alice/Bob流程。
- 56.77–150.96秒：ASR將Hill多次寫成凱薩、將句點說成逗點；正文依可見Hill Cipher與精確字母集。
- 150.96–268.32秒：加密乘法、取0–30餘數、模反矩陣解密、由對應明文密文求矩陣。
- 268.32–445.62秒：200與20的模反關係，det與adj公式，再到官方mod_inv。
- 447.12–599.74秒：兩題接口與四行輸出；明文可能只是原句片段。
- 629.14–747.38秒：金鑰按列排、文字按欄排，reshape的−1由長度決定。
- 747.54–900.18秒：將測資貼到文字檔，以檔名執行main.py；Colab下載、編輯、執行與debug。
- 900.18–986.88秒：教師指出det稍後會教，adj不在課程主線；以前已教列運算求反矩陣。講義補完整模運算列消去。
- 986.88–1106.83秒：期限口頭更正為2021/10/29週五；最後問答與休息，無額外演算法。

## 已讀原幀

- 32秒：加密收送流程 — sources/frames/hill-cipher2021/jev3JdNeQs0/t032000.png
- 80秒：31個符號 — sources/frames/hill-cipher2021/jev3JdNeQs0/t080000.png
- 128秒：文字分組與補字 — sources/frames/hill-cipher2021/jev3JdNeQs0/t128000.png
- 160秒：加密矩陣乘法 — sources/frames/hill-cipher2021/jev3JdNeQs0/t160000.png
- 200秒：同餘 — sources/frames/hill-cipher2021/jev3JdNeQs0/t200000.png
- 224秒：解密 — sources/frames/hill-cipher2021/jev3JdNeQs0/t224000.png
- 264秒：已知明文還原矩陣 — sources/frames/hill-cipher2021/jev3JdNeQs0/t264000.png
- 288秒：200的模反元素 — sources/frames/hill-cipher2021/jev3JdNeQs0/t288000.png
- 360秒：伴隨矩陣公式 — sources/frames/hill-cipher2021/jev3JdNeQs0/t360000.png
- 424秒：mod_inv — sources/frames/hill-cipher2021/jev3JdNeQs0/t424000.png
- 464秒：兩道作業 — sources/frames/hill-cipher2021/jev3JdNeQs0/t464000.png
- 520秒：答案檔格式 — sources/frames/hill-cipher2021/jev3JdNeQs0/t520000.png
- 640秒：金鑰排列 — sources/frames/hill-cipher2021/jev3JdNeQs0/t640000.png
- 704秒：文字轉置 — sources/frames/hill-cipher2021/jev3JdNeQs0/t704000.png
- 744秒：影片版範例 — sources/frames/hill-cipher2021/jev3JdNeQs0/t744000.png
- 800秒：範例輸入 — sources/frames/hill-cipher2021/jev3JdNeQs0/t800000.png
- 824秒：Colab下載 — sources/frames/hill-cipher2021/jev3JdNeQs0/t824000.png
- 840秒：編輯p1與p2 — sources/frames/hill-cipher2021/jev3JdNeQs0/t840000.png
- 856秒：指定輸入檔 — sources/frames/hill-cipher2021/jev3JdNeQs0/t856000.png
- 880秒：Notebook計算 — sources/frames/hill-cipher2021/jev3JdNeQs0/t880000.png
- 1008秒：日期問答 — sources/frames/hill-cipher2021/jev3JdNeQs0/t1008000.png
- 1080秒：det與adj補充 — sources/frames/hill-cipher2021/jev3JdNeQs0/t1080000.png

## 推導與可操作例子

- 同一句文字從分組、乘法、取模、反矩陣到解密完整走一遍。
- 完整Euclidean反元素與3×3模Gauss–Jordan，每一步增廣矩陣。
- 三組獨立明文還原A；更多明文時挑獨立欄。
- 比較實數與模31可逆性、秩不足與互相矛盾的已知明文。
- 用重複區塊與加法例子看見線性加密的結構。
- 完整可改p1/p2與執行過的Notebook，字母集、金鑰、文字、原長度與例子均可調。
- 兩組官方測資的完整六行輸入與四行輸出。

完整矩陣與數字：sources/notes/20261116-sixtysecond-hill-cipher2021-source-exact-checks.json

下一步：完整講義、習題與可調參Notebook，獨立交叉閱讀後整合。
