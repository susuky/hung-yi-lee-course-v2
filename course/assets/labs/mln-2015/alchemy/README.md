# Alchemy 小模型

本目錄將課堂的一個朋友配對寫成 ground clauses。兩個朋友子句各給 1.1，
其計數比整條朋友公式恆多 1，正規化後機率與課堂表格相同。

在已建置 Alchemy 的環境：

~~~
infer -i lecture-ground.mln -e lecture-evidence.db -r lecture.results -q H,R -p -maxSteps 20000
~~~

待推論 H(Bob)、R(Anna)、R(Bob) 的精確值分別為
0.6475451741、0.8175744762、0.7056438195。Gibbs 以抽樣估計這些值。
可用 -a 做 MAP/MPE，列出真假值。

輸入語法與旗標來源：
Domingos & Lowd (2009), Appendix A, 印刷125–130頁。
https://alchemy.cs.washington.edu/
