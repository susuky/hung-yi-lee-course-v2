# 六組完整方程

以下各式對應 input-default.json、input-custom.json 與已執行 Notebook。每列是一筆或一個影格，索引由0起算，log為自然對數。原論文的 accuracy／LNSR 曲線保留在圖文講義；以下列出六組小型計算的全部規則。

## B01 · BCE 與 FGSM

$z=x^\top w+b,\ p=\sigma(z)$，$y=1$ 為 bonafide，$y=0$ 為 spoof。

$\ell(z,y)=\log(1+e^z)-yz$，實作用 `np.logaddexp(0,z)`。

$g_z=p-y,\ g_x=(p-y)w,\ g_w=(p-y)x,\ g_b=p-y$。

Untargeted：$\delta=\epsilon\operatorname{sign}(g_x)$，$\tilde x=x+\delta$，沿真實標籤BCE上升。

Targeted：$y^*=1-y$，$\delta_t=-\epsilon\operatorname{sign}(\nabla_x\ell(z,y^*))$，沿指定錯誤類別BCE下降。

w、b固定。輸出保存兩種objective、全部梯度、原始／攻擊後logit、機率與BCE。

## B02 · PGD 與 transfer

起點 $x^0=x+\delta_0$。每一步：

1. $g^k=\nabla_{x^k}\ell(f_S(x^k),y)$。
2. $v^{k+1}=x^k+\alpha\operatorname{sign}(g^k)$。
3. $x^{k+1}=\min(x+\epsilon,\max(x-\epsilon,v^{k+1}))$，逐座標計算。
4. 對來源S、目標A、目標B分別計算logit、機率、BCE與預測。

投影中心始終是原始x。每次保留before、gradient_sign、candidate、上下界、projected、delta與全部after分數。來源梯度由S計算，目標接收產生好的輸入。

## B03 · 遮罩重建與凍結後端

$X\in\mathbb R^{20\times2}$，選取集合S有三列。zero將S設零，replace用replacement_rows替換，keep保留。每個case套用於整組S；權重.8、.1、.1。

$A_{tj}=1/|\mathcal N_t|$ 當 $j\in\mathcal N_t$，其餘為零。$\mathcal N_t$ 是左右context_radius格內的鄰居，排除t；邊界依實際鄰居數平均。

$U=AX_c,\ H=UE,\ \hat X=HD+q$。

$L_c=\frac{1}{|S|F}\sum_{t\in S,f}|\hat X_{tf}-X_{tf}|$。

$G_{tf}=\operatorname{sign}(\hat X_{tf}-X_{tf})/(|S|F)$ 當 $t\in S$，其他位置為零。

$g_D=H^\top G,\ g_q=\sum_tG_t,\ g_H=GD^\top$。

$g_E=U^\top g_H,\ g_U=g_HE^\top,\ g_{X_c}=A^\top g_U$。

期望目標 $L=.8L_{\rm zero}+.1L_{\rm replace}+.1L_{\rm keep}$。各參數梯度同樣加權，更新 $\theta'=\theta-\eta g_\theta$，$\theta\in\{E,D,q\}$，再重新前向計算更新後L。

後端固定E，以八筆 $X_{\rm cls}$ 計算 $H=X_{\rm cls}E$、$z=Hw+b$，使用平均BCE。

$g_z=(p-y)/N,\ g_w=H^\top g_z,\ g_b=\sum_ng_{z,n}$。

$w'=w-\eta_{\rm cls}g_w,\ b'=b-\eta_{\rm cls}g_b$。若解凍的鏈式梯度為 $g_E=X_{\rm cls}^\top(g_zw^\top)$；實際encoder更新量列為零。

小型線性E／D用來展開遮罩與固定前端的數學；原文前端是12層Transformer。

## B04 · 九個濾波視窗

3×3 kernel、stride1，邊界用edge複製padding。

Mean：$Y_{ij}=\frac19\sum_{a,b=0}^2P_{ijab}$。

Gaussian：$K=\frac1{16}[[1,2,1],[2,4,2],[1,2,1]]$，$Y_{ij}=\sum_{a,b}K_{ab}P_{ijab}$。

Median：九格排序後取索引4。保存每個patch、sorted_values、逐項mean／Gaussian contribution。

對mean／Gaussian，將每個視窗落到原輸入的權重加到 $S\in\mathbb R^{9\times9}$；edge複製使同座標出現多次時累加。$\operatorname{vec}(Y)=S\operatorname{vec}(X)$，完整S與輸出逐一保存。

濾波輸出接固定logistic分類器，按B01 state公式得到loss與分數。

## B05 · norm 與 LNSR

平坦化向量解讀：

$r_{\rm vec}=\sqrt{\sum_{t,f}\Delta_{tf}^2}/\sqrt{\sum_{t,f}H_{tf}^2}$。

二維spectral norm：

$r_{\rm spec}=\sigma_{\max}(\Delta)/\sigma_{\max}(H)$。

原作者函式使用 `reshape(first_axis,-1)` 後 `np.linalg.norm(...,ord=2)`，所以採後者；實作以AST取原函式，直接執行相同NumPy運算。

論文式(3)：$\operatorname{LNSR}_i=\sum_{n=1}^Nr_i^{(n)}$。

作者 `run_over_layer`：$\bar r_i=N^{-1}\sum_nr_i^{(n)}$。

合併全部pair的向量比值另算為：

$r_{\rm pooled}=\sqrt{\sum_n\|\Delta^{(n)}\|_F^2}/\sqrt{\sum_n\|H^{(n)}\|_F^2}$。

小型逐層實驗對clean與delta一起右乘W：$H_{i+1}=H_iW,\ \Delta_{i+1}=\Delta_iW$。每層保留各pair、singular values、分子、分母、ratio、sum、mean、pooled。

把clean放大s、固定delta，ratio變成原值除以s；兩者一起放大同一正s，比值保持原值。

## B06 · 完整預測與指標

各筆先計算 $g_n=(p_n-y_n)w_S$。每個epsilon用 $\tilde x_n=x_n+\epsilon\operatorname{sign}(g_n)$，同一輸入送source、target A、target B。機率 $\ge .5$ 判1。

TP=真人通過；TN=偽造被擋；FP=偽造通過；FN=真人被擋。

$Accuracy=(TP+TN)/N$。

$Recall_{\rm bona}=TP/(TP+FN)$；$Recall_{\rm spoof}=TN/(TN+FP)$。

$BalancedAccuracy=(Recall_{\rm bona}+Recall_{\rm spoof})/2$。

$SpoofPassRate=FP/(TN+FP)$；$BonafideRejectRate=FN/(TP+FN)$。

兩套資料每類都至少有一筆，各分母均有定義。每筆logits、機率、預測與每個epsilon的四格計數全部保存。
