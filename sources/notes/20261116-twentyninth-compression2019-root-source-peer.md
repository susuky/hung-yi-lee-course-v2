# Compression 2019：九篇原始論文來源複核

狀態：通過。共讀完99頁，原生檢視36頁關鍵架構圖與表格。此報告涵蓋九篇原論文及下列計算；其餘七篇共115頁，以及本文與Notebook，由另一位審閱者接續。

- compression2019-mobilenet：1704.04861v1，9頁全文；原生檢視第4、5頁。
- compression2019-shufflenet：1707.01083v2，9頁全文；原生檢視第2、3、7頁。
- compression2019-xception：1610.02357v3，8頁全文；原生檢視第5、6、7頁。
- compression2019-squeezenet：1602.07360v4，13頁全文；原生檢視第4、6、7、8頁。
- compression2019-optimal-brain-damage：NeurIPS 1989，8頁全文；原生檢視第3、4、5、6頁。
- compression2019-binarized-networks：1602.02830v3，11頁全文；原生檢視第2、3、4、7頁。
- compression2019-xnor-net：1603.05279v4，17頁全文；原生檢視第6、8、9、10、12、14頁。
- compression2019-msdnet：1703.09844v5，14頁全文；原生檢視第3、4、6、7、8、9頁。
- compression2019-adaptive-inference：1702.07811v2，10頁全文；原生檢視第3、4、5、6頁。

## 實作會用到的差異

### mobilenet

- 第2、3頁｜Depthwise and pointwise cost：For output spatial area H×W, standard K×K convolution uses K²MN·HW MACs; depthwise plus pointwise uses (K²M+MN)·HW. The paper derives its displayed formula for stride-one equal spatial sizes.
- 第4、5、6頁｜Width and resolution：Width α scales the depthwise term linearly and pointwise term quadratically. Resolution ρ scales MACs approximately by ρ² while convolution weights stay fixed. ImageNet Table6/7 report the exact model comparisons used in the paper.
- 第3、4頁｜Activation placement：MobileNet Figure3 places BN and ReLU after both depthwise and pointwise convolutions; the initial layer is a full convolution.
- 第4頁｜Table1 final depthwise stride：The original PDF prints s2 for the final 3×3×1024 depthwise row while keeping the next feature map 7×7. The official TensorFlow MobileNetV1 definitions use stride1 for the final depthwise layer.
- 第4頁｜Table2 arithmetic：The original PDF prints 1.19% MAC share for the first full 3×3 convolution. Exact layer arithmetic gives 10,838,016 / 568,740,352 = 1.9056175567%. The other reported shares match rounding: pointwise94.86%, depthwise3.06%, classifier0.18%.

### xception

- 第2、3、5、7頁｜Depthwise/pointwise intermediate activation：Xception uses no nonlinearity between depthwise and pointwise inside a SeparableConv. Figure10 compares intermediate ReLU/ELU/none; none converges faster and reaches the better reported ImageNet result. BN follows each complete Convolution/SeparableConvolution in Figure5.
- 第2、3頁｜Operation order：The paper treats reversed spatial/channel order as a minor architecture difference in stacked networks. This is an architectural argument; the two linear operators generally have different outputs when channel-specific filters differ.
- 第5、6頁｜Model and metric scope：ImageNet single-crop validation top1 is79.0% versus78.2% for InceptionV3. Table3 reports22,855,952 versus23,626,728 parameters and28 versus31 training steps/second on60K80 GPUs; the speed metric is synchronous training throughput.

### shufflenet

- 第2、3頁｜Shuffle and group connectivity：Reshape(g,n), transpose and flatten permutes channels before the second grouped pointwise convolution. The amount of cross-group mixing depends on group/channel counts; C6,g3 gives new groups with inputs from two of three old groups. Figure1 uses a different example with g3,n3.
- 第3頁｜Activation and stride：Figure2 has BN/ReLU after first grouped pointwise, channel shuffle, depthwise with BN and no ReLU, final grouped pointwise with BN, then shortcut/add/ReLU. Stride2 uses average-pooling shortcut and channel concatenation.
- 第3、4頁｜Complexity convention：Stride1 unit MACs are hw(2cm/g+9m). Table1 explicitly defines FLOPs as multiplication-adds; report the paper values as MACs or explain this convention.
- 第7、8頁｜Measured mobile latency：Table8 uses one thread on Qualcomm Snapdragon820. For 224×224, ShuffleNet .5×g3 is15.2ms and AlexNet184.0ms (12.1053×); the headline about13× depends on the tested resolution. Shuffle1×g3 is37.8ms; 2×g3 is108.8ms; MobileNet1.0 is110.0ms.
- 第7、8頁｜Operations and measured latency：SE has a small arithmetic increment but reported mobile inference is25–40% slower. The authors report roughly4× theoretical cost reduction producing about2.6× speedup in their implementation.
- 第7頁｜SqueezeNet cross-source operation count：ShuffleNet Table6 reports SqueezeNet833M multiplication-adds, whereas MobileNet Table9 reports1700M Mult-Adds. These are different source figures. A paper-dimension SqueezeNet calculation gives832,667,936 convolution MACs; the current author deploy has a conv10 padding difference described separately.

### squeezenet

- 第4頁｜Fire module：A 1×1 squeeze feeds parallel1×1 and3×3 expand convolutions; concatenate their outputs. Figure1 depicts filters, not activation maps. Excluding biases, the parameter count is Ms+se1+9se3.
- 第6、7頁｜Size and compression conditions：The raw architecture has1,248,424 parameters and paper size4.8MB. Table2's0.47MB uses pruning plus6bit DeepCompression;8bit gives0.66MB. The quoted33% sparsity is retained density, consistent with421,098 retained parameters out of1,248,424; sparse indices add storage overhead.
- 第7頁｜Quantization representation：DeepCompression uses shared codebooks and indexes. The cited Ristretto experiment stores weights/activations in8bit and computes in8bit, reporting less than one percentage-point loss; attach the result to that experiment.
- 第8、9、10頁｜Architecture comparisons：Figure3a: squeeze ratio .125→.75, top5 accuracy80.3→86.0%, model4.8→19MB. Table3 simple bypass60.4/82.5 top1/top5 at4.8MB; complex bypass58.8/82.0 at7.7MB; baseline57.5/80.3 at4.8MB.
- 第4、6頁｜Spatial dimensions and final pooling：Native Table1 prints input224 but conv1 output111, and maxpool8 output13×12 before fire9 returns13×13. Author deploy input227 matches conv1 output111. Section3.3 says max-pooling afterconv10, while Table1/Figure2 and deploy specify global average pooling.
- 第6頁｜Final convolution deployment difference：Paper Table1 conv10 remains13×13, consistent with1×1 padding0. Current author v1.0 deploy declares1×1 padding1, producing15×15 before global average pooling. Paper-dimension convolution cost832,667,936 MACs; current deploy variant861,339,936 MACs. Parameter count is the same.
- 第6頁｜Fire8 table count：Native Table1 prints188,991 before-pruning parameters for Fire8; direct accounting gives188,992. Summing the architecture gives the paper's stated total1,248,424.
- 第8、9頁｜Figure3b discrepancy：Native Figure3b labels the plateau85.3%, whereas surrounding p9 text says85.6%. Quote the selected figure/text value with its location.

## 逐層計數

MobileNet：4209088個卷積／分類器權重、568740352 MAC；未計bias與BN。
SqueezeNet論文尺寸：1248424個參數、832667936卷積MAC。作者目前deploy的conv10 padding1版本是861,339,936 MAC。

原始連結、完整逐層數字、channel shuffle示例與操作順序反例收在同名JSON。

## Optimal Brain Damage（1989）

全文8頁與第3、4、5、6頁原圖已讀完。

- 第3,5頁｜Saliency and assumptions：Taylor expansion gives deletion cost approximately −gᵢwᵢ+½Hᵢᵢwᵢ². OBD uses convergence, a local quadratic model, and diagonal Hessian approximation, yielding sᵢ=½Hᵢᵢwᵢ². Delete low-saliency parameters, freeze them at zero, retrain, and repeat.
- 第4頁｜Curvature calculation：The paper averages per-example MSE curvature over training data. Its layerwise diagonal calculation and shared-weight summation omit mixed derivative contributions.
- 第5,6頁｜Original experiment：The network has2578 free parameters and approximately100,000 connections; approximately9300 training and3350 test digits. Figure1 compares magnitude/OBD deletion and predicted/actual log-MSE. Its horizontal axis counts remaining parameters; pruning moves right-to-left.
- 第6頁｜Reported approximation and retraining ranges：Prediction agrees up to approximately800 deletions. After retraining, reported train/test MSE stays similar through approximately1500 deletions. Figure2 measures log-MSE in dB; no classification-accuracy percentage is plotted.
- 第4頁｜Printed second-derivative sign：Native Equation7 prints a minus before f″·∂E/∂x. Direct chain-rule differentiation gives a plus; the independent calculation below records the discrepancy.

逐項刪除、同時刪除與chain rule的獨立推導與有理數計算見同名JSON；歷史圖的橫軸是剩餘參數、縱軸是log-MSE。

## Binary and adaptive papers — completed source review

Added four papers, 52 complete text pages and 20 native pages. Combined root scope: nine papers, 99 pages and 36 native pages. Transfer independently covers the remaining seven papers and 115 pages.

### BNN and XNOR-Net

BNN retains real-valued training accumulators and gradients while using binary weights and hidden activations in forward computations. Its Equation 4 uses the clipped indicator surrogate. XNOR page 6 prints an extra r in that derivative; the lesson uses the BNN equation. For a negative preactivation r=-1/2 and upstream gradient2, the correct indicator surrogate passes2, whereas the extra printed r produces-1.

XNOR's exact joint scale is mean(abs(X_i*W_i)); its separable alpha*beta replaces that joint mean by a product of means. For X=W=(1,3), the exact scale5 gives objective32, while scale4 gives34. The full shared-alpha surrogate derivative also includes cross-coordinate contributions; the report preserves an exact two-weight calculation.

XNOR page10's 58x is one CPU convolution, excluding allocation and memory access. The62.27x figure is the operation-count model for256 channels and a3x3 kernel. Figure4a uses double precision as the memory reference. BNN's7x complete-MNIST-MLP comparison uses the paper's unoptimized baseline; its3.4x comparison to cuBLAS concerns the8192-cubed matrix multiplication.

### MSDNet

Anytime prediction returns the most recent completed classifier when an external budget ends. Budgeted batch prediction allocates average work unevenly using validation-fitted confidence thresholds. Figures5 and7 plot MUL-ADD budgets. The ImageNet black curve in Figure7 selects among three MSDNet sizes by validation accuracy.

The normalized finite geometric expression on page6 describes target marginal exit shares. For q=1/2 and three exits, it gives(4/7,2/7,1/7), with conditional exit rates(4/7,2/3,1). A literal constant conditional exit rate1/2 with a forced final exit gives(1/2,1/4,1/4). The numerical report preserves both costs.

### Adaptive Neural Networks

Native pages3–5 confirm four formula corrections: classification error uses a not-equal indicator; the continuation branch uses gamma=+1; the stage2 stop decision compares lambda*(L2-L3)_+ with the cost of N3; Equation9 retains lambda on the excess-loss terms from Equation8. A concrete case with L2=1,L3=0,lambda=10 and tau(N3)=2 gives stop cost10 and continuation cost2. The printed reversed loss difference chooses the opposite action.

For an executable cascade, actions through an intermediate model include that model's already trained downstream continuation cost and returned prediction. The paper's measurements use Titan X Pascal/CuDNN5 and include policy overhead while excluding image loading and preprocessing. Whole-network selection and within-network early exits have separate speedup results.

The JSON report records source versions, every read page, native page locations, exact arithmetic and the scope of each claim.
