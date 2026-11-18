# Train+Test as RNN 2019：獨立來源互審

原片17段、補辨識93段、SNAIL17頁、MANN13頁均已全文讀完；15張關鍵原頁已原尺寸核讀。同課列 More Meta(v6)32頁PDF、32張PPT與14則實質備註也已讀完，內容屬2022年的另一講題。

## video_scope

來源：video 0–466.694s

Metric approaches reviewed first; general network consumes support image/label pairs and a final image with a zero label vector; MANN and SNAIL introduced; final Omniglot and mini-ImageNet tables compared.

## snail_protocol

來源：SNAIL pp3,6,13

Support labels are paired with the same-time example; the query is last and has no label. K is sampled uniformly from 1 to 5 for each N-way trained model. Cross entropy is applied to the final query; original image embedding and SNAIL are trained end to end.

## snail_architecture

來源：SNAIL pp3–4,13

Dense block uses tanh branch times sigmoid branch and concatenates new channels. Attention uses QK^T/sqrt(K), masks future positions, reads weighted values, then concatenates. Original few-shot stack has three attention and two TC blocks; Omniglot uses a four-block convolutional image embedding.

## snail_dilation_printed_index

來源：SNAIL p4 native; p15 native

Printed loop starts i=1 and uses dilation 2^i. For a kernel-2 TC stack, this literal choice reaches only offsets that are even. A stack with dilations 1,2,4,... covers every past offset within its receptive field. The author has selected the latter for the compact experiment and will state this explicit choice. The p15 random-architecture search includes R=1,2,4,8,16.

## omniglot_printed_counts

來源：SNAIL p6 native; MANN pp4,13 native

SNAIL prints 1632 classes and a 1200/432 split. MANN prints 1200/423 and test classes1201–1623. The new experiment records its actual data split800/164/659 from saved data.

## snail_omniglot_table

來源：SNAIL p6 Table1 native

SNAIL 5-way1-shot99.07±.16, 5-way5-shot99.78±.09, 20-way1-shot97.64±.30, 20-way5-shot99.36±.18. MAML 5-way5-shot99.9±.3 has a larger mean and overlapping intervals. Table caption bolds best means and rows with overlapping confidence intervals; lecture's all-best phrase needs precise table-based wording.

## snail_ravi_transcription

來源：SNAIL p6 Table2 native; earlier Ravi full peer

SNAIL Table2 prints Ravi & Larochelle43.4±.77 and60.2±.71; retain its identity as this paper's table when shown. The earlier Ravi primary-paper review found a distinct60.60 value in the original report.

## snail_ablations

來源：SNAIL p14 Table6 native

Stacked LSTM with comparable parameter counts reached78.1/90.8 on5-way Omniglot. Attention-only attained performance equivalent to full SNAIL on5- and20-way Omniglot. On mini-ImageNet, attention-only49.9/63.9 and TC-only55.1/61.2 compare with full55.71/68.88. Shallow embedding45.1/55.2; deeper-embedding MAML overfit in that experiment.

## snail_transfer

來源：SNAIL p15 native

Frozen SNAIL weights with a newly trained target embedding transfer in both directions; a separate setup trains only an intermediate linear map. These are the actual trained components behind the transfer results.

## snail_rl_scope

來源：SNAIL pp7–10,16–17

Within one meta-RL task, state persists across episodes, with previous action/reward and an episode-end flag. Original RL experiments use TRPO+GAE. Attention removal preserved bandit performance but degraded tabular MDP performance; attention-only failed in these experiments. These are task-specific empirical observations.

## mann_delayed_labels

來源：MANN pp2–3,11–13

Inputs are(x_t,y_{t-1}), each step predicts y_t and contributes loss. Episode-specific class labels are reassigned. Controller memory binds the previous example to the subsequently supplied label.

## mann_reads_writes

來源：MANN pp3–4,11–12 native

Cosine scores feed softmax read weights; weighted row values are read. Usage decays then receives read/write weights. A learned gate combines previous reads with previous least-used indicators; least-used memory is cleared before writing. Four reads are concatenated in reported runs.

## mann_shot_table_mapping

來源：MANN p5 Table1 native; SNAIL p6 Table1 native

MANN82.8 and94.9 are accuracy at the second and fifth occurrence, respectively. The fifth occurrence has four prior occurrences. SNAIL places those values under its1-shot/5-shot headings. Preserve exact original occurrence labels when explaining MANN.

## mann_first_instance

來源：MANN pp4–5,13 native

First occurrence accuracy can exceed1/N by avoiding already assigned labels; MANN reports36.4% versus20% unconditional uniform chance. The first episode timestep and a class's first occurrence later in an episode have different available label information.

## mann_string_labels

來源：MANN pp4–5,12–13 native

Five symbols from a five-symbol alphabet make3125 strings encoded in25 dimensions with five ones. Five independent categorical outputs predict the symbols; the loss sums their cross entropies across time.

## mann_data_controls

來源：MANN pp4–8,12–13

20x20 images,1200train/423test classes; small translations and rotations plus class-level right-angle rotations. Episode image counts per class need not be equal.100000training episodes; weights fixed during test. External memory is normally wiped between episodes; persistent-memory and curriculum variants are separately reported.

## mann_regression

來源：MANN pp6–8,12 native

Functions are sampled from a fixed-hyperparameter GP; delayed function values are input. The network predicts a Gaussian distribution. The GP reference receives the true generating hyperparameters; Figure5 compares both after20samples.

## mann_human_comparison

來源：MANN pp4,13 native

Nine participants each completed two scored trials after practice,5classes/50images,untimed responses and no external notes. These are the conditions for the paper's human comparison.

## same_row_deck

來源：MoreMeta(v6), all32PDF/PPTslides and14notes

The2022deck covers four later links between meta learning and other learning settings; it is tracked as a same-row source relationship, not attributed to this2019video's figures.



## 補查：開場投影片與原片

官方2019 Meta2(v4)第17頁與原片40秒的貓／狗 Learning+Prediction 示意一致。完整30頁PDF、30張PPT與15則實質notes已在LSTM27獨立互審讀完；本次重新從官方legacy課表開啟PDF，另將第17頁以1080×810原尺寸核圖。第18–30頁進入metric-based方法，後半RNN、MANN與SNAIL仍以本片原幀為來源。2022 MoreMeta(v6)第3頁也重新原尺寸確認，其四個主題屬另一堂課。

另外逐張查看原片40、85、120、190、210、250、300、350、430、450秒：保留動畫出現順序，190秒尚未畫出query CNN，210秒才有完整三路輸入。末段表格保留SNAIL本文所列Ravi60.2的版本口徑。


## 2022 HW15 與 TA 延伸

完整讀完21頁原PDF、官方Notebook41格（17程式格）、TA影片330段ASR（1073.505秒），另逐張看第4、7、8、14、15頁原尺寸。測試資料為640回合，各有5張support與5張query。第一道報告題的task_num實際限制character資料夾數，TA571–607秒也明確用不同字元類別解釋；第二道固定訓練設定，只改inference時對support的更新步數。

原Notebook第36格寫query更新，程式的BaseSolver與MetaSolver則都以support loss更新fast_weights；第40格MAML連結誤指ANIL論文。functional_forward保留微分圖，接收明確傳入的fast_weights，功能式BN每次使用當前batch統計。上述源稿細節已通知作者。
