# HW5 翻譯作業：資料與評估流程交叉覆核
日期：2026-11-10
覆核者：learning_methods
結果：通過，沒有待修的資料、切分、評估或輸出流程問題。

## 實際閱讀範圍
- .qa/machine-translation-workshop-draft.json，SHA 2eb4a81323167fd282791fa00a637f88532605a84f35d09df2a7b4b87e609055。
- 完整讀取以下10節：paired-rows-and-split、sentencepiece-and-vocabulary、padding-and-shift、validation-loss-and-generation、bleu-counts-and-signature、checkpoint-and-resume、run-the-small-experiment、prediction-order、back-translation、back-translation-files，含圖說與程式片段。
- experiments/machine_translation_workshop.py，529行全文，SHA 32e8ea767f30dfb268e09423a00ec191fa3ab7a53fca7f70f1c7b9fedd63b705。
- sources/code/ml2021-hw05-zh.ipynb 的 cells 9、17、18、20、21、22、24、25、27、28、29、31、41、77、78、80、91、93、104、106、108、110、112，核對原資料清理、切分、tokenization、validation、checkpoint、prediction與BT接檔。
- experiments/output/machine-translation-workshop/checks.json 的 environment、dataset、tokenizer、shapes、initial_train、final_train、final_valid、optimizer_resume、bleu、output_order；translations.json 的4句valid完整輸出。
- 這次覆核採讀取既有實跑產物及逐段程式檢查，未重跑訓練；根已另外全文覆核講義及數值輸出，math 負責模型形狀與推導。

## 通過依據
1. 英中句對沿同一組索引切分；393,980 × 0.99 = 390,040.2，labels/N<0.99 保留整數索引0至390,040，共390,041 train，餘3,939 valid。測試集清理關閉長度／比例過濾，原始行次保存。新例子用 zip_longest 檢查兩側行數，配對單位正確。
2. 原cell27 tokenizer用train+valid兩種語言；小例子只fit17句train雙語。講義清楚描述兩者範圍。SPM輸出piece字串後再查模型dictionary，SPM ID與embedding ID兩層分明。輸出42項SPM與40個模型dictionary位置、特殊ID0/1/2/3及4個對照值均吻合。
3. target的EOS移到previous開頭，target自身仍保留終止EOS；PAD位置不算loss。valid source(4,17)、target/previous(4,7)、19個有效target tokens與程式一致。
4. evaluate加總所有有效token loss，再除總token數；原cell78的batch mean平均問題說明正確。小例子17/19個teacher-forcing位置正確、89.47%，4句自由生成有3句全對、鳥→狗一錯，BLEU92.60656668，三項數值與生成內容一致。
5. corpus BLEU按全資料的n-gram counts聚合。中文例counts[4,2,1,0]、totals[5,4,3,2]、exp平滑precision[80,50,33.3333,25]、BP0.818730753及BLEU34.98330125吻合；逐句均分50與corpus77.70504259的反例一致。signature完整保留zh／mixed／exp／eff:no／2.6.0。
6. 原cell80只存model、stats與Noam step；新稿補optimizer.state_dict及相應恢復，Noam包裝器_step同步說明正確。Adam反例同權重1.1與同LR0.1，恢復動量1.092302、只恢復權重1.0，與程式與輸出一致。
7. restore_prediction_order檢查重複、缺漏、額外ID及換行，按expected_ids重建。例子iterator[20,15,7,2]回到[2,7,15,20]，4行譯文符合對應輸入；正式4000句的無表頭一行一句格式明確。
8. BT正向資料為生成英文source＋原自然中文target。原inference_step會讀sample["target"]，因此占位英文用來接原生成介面的解釋正確；產生英文後重新tokenize／binarize到synthetic，避免把占位檔接入訓練。
9. synthetic的train.zh-en.zh／en各自對到train1.en-zh.zh／en，內容語言角色正確。原cell41確實combine=True，train1會加入train；valid/test沿用原資料。正反向分開checkpoint、方向與BLEU tokenization設定一致。
