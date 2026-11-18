# 2020 TA 自監督學習：來源覆核

原片80段ASR、31頁PDF、31張PPT及超連結全部閱讀；PPT沒有講者備註。306張候選原幀以11張contact sheets逐一檢視，最後33張原片圖全部原尺寸核讀。

新增八篇原論文共116頁全文已讀；各論文的關鍵圖表原尺寸頁碼保留在JSON。七篇語言模型論文沿用先前103頁的完整閱讀，並核對版本與本篇新增推導所用段落。新增來源與舊閱讀紀錄均對應到現有Windows原檔。

## 直接影響講義的修正

- ASR 377–430：Describe reused components by downstream task: encoder for classification; encoder and decoder for sequence generation. Do not define self-supervised learning by keeping the decoder.
- ASR 569–720; slides 11：ELMo obtains its LM targets from text and is self-supervised. Explain frozen contextual features and task-specific layer mixture; GPT fine-tunes pretrained weights.
- slides 12; GPT p4：GPT similarity task processes both sentence orders, adds their representations, then applies a linear head. Original GPT fine-tuning may include auxiliary LM loss (lambda .5); course oral description is abbreviated.
- slides 13; ASR 900–1029：15% selects prediction positions; 80/10/10 is conditional on those selected positions. Compute MLM loss only at selected positions, including unchanged selected tokens. At a [MASK] position the original token is withheld. Explain available context, not a supposed necessity to discard the current token's information in an autoregressive LM.
- slides 14：Show sentence classification, token classification and extractive QA heads. Include original BERT NSP and the RoBERTa ablation's input-packing conditions when discussing its removal.
- slides 15–16：Autoregressive factorization can use an arbitrary order. XLNet changes visibility/factorization order while preserving original token positions. Query stream excludes target token content; content stream can include it.
- slides 17：BART uses a bidirectional encoder and autoregressive decoder; corrupted input and reconstructed output lengths can differ. The slide's fixed-length wording concerns aligned MLM positions, not globally fixed input length. Correct Lewis year to 2019 preprint / 2020 ACL.
- slides 18：ELECTRA discriminator labels whether sampled token equals original; correctly regenerated selected tokens are original. Generator optimizes MLM; discriminator checks all valid tokens. Correct Clark year to 2020.
- slides 19：RoBERTa: dynamic masks, training/data/input-packing study. ALBERT: embedding factorization, cross-layer parameter sharing, SOP. Preserve pretraining/evaluation settings.
- slides 20–22; Context paper：Keep image generation experiments separate from feature-transfer experiments. Original AlexNet feature learning uses reconstruction loss; adversarial joint loss is used in another inpainting architecture. Define our own MSE explicitly if using a squared-error numerical example; paper Eq1 prints an L2 norm.
- slides 23–24：Primary source is Colorful Image Colorization (2016): L channel in, ab channels predicted, concatenate original L with prediction to form color image. Slide23 shows an intermediate color-only view and slide24 the combined result.
- slides 25：Jigsaw predicts a selected permutation class, commonly 1000 from 9!. Use one coherent crop/tile configuration; v3 contains 225/75/64 and 255/85/64 descriptions. Distinguish pretext puzzle accuracy from downstream detection.
- slides 26–27：RotNet takes one rotated image and predicts one of four rotation classes. Rotations by 90-degree multiples need no interpolation. Intermediate-block features and different evaluation heads yield different reported accuracies.
- slides 28：CPC predicts future latent matching, with N total candidates and N−1 negatives. Use z^T W c with dimension-consistent Wc. State marginal-independent negative assumptions only where deriving an MI bound. Correct slide attribution year from 2020 to 2018.
- slides 29–30：SimCLR shares encoder/projection weights across two augmented views. Contrastive loss uses z=g(h); downstream protocol uses h. A batch of N original images yields 2N views; denominator contains 2N−1 candidates including the positive and excluding self.
- slides 30; SimCLR p4/p12–13：The slide displays augmentations tested in ablations. Default ImageNet policy uses crop/resize/flip, color distortion and Gaussian blur; every displayed transform is not applied by default. CIFAR uses a modified stem and omits blur.
- SimCLR Table6 and B8：Standard-width ResNet50 69.3% and 4x-width 76.5% are different 1000-epoch models. Linear probing and full fine-tuning must be labeled separately; do not say all architectures match supervised models.

## 補充對位

- CPC oral remark near the transition is not an architectural description: g_ar summarizes past latents, with the target in the future.
- Jigsaw appendix selects permutations by the sum of Hamming distances to selected permutations; it is not the max-min rule.
- 225/75/64 yields expected neighboring gap11px over uniform offsets0..11; one actual grid may have another mean.
- Context encoder VOCTable2 AlexNet L2 representation: classification56.5mAP, detection44.5mAP, segmentation29.7IoU; do not substitute adversarial image-generation training.
- Colorization L-to-ab evaluation uses original RGB68.3, grayscale52.7, recolored56.0 on the cited VGG classification setup.
- RotNet CIFAR nonlinear heads at successive blocks are85.07,89.06,86.21,61.73; distinguish the separate ImageNet readout tables.
- CPC speaker64.6 and phone65.5 are different tasks; context length/100h/41phones belong to the corresponding evaluation.
- SimCLR Table6 is PDFp7; projection-head ablation is p6, temperatures p7, CIFAR details p18.
- SimCLR v3 PDF20pages is dated2020-07-01, later than this video upload2020-06-11.
- SimCLR CIFAR error bars come from learning-rate/epoch configurations, not repeated random seeds.
- The120degree three-pair construction attains log(1+4e^-3); the lesson does not assert global optimality.
- Frame424 shows a laser pointer at the complete decoder. SimCLR views2296, positives2256 and negatives2272 are separate complete animation states.
