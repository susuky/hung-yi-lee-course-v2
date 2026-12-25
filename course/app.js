(() => {
  'use strict';
  history.scrollRestoration = 'manual';
  const assetVersion = new URL(document.currentScript.src).searchParams.get('v') || 'study-v2';
  const lessons = Array.isArray(window.LESSONS) ? window.LESSONS : [];
  let catalog = window.CATALOG || {videos: [], materials: [], playlists: [], ...(window.CATALOG_SUMMARY || {courses: []})};
  let production = window.PRODUCTION || {videos: [], items: [], courses: [], summary: {total: 0, complete: 0, started: 0, unstarted: 0, remaining: 0}};
  const byId = new Map(lessons.map(lesson => [lesson.id, lesson]));
  const ready = lessons.filter(lesson => lesson.status === 'ready');
  window.LESSON_PAGES = Object.create(null);
  const pageLoads = new Map();
  const dataLoads = new Map();
  const engine = window.StudyEngine;
  let labsLoad;
  let mathLoad;
  function ensureData(path) {
    if (!dataLoads.has(path)) dataLoads.set(path, loadDataScript(path).catch(error => { dataLoads.delete(path); throw error; }));
    return dataLoads.get(path);
  }
  async function ensureCatalog() {
    if (!window.CATALOG) await ensureData('data/catalog.js');
    catalog = window.CATALOG;
  }
  async function ensureProduction() {
    if (!window.PRODUCTION) await ensureData('data/production.js');
    production = window.PRODUCTION;
  }
  function ensureMath() {
    if(!mathLoad) {
      const style=new Promise((resolve,reject)=>{
        const link=document.createElement('link');link.rel='stylesheet';link.href='assets/vendor/katex/katex.min.css';
        link.onload=resolve;link.onerror=()=>{link.remove();reject(new Error('公式樣式載入失敗'));};document.head.appendChild(link);
      });
      mathLoad=Promise.all([style,ensureData('assets/vendor/katex/katex.min.js').then(()=>ensureData('assets/vendor/katex/auto-render.min.js'))]).catch(error=>{mathLoad=null;throw error;});
    }
    return mathLoad;
  }
  function ensureLabs() {
    if (!labsLoad) labsLoad = ['labs', 'extra-labs', 'model-labs', 'generative-labs', 'practice-labs', 'math-labs', 'meta-lab', 'research-labs'].reduce((promise, name) => promise.then(() => ensureData(`assets/ui/${name}.js`)), Promise.resolve()).catch(error => { labsLoad = null; throw error; });
    return labsLoad;
  }
  function loadDataScript(path) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = path + '?v=' + encodeURIComponent(assetVersion);
      script.onload = () => { script.remove(); resolve(); };
      script.onerror = () => { script.remove(); reject(new Error(path)); };
      document.head.appendChild(script);
    });
  }
  async function ensureLesson(id) {
    const lesson = byId.get(id);
    if (!lesson || Array.isArray(lesson.sections)) return;
    if (!pageLoads.has(id)) {
      const loading = loadDataScript('data/lesson-pages/' + encodeURIComponent(id) + '.js').then(() => {
        const page = window.LESSON_PAGES[id];
        if (!page || !Array.isArray(page.sections)) throw new Error(id);
        Object.assign(lesson, page);
        delete window.LESSON_PAGES[id];
      }).finally(() => pageLoads.delete(id));
      pageLoads.set(id, loading);
    }
    await pageLoads.get(id);
  }
  const topics = ['基礎與訓練', '推論與架構', '模型訓練與調整', 'Agent與強化學習', '影像生成', '語音與語言', '進階專題', '線性代數', '電路學', '作業與實作'];
  const routeDefs = [
  {
    "id": "local-llm",
    "title": "看懂本機模型與推論",
    "lessonIds": [
      "prompt-design-2024",
      "prompt-decomposition-tools-2024",
      "agent-collaboration-2024",
      "llm-pretraining-2024",
      "llm-instruction-tuning-2024",
      "llm-rlhf-2024",
      "transformer-next-token-2024",
      "llm-interpretability-2024",
      "chatgpt-misconceptions-2023",
      "chatgpt-pretraining-2023",
      "chatgpt-research-questions-2023",
      "pretrain-alignment",
      "chatgpt-midjourney-text-adventure-2023",
      "genai-principles-2025",
      "genai-breakthroughs-2025-spring",
      "genai-fundamentals-2025-workshop",
      "llm-learning-journey-2025",
      "llm-capability-tests-2024",
      "ai-essay-writing-workshop-2024",
      "genai2024-hw3-api-apps",
      "lecture-summary-workshop-2024",
      "ai-hypnosis-workshop-2024",
      "llm-facts-bias-detection-2024",
      "llm-bias-measurement-2023",
      "llm-prompt-hacking-2024",
      "nlp-adversarial-attacks-2022",
      "nlp-generators-defenses-2022",
      "nlp-imitation-backdoors-2022",
      "llm-anatomy-workshop",
      "ai-brain-science-2025",
      "llm-neuron-explanations-2023",
      "attention-basics",
      "token-attribution-workshop-2024",
      "transformer-generation",
      "large-model-data-2023",
      "knn-language-model-2023",
      "instruction-distillation-2023",
      "vision-language-understanding-2024",
      "gemma-observation-workshop-2025",
      "seq2seq-training-decoding",
      "kv-cache",
      "flash-attention",
      "position-encoding",
      "long-context",
      "latent-attention",
      "attention-variants-2022",
      "linear-attention-mamba",
      "cache-strategies",
      "fast-inference-workshop",
      "speculative-decoding-reference-2024",
      "specinfer-token-trees-2024",
      "frugalgpt-cascade-2023",
      "reasoning-scaling",
      "test-time-scaling-workshop",
      "reasoning-training",
      "reasoning-efficiency",
      "llm-evaluation-pitfalls-2025",
      "contrastive-decoding",
      "test-time-entropy",
      "compression",
      "network-compression-decision-workshop-2021",
      "foundation-lifelong-learning-2025",
      "finetuning-forgetting",
      "prompting-and-finetuning-2023",
      "pretrained-language-models-analysis-aacl2022",
      "pretrained-contrastive-learning-aacl2022",
      "parameter-efficient-finetuning-aacl2022",
      "few-shot-prompting-aacl2022",
      "plm-efficient-adaptation-ta-2022",
      "rlhf-ghibli-2025-spring-workshop",
      "tang-poem-finetuning-2024",
      "human-preference-dpo-workshop-2024",
      "genai2024-hw8-safety-lab",
      "finetuning-workshop",
      "data-selection-finetuning-2025",
      "spring-finetuning-forgetting-2025",
      "finetuning-forgetting-2025-workshop",
      "finetuning-forgetting-workshop",
      "model-editing",
      "model-editing-workshop",
      "model-merging",
      "model-merging-workshop",
      "lora-merging-workshop-2025",
      "spring-rag-agents-workshop",
      "agent-tool-loop",
      "self-reflection-agents-2023",
      "agent-runtime",
      "generative-agents-village-2023",
      "eigenvalues",
      "diagonalization"
    ]
  },
  {
    "id": "coding-agent",
    "title": "設計與改善 Coding Agent",
    "lessonIds": [
      "genai-generalist-2024",
      "prompt-design-2024",
      "prompt-decomposition-tools-2024",
      "agent-collaboration-2024",
      "ml2026-course-guide",
      "genai2024-hw3-api-apps",
      "ai-hypnosis-workshop-2024",
      "agent-principles-2024",
      "llm-agent-survey-2023",
      "agent-tool-loop",
      "tool-use-webgpt-toolformer-2023",
      "self-reflection-agents-2023",
      "agent-planning-2025",
      "llm-planning-execution-2023",
      "agent-runtime",
      "context-selection",
      "spring-rag-agents-workshop",
      "rag-workshop",
      "context-memory",
      "generative-agents-village-2023",
      "harness-feedback",
      "evaluation-agent",
      "llm-capability-tests-2024",
      "llm-facts-bias-detection-2024",
      "llm-prompt-hacking-2024",
      "malicious-instruction-defense-workshop",
      "tag-guardian-workshop",
      "reasoning-scaling",
      "test-time-scaling-workshop",
      "reasoning-efficiency",
      "agent-collaboration",
      "contrastive-decoding",
      "self-correction",
      "self-improving-experience",
      "self-improving-training",
      "test-time-entropy",
      "agent-research",
      "tabular-agent-workshop-2025",
      "ai-engineer-agent-workshop",
      "teaching-monster-workshop",
      "genai-breakthroughs-2025-spring",
      "reinforcement-learning-2016",
      "policy-gradient-supplement-2018",
      "q-learning-2018",
      "pong-policy-gradient-hw2018",
      "breakout-dqn-hw2018",
      "sparse-reward-curriculum-2018",
      "imitation-learning",
      "reinforcement-learning-advanced-ta-2020",
      "mlds2017-a3c",
      "mlds2017-imitation-bc-irl",
      "mlds2017-imitation-gail",
      "mlds2017-imitation-transfer-skills",
      "mlds2017-qlearning-ddpg"
    ]
  },
  {
    "id": "train-small-model",
    "title": "訓練與調整小模型",
    "lessonIds": [
      "llm-pretraining-2024",
      "llm-instruction-tuning-2024",
      "llm-rlhf-2024",
      "transformer-next-token-2024",
      "llm-interpretability-2024",
      "ml2026-course-guide",
      "ml2021-course-guide",
      "ml2020-course-guide",
      "ml2020-course-rules",
      "pytorch-tutorial-2020",
      "ml2020-hw2-classification",
      "ml2020-hw3-cnn",
      "ml2020-hw4-rnn",
      "ml2020-hw5-explainable-ai",
      "explainable-ai-ta-2020",
      "ml2023-course-guide",
      "ml2022-course-guide",
      "learning-three-decisions-2023",
      "ml-problem",
      "machine-learning-introduction-2017",
      "regression-2017",
      "regression-air-quality-2020-workshop",
      "generative-classification-2016",
      "logistic-generative-discriminative-2016",
      "income-classification-workshop-2019",
      "facial-expression-workshop-2019",
      "support-vector-machines-2016",
      "ensemble-2016",
      "structured-gibbs-2017",
      "structured-svm-2016",
      "sequence-labeling-2016",
      "ml-course-duration-2025",
      "pokemon-learning-theory",
      "training-neural-networks-2025",
      "neural-network-modeling",
      "mlds2017-hw0-mnist",
      "keras-mnist-workshop-2017",
      "mlds2017-fall-a0-fashion",
      "mlds2017-fall-a1-phoneme",
      "keras-mini-batch-2016",
      "keras-training-demos-2017",
      "why-deep-2016",
      "why-deep-composition-2022",
      "universal-approximation-2018",
      "deep-network-expressivity-2018",
      "deep-vs-shallow-2018",
      "bias-variance-2016",
      "generalization-validation",
      "gradient-optimization",
      "gradient-descent-geometry-2016",
      "adaptive-optimizers",
      "optimization-ta-workshop-2020",
      "backpropagation",
      "neural-network-basic-ideas-fall-2015",
      "gradient-descent-and-training-fall-2015",
      "backpropagation-fall-2015",
      "relu-maxout-and-cross-entropy-fall-2015",
      "adagrad-and-momentum-fall-2015",
      "regularization-and-dropout-fall-2015",
      "recurrent-neural-networks-memory-fall-2015",
      "training-recurrent-neural-networks-fall-2015",
      "structured-learning-introduction-fall-2015",
      "structured-linear-model-fall-2015",
      "structured-support-vector-machine-fall-2015",
      "rbm-inference-learning-2015",
      "deep-belief-pretraining-2015",
      "sequence-labeling-fall-2015",
      "hidden-information-fall-2015",
      "graphical-model-factor-mrf-fall-2015",
      "gibbs-sampling-practice-fall-2015",
      "gibbs-sampling-theory-fall-2015",
      "computational-graph-2017",
      "mlds2017-tensorflow-introduction",
      "fully-connected-rnn-2017",
      "cnn-pooling-2017",
      "mlds2017-tensorflow-cnn",
      "language-modeling-2017",
      "highway-grid-lstm-2017",
      "stationary-points-2018",
      "deep-linear-loss-landscape-2018",
      "loss-surface-geometry-2018",
      "generalization-capability-2018",
      "generalization-indicator-2018",
      "homework1-presentations-liu-wu-2018",
      "homework1-presentations-mao-wang-lin-2018",
      "homework1-presentations-huang-tsai-hsu-2018",
      "activation-functions",
      "deep-network-training-2018",
      "learning-to-learn-2018",
      "course-tools-workshop",
      "colab-notebook-workflow-2021",
      "pytorch-tensor-data-workshop",
      "pytorch-training-loop",
      "regression-covid-workshop-2021",
      "regression-workshop",
      "steam-regression-workshop",
      "tabular-agent-workshop-2025",
      "training-diagnosis",
      "dlhlp-course-guide-2020",
      "asr-overview-2020",
      "phoneme-classification-workshop",
      "normalization",
      "batch-normalization-2017",
      "selu-2017",
      "capsule-2017",
      "hyperparameter-search-2017",
      "interesting-facts-2017",
      "regularization-dropout",
      "cnn",
      "voice-conversion-workshop-2020",
      "statistical-voice-conversion-2019",
      "voice-conversion-disentanglement-2020",
      "voice-conversion-cyclegan-stargan-2020",
      "breakout-dqn-hw2018",
      "hw4-pong-preprocess-pysc2-2018",
      "hw4-pong-policy-dqn-2018",
      "hw4-dqn-actor-critic-2018",
      "spatial-transformer-2017",
      "image-classification-workshop",
      "image-representation-workshop-2023",
      "mygo-image-classification-workshop",
      "llm-anatomy-workshop",
      "interpretability",
      "explainable-ml-2019",
      "ai-brain-science-2025",
      "llm-neuron-explanations-2023",
      "generative-model-interpretability-workshop",
      "explainable-ai-workshop",
      "autoencoder-2016",
      "more-autoencoder-2019",
      "unsupervised-hw9-2020",
      "autoencoder-anomaly",
      "anomaly-detection-decisions-2019",
      "machine-learning-next-step-2019",
      "anomaly-detection-workshop",
      "anomaly-centroids-pca-workshop-2020",
      "anomaly-detection-ta-2020",
      "face-anomaly-latent-workshop-2023",
      "adversarial-examples",
      "adversarial-attack-2019",
      "adversarial-attack-ta-2020",
      "ml2020-hw6-adversarial",
      "adversarial-attack-workshop",
      "transfer-and-jpeg-attack-workshop-2022",
      "momentum-diversity-attack-workshop-2023",
      "nlp-adversarial-attacks-2022",
      "nlp-generators-defenses-2022",
      "nlp-imitation-backdoors-2022",
      "attention-basics",
      "transformer-2019",
      "transformer-variants-2020",
      "attention-applications",
      "transformer-generation",
      "gemma-observation-workshop-2025",
      "training-transformer-workshop",
      "seq2seq-training-decoding",
      "non-autoregressive-generation-2020",
      "gated-rnn-sequence-generation-2017",
      "mlds2017-fall-a2-caption",
      "recursive-network-2018",
      "seq2seq-2018",
      "homework2-presentations-2018",
      "seq2seq-hw8-2020",
      "attention-based-model-2018",
      "seq2seq-rnn-attention-2017",
      "asr-listen-attend-spell-2020",
      "asr-ctc-transducers-2020",
      "hmm-foundations-ocw2016",
      "hmm-estimation-ocw2016",
      "asr-hmm-2020",
      "asr-alignment-2020",
      "asr-rnnt-training-2020",
      "asr-language-modeling-2020",
      "ngram-smoothing-ocw2016",
      "end-to-end-asr-workshop-2020",
      "speech-separation-2020",
      "speech-separation-workshop-2020",
      "tts-tacotron-2020",
      "tts-beyond-tacotron-2020",
      "speaker-verification-2020",
      "nlp-tasks-2020",
      "word-embedding-2016",
      "mlds2017-tensorflow-word2vec",
      "elmo-bert-gpt-2019",
      "bert-introduction-finetuning-2020",
      "bert-family-2020",
      "bert-workshop-2020",
      "advancedtips-qa-2017",
      "question-answering-foundations-2020",
      "question-answering-advanced-2020",
      "dialogue-state-tracking-2020",
      "coreference-resolution-2020",
      "multilingual-bert-2020",
      "constituency-parsing-2020",
      "unsupervised-parsing-2019",
      "dependency-parsing-2020",
      "text-style-transfer-2020",
      "text-style-transfer-workshop-2020",
      "controllable-chatbot-2020",
      "audio-bert-pretraining-2020",
      "audio-bert-models-2020",
      "pointer-network-2017",
      "machine-translation-workshop",
      "token-attribution-workshop-2024",
      "puyuma-low-resource-translation-2025",
      "attention-variants-2022",
      "linear-attention-mamba",
      "self-supervised",
      "self-supervised-ta-2020",
      "gpt3-in-context-learning-supplement-2020",
      "self-supervised-speech-image-2022",
      "speech-model-evolution",
      "speech-generation-workshop",
      "spoken-language-model-workshop",
      "bert-question-answering-workshop",
      "bert-pretrained-model-comparison-workshop-2022",
      "bert-three-stories-2022",
      "semi-supervised",
      "pseudo-labeling",
      "graph-label-propagation",
      "graph-neural-network-ta",
      "transfer-learning-2016",
      "domain-adaptation",
      "domain-adaptation-ta-2020",
      "ml2020-hw12-transfer",
      "domain-adaptation-applications-ta-2020",
      "domain-adaptation-workshop",
      "domain-adaptation-feature-report-2022",
      "domain-adaptation-feature-report-2023",
      "meta-learning",
      "meta-learning-map-ta-2020",
      "meta-learning-methods-ta-2020",
      "maml-2019",
      "lstm-learned-optimizer-2019",
      "metric-meta-learning-2019",
      "train-test-rnn-meta-2019",
      "meta-learning-workshop",
      "ml2020-hw13-meta",
      "meta-learning-report-workshop-2023",
      "llm-learning-journey-2025",
      "pretrain-alignment",
      "prompting-and-finetuning-2023",
      "tool-use-webgpt-toolformer-2023",
      "pretrained-language-models-analysis-aacl2022",
      "pretrained-contrastive-learning-aacl2022",
      "parameter-efficient-finetuning-aacl2022",
      "few-shot-prompting-aacl2022",
      "plm-efficient-adaptation-ta-2022",
      "large-model-data-2023",
      "knn-language-model-2023",
      "instruction-distillation-2023",
      "foundation-lifelong-learning-2025",
      "finetuning-forgetting",
      "rlhf-ghibli-2025-spring-workshop",
      "llm-bias-measurement-2023",
      "tang-poem-finetuning-2024",
      "human-preference-dpo-workshop-2024",
      "finetuning-workshop",
      "data-selection-finetuning-2025",
      "spring-finetuning-forgetting-2025",
      "finetuning-forgetting-2025-workshop",
      "finetuning-forgetting-workshop",
      "continual-learning-qa-2021",
      "continual-learning-regularization-2019",
      "continual-learning-mechanisms",
      "continual-learning-evaluation-2019",
      "continual-learning-expansion-2019",
      "continual-learning-workshop",
      "ml2020-hw14-lifelong",
      "lifelong-learning-ta-2020",
      "rotated-mnist-mas-workshop-2023",
      "model-editing",
      "model-editing-workshop",
      "model-merging",
      "model-merging-workshop",
      "lora-merging-workshop-2025",
      "reinforcement-learning-2016",
      "policy-gradient-supplement-2018",
      "q-learning-2018",
      "reinforcement-basics",
      "pong-policy-gradient-hw2018",
      "actor-critic",
      "mlds2017-a3c",
      "mlds2017-imitation-bc-irl",
      "mlds2017-imitation-gail",
      "mlds2017-imitation-transfer-skills",
      "mlds2017-qlearning-ddpg",
      "a3c-ddpg-2018",
      "sparse-reward-shaping",
      "sparse-reward-curriculum-2018",
      "imitation-learning",
      "reinforcement-learning-workshop",
      "reinforcement-learning-report-2022",
      "reinforcement-learning-advanced-ta-2020",
      "reasoning-scaling",
      "test-time-scaling-workshop",
      "reasoning-training",
      "reasoning-efficiency",
      "llm-evaluation-pitfalls-2025",
      "contrastive-decoding",
      "self-improving-training",
      "test-time-entropy",
      "multi-gpu-training",
      "compression",
      "network-compression-2019",
      "network-compression-hw7-2020",
      "network-compression-decision-workshop-2021",
      "frugalgpt-cascade-2023",
      "network-compression-workshop",
      "network-compression-workshop-2022",
      "pruning-distillation-workshop-2023",
      "meta-learning-applications",
      "meta-learning-speech-2021",
      "image-generation-model-families-2023",
      "vae",
      "vae-loss-and-sampling-workshop-2022",
      "gan",
      "gan-foundations-2017",
      "improved-gan-2017",
      "gan-energy-based-2017",
      "gan-ensemble-2017",
      "gan-video-generation-2017",
      "gan-structured-learning-2017-fall",
      "mlds2017-hw3-anime",
      "mlds2017-fall-a4-comics",
      "seqgan-chatbot-2017",
      "seqgan-unsupervised-2017-fall",
      "mlds2017-hw4-chatbot",
      "gan-quick-review-2019",
      "anime-face-translation-2017",
      "gan-evaluation-2017",
      "gan-attention-scaling-ta-2020",
      "gan-single-image-semantic-ta-2020",
      "gan-illustration-reuse-ta-2020",
      "gan-f-divergence-2018",
      "gan-wasserstein",
      "gan-stacking-ensemble-2018",
      "gan-representation-learning-2018",
      "gan-evaluation-conditional",
      "gan-cycle-consistency",
      "gan-unsupervised-conditional-2018",
      "hw3-srresnet-stargan-2018",
      "hw3-conditional-loss-photostyle-2018",
      "hw3-gray-colorizer-2018",
      "gan-evaluation-2018",
      "gan-workshop",
      "ml2020-hw11-gan",
      "normalizing-flow",
      "diffusion-basics",
      "diffusion-objective",
      "diffusion-posterior",
      "diffusion-sampling",
      "diffusion-live-questions-2023",
      "diffusion-image-generation-workshop",
      "diffusion-customization-workshop",
      "face-personalization-workshop-2024",
      "diffusion-six-objects-workshop-2025",
      "flow-matching",
      "flow-matching-workshop",
      "genai-breakthroughs-2025-spring",
      "least-squares-workshop",
      "mlds2017-htc-project",
      "mlds2017-htc-hand",
      "mlds2017-htc-medical",
      "backpropagation-2017-fall",
      "word-representation-sequence-2017-fall",
      "fall2017-recursive-structure",
      "fall2017-rnn-language-modeling",
      "fall2017-gated-sequence-generation",
      "fall2017-deeprl-foundations",
      "critic-dqn-2017-fall",
      "policy-gradient-a3c-2017-fall",
      "ddpg-planning-2017-fall",
      "word-embeddings-2017-fall",
      "glove-word-evaluation-2017-fall",
      "convolution-spatial-transformer-2017-fall",
      "highway-grid-lstm-2017-fall",
      "pointer-memory-networks-2017-fall",
      "mlds2015-fall-hw2-rnn-speech",
      "mlds2015-fall-hw3-structured-acoustic-model",
      "visual-question-answering-fall-2015",
      "language-modeling-fall-2015",
      "speech-foundation-representations-2023",
      "speech-foundation-generation-2023",
      "unsupervised-speech-recognition-synthesis-2020",
      "meta-learning-low-resource-asr-2020",
      "worse-wer-better-bleu-2020",
      "asr-word-embedding-2020",
      "adversarial-spoofing-defense-2020",
      "interrupted-cascaded-pit-2020",
      "speech-foundation-whisper-usm-2023"
    ]
  },
  {
    "id": "foundations",
    "title": "機器學習基礎",
    "lessonIds": [
      "genai-generalist-2024",
      "prompt-design-2024",
      "prompt-decomposition-tools-2024",
      "agent-collaboration-2024",
      "llm-pretraining-2024",
      "llm-instruction-tuning-2024",
      "llm-rlhf-2024",
      "transformer-next-token-2024",
      "llm-interpretability-2024",
      "ml2026-course-guide",
      "ml2021-course-guide",
      "ml2020-course-guide",
      "ml2020-course-rules",
      "pytorch-tutorial-2020",
      "ml2020-hw2-classification",
      "ml2020-hw3-cnn",
      "ml2020-hw4-rnn",
      "explainable-ai-ta-2020",
      "ml2023-course-guide",
      "ml2022-course-guide",
      "genai-ml2025-course-guide",
      "chatgpt-misconceptions-2023",
      "chatgpt-pretraining-2023",
      "chatgpt-research-questions-2023",
      "pretrain-alignment",
      "chatgpt-midjourney-text-adventure-2023",
      "genai-principles-2025",
      "genai-breakthroughs-2025-spring",
      "genai-fundamentals-2025-workshop",
      "generation-strategies-2024",
      "ai-generated-media-workshop-2024",
      "ai-essay-writing-workshop-2024",
      "genai2024-hw3-api-apps",
      "ai-hypnosis-workshop-2024",
      "image-video-generation-2024",
      "generative-world-models-2024",
      "agent-principles-2024",
      "llm-agent-survey-2023",
      "agent-planning-2025",
      "llm-planning-execution-2023",
      "learning-three-decisions-2023",
      "ml-problem",
      "machine-learning-introduction-2017",
      "regression-2017",
      "regression-air-quality-2020-workshop",
      "generative-classification-2016",
      "logistic-generative-discriminative-2016",
      "income-classification-workshop-2019",
      "facial-expression-workshop-2019",
      "support-vector-machines-2016",
      "ensemble-2016",
      "structured-prediction-2016",
      "structured-perceptron-2016",
      "structured-gibbs-2017",
      "structured-svm-2016",
      "sequence-labeling-2016",
      "ml-course-duration-2025",
      "pokemon-learning-theory",
      "training-neural-networks-2025",
      "neural-network-modeling",
      "mlds2017-hw0-mnist",
      "keras-mnist-workshop-2017",
      "mlds2017-fall-a0-fashion",
      "mlds2017-fall-a1-phoneme",
      "keras-mini-batch-2016",
      "keras-training-demos-2017",
      "why-deep-2016",
      "why-deep-composition-2022",
      "universal-approximation-2018",
      "deep-network-expressivity-2018",
      "deep-vs-shallow-2018",
      "bias-variance-2016",
      "generalization-validation",
      "linear-algebra-introduction-2016",
      "colab-linear-algebra-tutorial-2021",
      "linear-algebra-course-guide-2021",
      "vectors-matrices-products-2016",
      "span-linear-combinations-2016",
      "linear-independence-solutions-2016",
      "solving-linear-equations-2016",
      "rref-structure-2016",
      "linear-combination-systems-2021",
      "rank-and-solution-exercises-2021",
      "matrix-multiplication-2016",
      "matrix-products-exercises-2021",
      "alphatensor-matrix-multiplication-2022",
      "linear-combinations-span-exercises-2021",
      "linear-independence-proofs-2021",
      "matrix-inverse-2016",
      "invertibility-rank-exercises-2021",
      "matrix-rank-transpose-exercises-2021",
      "determinants-2016",
      "hill-cipher-homework-2021",
      "subspace-2016",
      "basis-dimension-2016",
      "cycle-detection-homework-2021",
      "matrix-associated-subspaces-2016",
      "subspace-image-preimage-exercises-2021",
      "basis-direct-sum-exercises-2021",
      "determinant-exercises-2021",
      "linear-algebra-midterm-review-2021",
      "coordinates-and-linear-maps-exercises-2021",
      "eigenvalue-polynomial-exercises-2021",
      "eigenbasis-diagonalization-exercises-2021",
      "orthogonal-complement-exercises-2021",
      "orthogonal-operators-positive-definite-exercises-2021",
      "coordinate-system-2016",
      "basis-machine-learning-2016",
      "machine-learning-first-lecture-2016",
      "linear-function-coordinate-2016",
      "rank-review-complement-2016",
      "eigenvalues-eigenvectors-2016",
      "characteristic-polynomial-2016",
      "diagonalization-2016",
      "linear-operator-diagonalization-2016",
      "orthogonality-2016",
      "orthogonal-projection-2016",
      "orthogonal-vectors-2016",
      "orthogonal-basis-2016",
      "cosine-transform-homework-2021",
      "orthogonal-symmetric-matrices-2016",
      "singular-value-decomposition-2016",
      "svd-image-compression-homework-2021",
      "pagerank-2016",
      "pagerank-homework-2021",
      "beyond-vectors-2016",
      "final-review-2016",
      "linear-algebra-chatgpt-exams-2022",
      "orthogonal-projection",
      "least-squares-workshop",
      "gradient-optimization",
      "gradient-descent-geometry-2016",
      "adaptive-optimizers",
      "backpropagation",
      "neural-network-basic-ideas-fall-2015",
      "gradient-descent-and-training-fall-2015",
      "backpropagation-fall-2015",
      "relu-maxout-and-cross-entropy-fall-2015",
      "adagrad-and-momentum-fall-2015",
      "regularization-and-dropout-fall-2015",
      "recurrent-neural-networks-memory-fall-2015",
      "training-recurrent-neural-networks-fall-2015",
      "structured-learning-introduction-fall-2015",
      "structured-linear-model-fall-2015",
      "structured-support-vector-machine-fall-2015",
      "rbm-inference-learning-2015",
      "deep-belief-pretraining-2015",
      "sequence-labeling-fall-2015",
      "hidden-information-fall-2015",
      "graphical-model-factor-mrf-fall-2015",
      "gibbs-sampling-practice-fall-2015",
      "gibbs-sampling-theory-fall-2015",
      "computational-graph-2017",
      "mlds2017-tensorflow-introduction",
      "fully-connected-rnn-2017",
      "cnn-pooling-2017",
      "mlds2017-tensorflow-cnn",
      "language-modeling-2017",
      "highway-grid-lstm-2017",
      "stationary-points-2018",
      "deep-linear-loss-landscape-2018",
      "loss-surface-geometry-2018",
      "generalization-capability-2018",
      "generalization-indicator-2018",
      "activation-functions",
      "deep-network-training-2018",
      "learning-to-learn-2018",
      "course-tools-workshop",
      "colab-notebook-workflow-2021",
      "nvidia-dli-self-paced",
      "pytorch-tensor-data-workshop",
      "pytorch-training-loop",
      "regression-covid-workshop-2021",
      "regression-workshop",
      "steam-regression-workshop",
      "training-diagnosis",
      "asr-overview-2020",
      "phoneme-classification-workshop",
      "normalization",
      "batch-normalization-2017",
      "selu-2017",
      "capsule-2017",
      "hyperparameter-search-2017",
      "interesting-facts-2017",
      "regularization-dropout",
      "cnn",
      "voice-conversion-workshop-2020",
      "voice-conversion-disentanglement-2020",
      "statistical-voice-conversion-2019",
      "breakout-dqn-hw2018",
      "hw4-pong-preprocess-pysc2-2018",
      "hw4-pong-policy-dqn-2018",
      "hw4-dqn-actor-critic-2018",
      "spatial-transformer-2017",
      "image-classification-workshop",
      "image-representation-workshop-2023",
      "neighbor-embedding",
      "matrix-factorization-2017",
      "compression",
      "network-compression-2019",
      "network-compression-hw7-2020",
      "network-compression-decision-workshop-2021",
      "network-compression-workshop",
      "network-compression-workshop-2022",
      "pruning-distillation-workshop-2023",
      "autoencoder-2016",
      "more-autoencoder-2019",
      "unsupervised-hw9-2020",
      "autoencoder-anomaly",
      "anomaly-detection-decisions-2019",
      "machine-learning-next-step-2019",
      "anomaly-detection-workshop",
      "anomaly-centroids-pca-workshop-2020",
      "anomaly-detection-ta-2020",
      "adversarial-examples",
      "adversarial-attack-2019",
      "adversarial-attack-workshop",
      "transfer-and-jpeg-attack-workshop-2022",
      "llm-anatomy-workshop",
      "gemma-observation-workshop-2025",
      "interpretability",
      "explainable-ml-2019",
      "ai-brain-science-2025",
      "llm-neuron-explanations-2023",
      "generative-model-interpretability-workshop",
      "explainable-ai-workshop",
      "word-embedding-2016",
      "mlds2017-tensorflow-word2vec",
      "elmo-bert-gpt-2019",
      "self-supervised",
      "self-supervised-ta-2020",
      "prompting-and-finetuning-2023",
      "pretrained-language-models-analysis-aacl2022",
      "pretrained-contrastive-learning-aacl2022",
      "parameter-efficient-finetuning-aacl2022",
      "few-shot-prompting-aacl2022",
      "plm-efficient-adaptation-ta-2022",
      "self-supervised-speech-image-2022",
      "llm-learning-journey-2025",
      "genai2024-hw8-safety-lab",
      "semi-supervised",
      "pseudo-labeling",
      "graph-label-propagation",
      "graph-neural-network-ta",
      "transfer-learning-2016",
      "domain-adaptation",
      "domain-adaptation-ta-2020",
      "ml2020-hw12-transfer",
      "domain-adaptation-workshop",
      "domain-adaptation-feature-report-2022",
      "domain-adaptation-feature-report-2023",
      "continual-learning-qa-2021",
      "continual-learning-regularization-2019",
      "continual-learning-mechanisms",
      "continual-learning-evaluation-2019",
      "continual-learning-expansion-2019",
      "continual-learning-workshop",
      "ml2020-hw14-lifelong",
      "lifelong-learning-ta-2020",
      "rotated-mnist-mas-workshop-2023",
      "meta-learning",
      "meta-learning-map-ta-2020",
      "meta-learning-methods-ta-2020",
      "maml-2019",
      "lstm-learned-optimizer-2019",
      "metric-meta-learning-2019",
      "train-test-rnn-meta-2019",
      "meta-learning-workshop",
      "ml2020-hw13-meta",
      "meta-learning-report-workshop-2023",
      "reinforcement-learning-2016",
      "policy-gradient-supplement-2018",
      "q-learning-2018",
      "reinforcement-basics",
      "pong-policy-gradient-hw2018",
      "actor-critic",
      "mlds2017-a3c",
      "mlds2017-imitation-bc-irl",
      "mlds2017-imitation-gail",
      "mlds2017-imitation-transfer-skills",
      "mlds2017-qlearning-ddpg",
      "a3c-ddpg-2018",
      "sparse-reward-shaping",
      "sparse-reward-curriculum-2018",
      "imitation-learning",
      "reinforcement-learning-workshop",
      "reinforcement-learning-report-2022",
      "reinforcement-learning-advanced-ta-2020",
      "gated-rnn-sequence-generation-2017",
      "mlds2017-fall-a2-caption",
      "recursive-network-2018",
      "seq2seq-2018",
      "homework2-presentations-2018",
      "seq2seq-hw8-2020",
      "attention-based-model-2018",
      "attention-basics",
      "transformer-2019",
      "transformer-variants-2020",
      "attention-applications",
      "transformer-generation",
      "training-transformer-workshop",
      "seq2seq-training-decoding",
      "asr-language-modeling-2020",
      "pointer-network-2017",
      "token-attribution-workshop-2024",
      "machine-translation-workshop",
      "question-answering-advanced-2020",
      "bert-question-answering-workshop",
      "speaker-identification-workshop",
      "dlhlp-course-guide-2020",
      "normalizing-flow",
      "gpt4o-speech-dialogue-2024",
      "eigenvalues",
      "diagonalization",
      "determinants",
      "advancedtips-qa-2017",
      "backpropagation-2017-fall",
      "word-representation-sequence-2017-fall",
      "fall2017-recursive-structure",
      "fall2017-rnn-language-modeling",
      "fall2017-gated-sequence-generation",
      "fall2017-deeprl-foundations",
      "critic-dqn-2017-fall",
      "policy-gradient-a3c-2017-fall",
      "ddpg-planning-2017-fall",
      "word-embeddings-2017-fall",
      "glove-word-evaluation-2017-fall",
      "convolution-spatial-transformer-2017-fall",
      "highway-grid-lstm-2017-fall",
      "pointer-memory-networks-2017-fall",
      "mlds2017-fall-htc-guest-report",
      "peihao-su-guest-report-2017-fall",
      "visual-question-answering-fall-2015",
      "speech-foundation-representations-2023",
      "speech-foundation-generation-2023",
      "unsupervised-speech-recognition-synthesis-2020",
      "meta-learning-low-resource-asr-2020",
      "worse-wer-better-bleu-2020",
      "asr-word-embedding-2020",
      "adversarial-spoofing-defense-2020",
      "interrupted-cascaded-pit-2020",
      "speech-foundation-whisper-usm-2023"
    ]
  },
  {
    "id": "linear-algebra",
    "title": "線性代數與降維",
    "lessonIds": [
      "linear-algebra-introduction-2016",
      "colab-linear-algebra-tutorial-2021",
      "linear-algebra-course-guide-2021",
      "vectors-matrices-products-2016",
      "span-linear-combinations-2016",
      "linear-independence-solutions-2016",
      "solving-linear-equations-2016",
      "rref-structure-2016",
      "linear-combination-systems-2021",
      "rank-and-solution-exercises-2021",
      "matrix-multiplication-2016",
      "matrix-products-exercises-2021",
      "alphatensor-matrix-multiplication-2022",
      "linear-combinations-span-exercises-2021",
      "linear-independence-proofs-2021",
      "matrix-inverse-2016",
      "invertibility-rank-exercises-2021",
      "matrix-rank-transpose-exercises-2021",
      "determinants-2016",
      "hill-cipher-homework-2021",
      "subspace-2016",
      "basis-dimension-2016",
      "cycle-detection-homework-2021",
      "matrix-associated-subspaces-2016",
      "subspace-image-preimage-exercises-2021",
      "basis-direct-sum-exercises-2021",
      "determinant-exercises-2021",
      "linear-algebra-midterm-review-2021",
      "coordinates-and-linear-maps-exercises-2021",
      "eigenvalue-polynomial-exercises-2021",
      "eigenbasis-diagonalization-exercises-2021",
      "orthogonal-complement-exercises-2021",
      "orthogonal-operators-positive-definite-exercises-2021",
      "coordinate-system-2016",
      "basis-machine-learning-2016",
      "machine-learning-first-lecture-2016",
      "linear-function-coordinate-2016",
      "rank-review-complement-2016",
      "eigenvalues-eigenvectors-2016",
      "characteristic-polynomial-2016",
      "diagonalization-2016",
      "linear-operator-diagonalization-2016",
      "orthogonality-2016",
      "orthogonal-projection-2016",
      "orthogonal-vectors-2016",
      "orthogonal-basis-2016",
      "cosine-transform-homework-2021",
      "orthogonal-symmetric-matrices-2016",
      "singular-value-decomposition-2016",
      "svd-image-compression-homework-2021",
      "pagerank-2016",
      "pagerank-homework-2021",
      "beyond-vectors-2016",
      "final-review-2016",
      "linear-algebra-chatgpt-exams-2022",
      "orthogonal-projection",
      "least-squares-workshop",
      "determinants",
      "eigenvalues",
      "diagonalization",
      "symmetric-quadratic-forms",
      "pca",
      "neighbor-embedding",
      "svd-low-rank",
      "matrix-factorization",
      "matrix-factorization-2017",
      "ai-brain-science-2025",
      "course-tools-workshop"
    ]
  },
  {
    "id": "generation",
    "title": "影像生成",
    "lessonIds": [
      "genai-generalist-2024",
      "cnn",
      "voice-conversion-workshop-2020",
      "voice-conversion-disentanglement-2020",
      "voice-conversion-cyclegan-stargan-2020",
      "autoencoder-2016",
      "autoencoder-anomaly",
      "anomaly-detection-decisions-2019",
      "anomaly-detection-workshop",
      "face-anomaly-latent-workshop-2023",
      "chatgpt-midjourney-text-adventure-2023",
      "image-generation-model-families-2023",
      "vae",
      "vae-loss-and-sampling-workshop-2022",
      "gan",
      "gan-foundations-2017",
      "improved-gan-2017",
      "gan-energy-based-2017",
      "gan-ensemble-2017",
      "gan-video-generation-2017",
      "gan-structured-learning-2017-fall",
      "mlds2017-hw3-anime",
      "mlds2017-fall-a4-comics",
      "seqgan-chatbot-2017",
      "seqgan-unsupervised-2017-fall",
      "mlds2017-hw4-chatbot",
      "gan-quick-review-2019",
      "anime-face-translation-2017",
      "gan-evaluation-2017",
      "gan-attention-scaling-ta-2020",
      "gan-single-image-semantic-ta-2020",
      "gan-illustration-reuse-ta-2020",
      "gan-f-divergence-2018",
      "gan-wasserstein",
      "gan-stacking-ensemble-2018",
      "gan-representation-learning-2018",
      "gan-evaluation-conditional",
      "gan-cycle-consistency",
      "gan-unsupervised-conditional-2018",
      "gan-evaluation-2018",
      "gan-workshop",
      "ml2020-hw11-gan",
      "normalizing-flow",
      "generation-strategies-2024",
      "non-autoregressive-generation-2020",
      "ai-generated-media-workshop-2024",
      "image-video-generation-2024",
      "generative-world-models-2024",
      "vision-language-understanding-2024",
      "visual-tokenization",
      "autoregressive-image-generation",
      "training-transformer-workshop",
      "diffusion-basics",
      "diffusion-objective",
      "diffusion-posterior",
      "diffusion-sampling",
      "diffusion-live-questions-2023",
      "video-diffusion-temporal-2024",
      "diffusion-image-generation-workshop",
      "generation-control",
      "diffusion-customization-workshop",
      "face-personalization-workshop-2024",
      "diffusion-six-objects-workshop-2025",
      "flow-matching",
      "flow-matching-workshop",
      "continuous-token-generation",
      "anomaly-detection-ta-2020",
      "domain-adaptation-applications-ta-2020",
      "rbm-inference-learning-2015",
      "deep-belief-pretraining-2015"
    ]
  },
  {
    "id": "speech",
    "title": "語音與語言",
    "lessonIds": [
      "dlhlp-course-guide-2020",
      "asr-overview-2020",
      "phoneme-classification-workshop",
      "rnn",
      "sequence-labeling-2016",
      "gated-rnn-sequence-generation-2017",
      "mlds2017-fall-a2-caption",
      "recursive-network-2018",
      "seq2seq-2018",
      "seq2seq-hw8-2020",
      "attention-basics",
      "attention-applications",
      "transformer-generation",
      "seq2seq-training-decoding",
      "asr-listen-attend-spell-2020",
      "seq2seq-rnn-attention-2017",
      "asr-ctc-transducers-2020",
      "hmm-foundations-ocw2016",
      "hmm-estimation-ocw2016",
      "asr-hmm-2020",
      "asr-alignment-2020",
      "asr-rnnt-training-2020",
      "asr-language-modeling-2020",
      "ngram-smoothing-ocw2016",
      "end-to-end-asr-workshop-2020",
      "speech-separation-2020",
      "speech-separation-workshop-2020",
      "tts-tacotron-2020",
      "tts-beyond-tacotron-2020",
      "pointer-network-2017",
      "machine-translation-workshop",
      "puyuma-low-resource-translation-2025",
      "nlp-tasks-2020",
      "word-embedding-2016",
      "elmo-bert-gpt-2019",
      "bert-introduction-finetuning-2020",
      "bert-family-2020",
      "self-supervised-ta-2020",
      "bert-workshop-2020",
      "advancedtips-qa-2017",
      "question-answering-foundations-2020",
      "question-answering-advanced-2020",
      "dialogue-state-tracking-2020",
      "controllable-chatbot-2020",
      "bert-question-answering-workshop",
      "bert-pretrained-model-comparison-workshop-2022",
      "bert-three-stories-2022",
      "gpt3-in-context-learning-supplement-2020",
      "speaker-identification-workshop",
      "speaker-verification-2020",
      "coreference-resolution-2020",
      "multilingual-bert-2020",
      "constituency-parsing-2020",
      "unsupervised-parsing-2019",
      "dependency-parsing-2020",
      "text-style-transfer-2020",
      "text-style-transfer-workshop-2020",
      "audio-bert-pretraining-2020",
      "audio-bert-models-2020",
      "meta-learning-speech-2021",
      "speech-model-evolution",
      "lecture-summary-workshop-2024",
      "self-supervised-speech-image-2022",
      "speech-representation",
      "speech-generation",
      "gpt4o-speech-dialogue-2024",
      "speech-generation-workshop",
      "spoken-language-model-workshop",
      "more-autoencoder-2019",
      "voice-conversion-disentanglement-2020",
      "voice-conversion-cyclegan-stargan-2020",
      "voice-conversion-workshop-2020",
      "statistical-voice-conversion-2019",
      "gan-quick-review-2019",
      "mlds2017-fall-a1-phoneme",
      "word-representation-sequence-2017-fall",
      "fall2017-recursive-structure",
      "fall2017-rnn-language-modeling",
      "fall2017-gated-sequence-generation",
      "word-embeddings-2017-fall",
      "glove-word-evaluation-2017-fall",
      "pointer-memory-networks-2017-fall",
      "mlds2017-fall-htc-guest-report",
      "peihao-su-guest-report-2017-fall",
      "recurrent-neural-networks-memory-fall-2015",
      "training-recurrent-neural-networks-fall-2015",
      "mlds2015-fall-hw2-rnn-speech",
      "mlds2015-fall-hw3-structured-acoustic-model",
      "voicecraft-speech-editing-2024",
      "meta-hokkien-speech-translation-2022",
      "superb-speech-benchmark-2021",
      "vqvc-plus-voice-conversion-2020",
      "wg-wavenet-vocoder-2020",
      "semanticodec-audio-tokens-2024",
      "neural-speech-codecs-2024",
      "universal-audio-foundation-2024",
      "moshi-audio-language-models-2024"
    ]
  }
];

  const routeGuides = {
    'research-engineering': {title: '研究與工程實戰', prerequisite: 'foundations', steps: [
      ['定義問題與資料', ['research-problem-contract', 'research-split-stress-tests']],
      ['比較與探索', ['research-uncertainty-and-selection', 'agent-research', 'research-path-dependence']],
      ['訓練與部署', ['research-numerical-stability', 'research-roofline-and-serving']],
      ['決策與驗收', ['research-calibration-and-routing', 'research-capstone']]
    ]},
    foundations: {title: '機器學習基礎', prerequisite: '', steps: [
      ['把問題交給模型', ['ml-problem', 'neural-network-modeling']],
      ['診斷損失與更新參數', ['training-diagnosis', 'gradient-optimization', 'backpropagation', 'adaptive-optimizers']],
      ['判斷模型的泛化', ['generalization-validation', 'regularization-dropout']],
      ['接到程式與架構', ['pytorch-training-loop', 'cnn', 'attention-basics']]
    ]},
    'linear-algebra': {title: '線性代數', prerequisite: '', steps: [
      ['向量、方程與空間', ['vectors-matrices-products-2016', 'span-linear-combinations-2016', 'solving-linear-equations-2016', 'basis-dimension-2016']],
      ['投影與更換座標', ['matrix-inverse-2016', 'orthogonal-projection', 'eigenvalues', 'diagonalization']],
      ['降維與低秩近似', ['pca', 'svd-low-rank']]
    ]},
    'local-llm': {title: '語言模型與推論', prerequisite: 'foundations', steps: [
      ['文字怎麼變成能力', ['genai-principles-2025', 'llm-pretraining-2024', 'llm-instruction-tuning-2024']],
      ['走一遍 Transformer', ['attention-basics', 'position-encoding', 'transformer-generation']],
      ['把推論跑得更快', ['kv-cache', 'flash-attention', 'long-context', 'linear-attention-mamba']],
      ['推理與成本', ['reasoning-scaling', 'compression']]
    ]},
    'train-small-model': {title: '模型訓練與微調', prerequisite: 'foundations', steps: [
      ['診斷、切分與訓練迴圈', ['training-diagnosis', 'generalization-validation', 'pytorch-training-loop', 'adaptive-optimizers', 'normalization']],
      ['控制泛化與資料', ['regularization-dropout', 'training-transformer-workshop']],
      ['微調與部署', ['pretrain-alignment', 'finetuning-workshop', 'finetuning-forgetting', 'compression', 'multi-gpu-training']]
    ]},
    'coding-agent': {title: 'Agent、RAG 與評估', prerequisite: 'local-llm', steps: [
      ['從回答到採取行動', ['agent-tool-loop', 'agent-principles-2024']],
      ['整理上下文與記憶', ['context-selection', 'rag-workshop', 'context-memory']],
      ['把迴圈接成系統', ['agent-runtime', 'harness-feedback', 'agent-planning-2025']],
      ['驗證與修正結果', ['evaluation-agent', 'self-correction', 'llm-evaluation-pitfalls-2025']]
    ]},
    generation: {title: '影像生成', prerequisite: 'foundations', steps: [
      ['影像與潛在空間', ['cnn', 'autoencoder-2016', 'vae']],
      ['兩種生成方式', ['gan', 'gan-wasserstein', 'diffusion-basics', 'diffusion-objective']],
      ['抽樣與控制', ['diffusion-posterior', 'diffusion-sampling', 'flow-matching', 'diffusion-image-generation-workshop']]
    ]},
    speech: {title: '語音與語言', prerequisite: 'foundations', steps: [
      ['表示聲音與序列', ['asr-overview-2020', 'rnn', 'seq2seq-rnn-attention-2017']],
      ['從聲音辨識文字', ['hmm-foundations-ocw2016', 'asr-hmm-2020', 'asr-listen-attend-spell-2020', 'asr-ctc-transducers-2020']],
      ['學聲音，再生成聲音', ['speech-representation', 'speech-model-evolution', 'speech-generation', 'speech-generation-workshop']]
    ]},
    reinforcement: {title: '強化學習', prerequisite: 'foundations', steps: [
      ['回報與策略', ['reinforcement-basics', 'policy-gradient-supplement-2018']],
      ['價值與動作', ['q-learning-dqn-2018', 'q-learning-continuous-actions-2018', 'actor-critic']],
      ['把策略練起來', ['reinforcement-learning-workshop', 'imitation-learning', 'sparse-reward-shaping']]
    ]},
    circuits: {title: '電路學', prerequisite: '', steps: [
      ['基本定律與重疊原理', ['circuit-variables-laws-2014', 'circuit-node-analysis-2014', 'circuit-mesh-analysis-2014', 'circuit-superposition-2014']],
      ['受控源與回授', ['circuit-controlled-sources-2014', 'circuit-controlled-analysis-2014']],
      ['把網路換成好算的形式', ['circuit-equivalence-2014', 'circuit-thevenin-norton-2014']]
    ]}
  };
  for (const id of ['reinforcement', 'circuits']) {
    const candidates = id === 'circuits' ? ready.filter(lesson => lesson.topic === '電路學') : ready.filter(lesson => /reinforcement|policy-gradient|q-learning|actor-critic|imitation|sparse-reward|deeprl/.test(lesson.id));
    routeDefs.push({id, title: routeGuides[id].title, lessonIds: candidates.map(lesson => lesson.id)});
  }
  routeDefs.push({id: 'research-engineering', title: routeGuides['research-engineering'].title, lessonIds: [
    'generalization-validation', 'training-diagnosis', 'pytorch-training-loop', 'adaptive-optimizers',
    'normalization', 'domain-adaptation', 'multi-gpu-training', 'kv-cache', 'flash-attention',
    'compression', 'evaluation-agent', 'llm-evaluation-pitfalls-2025', 'harness-feedback', 'rag-workshop'
  ]});
  for (const definition of routeDefs) {
    const guide = routeGuides[definition.id];
    if (!guide) continue;
    definition.title = guide.title;
    definition.lessonIds = [...new Set([...guide.steps.flatMap(step => step[1]), ...definition.lessonIds])].filter(id => byId.has(id));
  }
  const mathLessonIds = new Set(routeDefs.find(route => route.id === 'linear-algebra')?.lessonIds || []);
  const subjectDescriptions = {
    '基礎與訓練': '回歸、分類、神經網路與模型診斷',
    '推論與架構': 'Attention、Transformer、快取與推理',
    '模型訓練與調整': '微調、遷移、壓縮與持續學習',
    'Agent與強化學習': '工具、記憶、規劃、回報與評估',
    '影像生成': 'Autoencoder、GAN、Diffusion 與 Flow',
    '語音與語言': '辨識、合成、文字理解與序列模型',
    '進階專題': '理論、圖模型、結構化學習與研究專題',
    '線性代數': '向量、矩陣、特徵值、投影與降維',
    '電路學': '基本定律、節點、網目與等效電路',
    '作業與實作': '程式工具、歷年作業與專題'
  };
  function subjectOf(lesson) {
    const topic = lesson.topic || '';
    if (topic === '電路學') return '電路學';
    if (mathLessonIds.has(lesson.id) || topic === '數學') return '線性代數';
    if (/語音|語言|序列|文字生成/.test(topic)) return '語音與語言';
    if (/Agent|強化/.test(topic)) return 'Agent與強化學習';
    if (/影像生成|生成模型|生成式模型|電腦視覺/.test(topic)) return '影像生成';
    if (/模型訓練|最佳化與泛化/.test(topic)) return '模型訓練與調整';
    if (/推論與架構/.test(topic)) return '推論與架構';
    if (/深入專題|圖模型|結構化|理論|量子/.test(topic)) return '進階專題';
    if (/作業|專題實作|實作工具|Python/.test(topic)) return '作業與實作';
    return '基礎與訓練';
  }
  const subjectLessons = topic => ready.filter(lesson => subjectOf(lesson) === topic);
  const coreLessons = id => (routeGuides[id]?.steps || []).flatMap(step => step[1]).map(id => byId.get(id)).filter(lesson => lesson?.status === 'ready');

  function routeUnitProgress(core) {
    return core.reduce((progress, lesson) => {
      const total = lesson.unitCount || engine.unitsFor(lesson).length;
      const done = state.completed[lesson.id] ? total : Object.keys(state.units[lesson.id] || {})
        .filter(unitId => engine.unitDone(state,lesson.id,unitId)).length;
      return {done: progress.done + done, total: progress.total + total};
    }, {done: 0, total: 0});
  }
  function routeCard(id) {
    const definition = routeDefs.find(item => item.id === id), core = coreLessons(id);
    const done = core.filter(lesson => state.completed[lesson.id]).length, units = routeUnitProgress(core);
    return window.LectureGallery.card({id:core[0]?.id,title:definition.title,href:href('route',id),
      summary:routeGuides[id].steps.map(step=>step[0]).join(' → '),heading:3,
      meta:[`${core.length} 篇核心 · 已讀 ${done} 篇`,`已讀 ${units.done}/${units.total} 單元`],
      progress:{value:units.done,max:units.total||1,label:definition.title+'單元閱讀進度'}});
  }
  function subjectCards(level = 2) {
    return window.LectureGallery.list(topics.filter(topic=>subjectLessons(topic).length).map(topic=>{
      const items=subjectLessons(topic);
      const representative={'推論與架構':'attention-basics','模型訓練與調整':'adaptive-optimizers','影像生成':'diffusion','線性代數':'pca'}[topic];
      return {id:byId.has(representative)?representative:items[0].id,title:topic,summary:subjectDescriptions[topic],href:href('topic',topic),heading:level,meta:[`${items.length} 篇講義`]};
    }),{label:'依主題探索',className:'subject-gallery'});
  }
  function lessonCard(lesson, routeId='', options={}) {
    return window.LectureGallery.card({id:lesson.id,title:lesson.title,summary:lesson.summary,href:lessonHref(lesson.id,routeId),
      meta:[subjectOf(lesson),lesson.level,lesson.minutes?`約 ${lesson.minutes} 分鐘`:''].filter(Boolean),
      badge:state.completed[lesson.id]?'已讀完':'',...options});
  }
  function discoveryCards(routeId) {
    const records = window.ReasoningLab.exportState().records;
    const cases = window.REASONING_CASES.map(item => ({item, passed:window.ReasoningLab.completion(item,records[item.id])}));
    const unfinished = cases.filter(({item,passed}) => passed < item.stages.length);
    const completed = cases.filter(({item,passed}) => passed === item.stages.length);
    const dayIndex = Math.floor(Date.now()/86400000);
    const selected = [unfinished,completed].flatMap(group => Array.from({length:group.length},(_,index) => group[(dayIndex+index)%group.length])).slice(0,3);
    return window.LectureGallery.list(selected.map(({item,passed}) => ({id:item.lessonId,title:item.title,summary:item.teaser,
      href:'#/reasoning?case='+encodeURIComponent(item.id),heading:3,
      meta:[item.route,`${item.minutes} 分鐘`,`${passed}/${item.stages.length} 情境通過`]})),{label:'今日探索'});
  }
  function galleryImage(id, href, title) {
    const cover=window.LectureGallery.cover(id);
    return `<a class="gallery-cover" href="${esc(href)}" tabindex="-1" aria-hidden="true"><img src="${esc(cover.src)}" alt="" loading="lazy" decoding="async" width="640" height="360"></a>`;
  }
  function exportLearningState() {
    return {...engine.exportState(state),reasoning:window.ReasoningLab?.exportState()};
  }
  function importLearningState(payload) {
    const result=engine.importState(state,payload);
    const data=typeof payload==='string'?JSON.parse(payload):payload;
    if(data.reasoning&&window.ReasoningLab)window.ReasoningLab.importState(data.reasoning);
    return result;
  }
  const main = document.getElementById('main');
  const searchInput = document.getElementById('global-search');
  const storageKey = 'hylee-study-notes-v1';
  const editorId = crypto.randomUUID();
  let state;
  try { state = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch { state = {}; }
  state = engine.normalize(state);
  let lastSerialized = JSON.stringify(state);
  let lastPersisted = JSON.parse(lastSerialized);
  let versionsNeedSave = false;
  let currentUnitId = '';
  let isReading = false;
  let renderRevision = 0;
  let homeRevision = 0;
  let noteSelection = null;
  let currentLesson = null;
  let currentRouteId = '';
  let currentReaderUrl = '';
  let observer = null;
  let scrollTimer = null;
  let noteTimer = null;
  let searchTimer = null;
  let filterTimer = null;
  let storageErrorShown = false;
  const icons = {
    home: '<path d="m3 10 9-7 9 7"/><path d="M5 9v12h5v-7h4v7h5V9"/>',
    book: '<path d="M12 5v15M3 4c4-1 7-1 9 1 2-2 5-2 9-1v15c-4-1-7-1-9 1-2-2-5-2-9-1z"/>',
    link: '<path d="m10 13 4-4"/><path d="M8 15 6 17a4 4 0 0 1-6-6l4-4a4 4 0 0 1 6 0" transform="translate(3 -1)"/><path d="M14 9 16 7a4 4 0 0 1 6 6l-4 4a4 4 0 0 1-6 0" transform="translate(-3 -1)"/>',
    note: '<path d="M12 4H4v16h16v-8"/><path d="m12 12 8-8-3-3-8 8-1 4z"/>',
    search: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
    menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
    close: '<path d="m6 6 12 12M18 6 6 18"/>',
    left: '<path d="m15 5-7 7 7 7"/>',
    right: '<path d="m9 5 7 7-7 7"/>',
    external: '<path d="M14 3h7v7M10 14 21 3"/><path d="M10 3H3v18h18v-7"/>',
    check: '<path d="m5 12 4 4L19 6"/>',
  };
  const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${icons[name] || icons.book}</svg>`;
  const esc = value => String(value ?? '').replace(/[&<>"']/g, character => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character]));
  const format = value => Number(value).toLocaleString('zh-TW');
  const href = (kind, id) => `#/${kind}/${encodeURIComponent(id)}`;
  function routeLessons(routeId) {
    const definition = routeDefs.find(item => item.id === routeId);
    return (definition?.lessonIds || []).map(id => byId.get(id)).filter(lesson => lesson?.status === 'ready');
  }
  function lessonHref(id, routeId = '', sectionId = '') {
    const definition = routeDefs.find(item => item.id === routeId && (item.lessonIds.includes(id) || engine.prerequisiteOrder(lessons,item.lessonIds).ids.includes(id)) && byId.get(id)?.status === 'ready');
    const parameters = new URLSearchParams();
    if (definition) parameters.set('route', definition.id);
    if (sectionId) parameters.set('section', sectionId);
    const query = parameters.toString();
    return href('lesson', id) + (query ? '?' + query : '');
  }
  const external = (url, label, extra = '') => `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer" ${extra}>${esc(label)}${icon('external')}</a>`;
  const stripHtml = text => {
    const element = document.createElement('div');
    element.innerHTML = String(text || '');
    return element.textContent || '';
  };
  const getYear = source => Number(source.year || ((source.title || '').match(/20[0-9]{2}/) || [])[0] || 0);
  const courseById = new Map((catalog.courses || []).map(course => [course.id, course]));
  const sourceCourses = source => {
    const values = source.courses || source.course_ids || [];
    return values.map(value => typeof value === 'string' ? courseById.get(value) : value).filter(Boolean);
  };
  const unique = values => [...new Set(values)];
  function mergeExternal(raw) {
    let incoming;
    try { incoming = engine.normalize(JSON.parse(raw || '{}')); } catch { return; }
    const snapshot=JSON.parse(JSON.stringify(incoming));
    for (const [field, stamps] of [['notes', 'noteUpdated'], ['sectionNotes', 'sectionNoteUpdated']]) {
      const versions=field==='notes'?'noteVersions':'sectionNoteVersions';
      for (const [key, value] of Object.entries(incoming[field])) {
        if(engine.compareVersions(incoming[versions][key],lastPersisted[versions]?.[key])===0 && value===lastPersisted[field]?.[key] && (incoming[stamps][key]||'')===(lastPersisted[stamps]?.[key]||'')) {
          delete incoming[field][key]; delete incoming[stamps][key]; continue;
        }
        if (state[field][key] === lastPersisted[field]?.[key] && !(Object.keys(state[versions][key]||{}).length&&Object.keys(incoming[versions][key]||{}).length)) {
          state[field][key] = value;
          state[stamps][key] = incoming[stamps][key] || '';
        }
      }
    }
    const previousAttempts = state.attempts;
    const result = engine.mergeState(state, incoming);
    state = result.state;
    versionsNeedSave = [['notes','noteVersions'],['sectionNotes','sectionNoteVersions']].some(([field,versions])=>Object.keys(state[field]).some(key=>state[field][key]===snapshot[field][key]&&engine.compareVersions(state[versions][key],snapshot[versions][key])===1));
    lastSerialized = raw;
    lastPersisted = snapshot;
    syncQuizUI(previousAttempts);
    return result.conflicts.length;
  }
  function saveState() {
    try {
      const stored = localStorage.getItem(storageKey);
      if (stored && stored !== lastSerialized) mergeExternal(stored);
      lastSerialized = JSON.stringify(state);
      localStorage.setItem(storageKey, lastSerialized);
      lastPersisted = JSON.parse(lastSerialized);
      versionsNeedSave = false;
      storageErrorShown = false;
      document.dispatchEvent(new CustomEvent('hylee:study-change', {detail: {lessonId: state.lastLesson, version: 2}}));
      return true;
    } catch {
      if (!storageErrorShown) { toast('儲存空間不足。請從「我的筆記」匯出這次的紀錄。'); storageErrorShown = true; }
      return false;
    }
  }
  function toast(text) {
    const element = document.getElementById('toast');
    element.textContent = text;
    element.classList.add('show');
    window.clearTimeout(element.hideTimer);
    element.hideTimer = window.setTimeout(() => element.classList.remove('show'), 2300);
  }
  function flushReading() {
    if (currentLesson && isReading) {
      const positionKey = currentLesson.id + (currentUnitId ? '::' + currentUnitId : '');
      state.positions[positionKey] = Math.max(0, Math.round(window.scrollY));
      if (location.hash === currentReaderUrl) {
        history.replaceState({...history.state, readerPosition: {url:currentReaderUrl, key:positionKey, y:state.positions[positionKey]}}, '');
      }
      state.positionUpdated = state.positionUpdated || {};
      state.positionUpdated[positionKey] = new Date().toISOString();
      state.lastUnit = currentUnitId;
      state.lastReadingAt = new Date().toISOString();
      state.lastLesson = currentLesson.id;
      saveState();
    }
  }
  function setBreadcrumbs(items) {
    document.getElementById('breadcrumbs').innerHTML = `<ol>${items.map((item, index) => `<li><a href="${esc(item.url || location.hash || '#/')}"${index === items.length - 1 ? ' aria-current="page"' : ''}>${esc(item.title)}</a></li>`).join('')}</ol>`;
  }
  function syncSidebar() {
    const narrow = window.matchMedia('(max-width: 900px)').matches;
    const open = narrow ? document.body.classList.contains('sidebar-open') : !document.body.classList.contains('sidebar-collapsed');
    document.getElementById('sidebar').inert = !open;
    document.getElementById('open-sidebar').setAttribute('aria-expanded', String(open));
    document.querySelector('.workspace').inert = narrow && open;
  }
  function closeSidebar() {
    document.body.classList.remove('sidebar-open');
    if (window.innerWidth > 900) document.body.classList.add('sidebar-collapsed');
    syncSidebar();
    document.getElementById('open-sidebar').focus();
  }
  function openSidebar() {
    document.body.classList.remove('sidebar-collapsed');
    document.body.classList.add('sidebar-open');
    syncSidebar();
    document.getElementById('close-sidebar').focus();
  }
  function renderNavigation(active = 'home') {
    const links = [{id: 'home', name: '首頁', url: '#/', icon: 'home'}, {id: 'map', name: '學習地圖', url: '#/map', icon: 'link'}, {id: 'topics', name: '全部講義', url: '#/topics', icon: 'book'}, {id: 'courses', name: '歷年課程', url: '#/courses', icon: 'book'}, {id:'reasoning',name:'推理實驗',url:'#/reasoning',icon:'link'}, {id: 'review', name: '練習與複習', url: '#/review', icon: 'check'}, {id: 'notes', name: '我的筆記', url: '#/notes', icon: 'note'}];
    document.getElementById('primary-nav').innerHTML = `<ul>${links.map(item => `<li><a href="${item.url}" class="${active === item.id ? 'active' : ''}"${active === item.id ? ' aria-current="page"' : ''}>${icon(item.icon)}${item.name}</a></li>`).join('')}</ul>`;
    const currentTopic = currentLesson ? subjectOf(currentLesson) : '';
    document.getElementById('sidebar-topics').innerHTML = `<p class="sidebar-label">主題</p><ul class="sidebar-subjects">${topics.filter(topic => subjectLessons(topic).length).map(topic => `<li><a href="${href('topic', topic)}"${currentTopic === topic ? ' class="active"' : ''}><span>${esc(topic)}</span><span class="sidebar-count">${subjectLessons(topic).length}</span></a></li>`).join('')}</ul><div class="sidebar-secondary"><a href="#/challenges">實作挑戰</a><a href="#/sources">原始素材</a><a href="#/progress">製作進度</a></div>`;
  }

function listLessons(items, routeId = '') {
    if(!items.length)return '<p class="empty-state">這個主題的講義正在整理。</p>';
    return window.LectureGallery.list(items.map(lesson=>lessonCard(lesson,routeId)),{label:'講義圖庫'});
  }
  const unitHref = (id, unitId, routeId = '', sectionId = '') => { const base=lessonHref(id,routeId,sectionId);return base+(base.includes('?')?'&':'?')+'unit='+encodeURIComponent(unitId||''); };
  function practiceHref(lessonId, index, view = 'due', context = {}) {
    const parameters = new URLSearchParams({exercise: String(index), view});
    if (context.routeId) parameters.set('route', context.routeId);
    if (context.unitId) parameters.set('unit', context.unitId);
    return href('practice', lessonId) + '?' + parameters;
  }
  const displayDate = value => value ? new Date(value).toLocaleString('zh-TW', {month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit'}) : '';
  const taskHref = (task, routeId) => task.kind === 'review' ? practiceHref(task.lessonId, task.exerciseIndex) : unitHref(task.lessonId, task.unitId, routeId);
  async function renderHome() {
    renderNavigation('home'); setBreadcrumbs([{title: '今日學習'}]);
    const revision = renderRevision, home = ++homeRevision;
    const routeId = routeGuides[state.preferences.route] ? state.preferences.route : 'foundations';
    const minutes = Number(state.preferences.minutes) || 30;
    const routeIds = coreLessons(routeId).map(lesson => lesson.id);
    let plan = engine.dailyPlan(state, lessons, routeIds, {minutes});
    let missing = plan.tasks.filter(task => task.kind === 'study' && !task.unitId && !byId.get(task.lessonId)?.sections);
    while (missing.length) {
      main.innerHTML = '<div class="page"><h1>今日學習</h1><p role="status">準備今天的單元…</p></div>';
      try { await Promise.all(missing.map(task => ensureLesson(task.lessonId))); }
      catch { if (revision === renderRevision) main.innerHTML = '<div class="page"><h1>單元載入失敗</h1><button data-retry>重新載入</button></div>'; return; }
      if (revision !== renderRevision || home !== homeRevision) return;
      plan = engine.dailyPlan(state, lessons, routeIds, {minutes});
      missing = plan.tasks.filter(task => task.kind === 'study' && !task.unitId && !byId.get(task.lessonId)?.sections);
    }
    const last = byId.get(state.lastLesson);
    const records = Object.values(state.attempts);
    const weak = records.filter(record => !record.correct).length;
    const mastered = records.filter(record => record.correct && record.streak >= 2).length;
    const first = plan.tasks[0];
    main.innerHTML = `<div class="page discovery-page today-page"><header class="today-header"><h1>今日學習</h1><a href="#/review">${plan.dueCount ? `${plan.dueCount} 題待複習` : '練習與複習'} ${icon('right')}</a></header><div class="plan-controls"><label class="sr-only" for="plan-route">學習路線</label><select id="plan-route">${Object.keys(routeGuides).map(id => `<option value="${id}"${routeId === id ? ' selected' : ''}>${esc(routeGuides[id].title)}</option>`).join('')}</select><div class="time-choices" role="group" aria-label="今天可用時間">${[15,30,60].map(value => `<button data-budget="${value}" aria-pressed="${minutes === value}">${value} 分</button>`).join('')}</div><a class="quiet-link" href="${href('route', routeId)}">路線全覽</a></div><section class="daily-plan" aria-label="今天的計畫"><div class="daily-heading"><h2>${first ? `今天約 ${plan.minutes} 分鐘` : '核心單元已讀完'}</h2>${first ? `<a class="button-link button-primary" href="${taskHref(first, routeId)}">開始${first.kind === 'review' ? '複習' : '學習'} ${icon('right')}</a>` : `<a class="button-link button-primary" href="#/challenges?route=${routeId}">開始實作挑戰 ${icon('right')}</a>`}</div>${window.LectureGallery.list(plan.tasks.map((task,index)=>({id:task.lessonId,title:task.title,href:taskHref(task,routeId),heading:3,summary:byId.get(task.lessonId)?.title||'',badge:task.kind==='review'?'回想練習':routeIds.includes(task.lessonId)?'新單元':'先備單元',meta:[task.partial?`先讀 ${task.minutes} 分鐘 · 共 ${task.fullMinutes} 分鐘`:`${task.minutes} 分鐘`]})),{label:'今天的學習計畫',className:'daily-gallery'+(plan.tasks.length>1?' daily-gallery--compact':'')})}</section><div class="learning-summary"><span><strong>${routeUnitProgress(ready).done}</strong> 單元讀完 · <strong>${Object.values(state.completed).filter(Boolean).length}</strong> 篇完整</span><a href="#/review?view=all"><strong>${records.length}</strong> 題已答</a><a href="#/review?view=weak"><strong>${weak}</strong> 題待加強</a><span><strong>${mastered}</strong> 題跨日答對</span></div>${last ? `<div class="continue-row">${window.LectureGallery.list([lessonCard(last,state.lastRoute,{href:state.lastUnit ? unitHref(last.id,state.lastUnit,state.lastRoute) : lessonHref(last.id,state.lastRoute),heading:2,badge:'上次閱讀',summary:'',meta:[state.completed[last.id] || (state.lastUnit && engine.unitDone(state,last.id,state.lastUnit)) ? '回看' : '接著讀']})],{label:'上次閱讀',className:'continue-gallery gallery-grid--compact'})}</div>` : ''}<section class="discovery-picks"><div class="section-topline"><h2>今天想弄懂哪一件事？</h2><a href="#/reasoning?route=${encodeURIComponent(routeId)}">推理實驗 ${icon('right')}</a></div>${discoveryCards(routeId)}</section><section><div class="section-topline"><h2>依主題閱讀</h2><a href="#/topic/all">全部講義 ${icon('right')}</a></div>${subjectCards(3)}</section></div>`;
    document.getElementById('plan-route').addEventListener('change', event => {
      engine.setPreferences(state,{route:event.target.value,minutes:state.preferences.minutes}); saveState(); renderHome();
    });
  }
  function renderMap() {
    renderNavigation('map'); setBreadcrumbs([{title: '學習地圖'}]);
    document.title = '學習地圖｜李宏毅・學習講義';
    main.innerHTML = `<div class="page discovery-page"><header class="discovery-header"><h1>學習地圖</h1><p>每條路線先列核心課，延伸內容收在路線下方。</p></header><section class="map-stage"><div class="map-stage-heading"><span>01</span><h2>打好基礎</h2></div><ul class="gallery-grid route-gallery" role="list">${['foundations', 'linear-algebra'].map(routeCard).join('')}</ul></section><section class="map-stage"><div class="map-stage-heading"><span>02</span><h2>選擇模型方向</h2></div><ul class="gallery-grid route-gallery" role="list">${['local-llm', 'train-small-model', 'generation', 'speech'].map(routeCard).join('')}</ul></section><section class="map-stage"><div class="map-stage-heading"><span>03</span><h2>把模型接到任務</h2></div><ul class="gallery-grid route-gallery" role="list">${['coding-agent', 'reinforcement', 'research-engineering'].map(routeCard).join('')}</ul></section><section class="map-stage"><div class="map-stage-heading"><h2>獨立課程</h2></div><ul class="gallery-grid route-gallery" role="list">${routeCard('circuits')}</ul></section></div>`;
  }
  function renderTopics(topic = '', parameters = new URLSearchParams()) {
    renderNavigation('topics');
    if (!topic) {
      setBreadcrumbs([{title: '全部講義'}]);
      document.title = '全部講義｜李宏毅・學習講義';
      main.innerHTML = `<div class="page discovery-page"><header class="discovery-header"><h1>全部講義</h1><p>${format(ready.length)} 篇，依內容整理為 ${topics.filter(topic => subjectLessons(topic).length).length} 個主題。</p></header>${subjectCards()}<a class="button-link all-lessons-link" href="#/topic/all">瀏覽全部講義 ${icon('right')}</a></div>`;
      return;
    }
    const title = topic === 'all' ? '全部講義' : topic;
    setBreadcrumbs([{title: '全部講義', url: '#/topics'}, {title}]);
    document.title = `${title}｜李宏毅・學習講義`;
    const items = topic === 'all' ? ready : topics.includes(topic) ? subjectLessons(topic) : ready.filter(lesson => lesson.topic === topic);
    const selected = parameters.get('read') || '';
    main.innerHTML = `<div class="page"><header class="discovery-header"><h1>${esc(title)}</h1>${subjectDescriptions[topic] ? `<p>${esc(subjectDescriptions[topic])}</p>` : ''}</header><form class="filter-bar lesson-filters" id="lesson-filter-form"><div><label for="lesson-query">搜尋此目錄</label><input id="lesson-query" type="search" value="${esc(parameters.get('q') || '')}" placeholder="課名或概念"></div><div><label for="lesson-read">閱讀狀態</label><select id="lesson-read"><option value="">全部</option><option value="unread">未讀</option><option value="read">已讀完</option></select></div></form><p class="result-count" id="lesson-count" role="status"></p><div id="lesson-results"></div></div>`;
    const query = document.getElementById('lesson-query');
    const read = document.getElementById('lesson-read');
    read.value = selected;
    const filterRevision = renderRevision;
    const update = () => {
      if (filterRevision !== renderRevision || !query.isConnected) return;
      const queryText = query.value.trim();
      const matches = queryText ? new Map(window.LectureSearch.preview(queryText, {limit: lessons.length}).map((result, index) => [result.lessonId, index])) : null;
      const filtered = items.filter(lesson => (!matches || matches.has(lesson.id)) && (!read.value || Boolean(state.completed[lesson.id]) === (read.value === 'read')));
      if (matches) filtered.sort((a, b) => matches.get(a.id) - matches.get(b.id));
      document.getElementById('lesson-count').textContent = `${filtered.length} 篇講義`;
      document.getElementById('lesson-results').innerHTML = filtered.length ? listLessons(filtered) : '<p class="empty-state">這個條件下沒有講義。</p>';
      const params = new URLSearchParams();
      if (query.value) params.set('q', query.value);
      if (read.value) params.set('read', read.value);
      history.replaceState(null, '', href('topic', topic) + (params.size ? '?' + params.toString() : ''));
    };
    query.addEventListener('input', () => { clearTimeout(filterTimer); filterTimer = setTimeout(update, 150); });
    read.addEventListener('change', update);
    document.getElementById('lesson-filter-form').addEventListener('submit', event => { event.preventDefault(); clearTimeout(filterTimer); update(); });
    update();
  }
  function renderRoutePage(id) {
    const definition = routeDefs.find(item => item.id === id);
    const guide = routeGuides[id];
    if (!definition || !guide) { renderMap(); return; }
    renderNavigation('map');
    setBreadcrumbs([{title: '學習地圖', url: '#/map'}, {title: definition.title}]);
    document.title = `${definition.title}｜學習地圖`;
    const core = coreLessons(id);
    const coreIds = new Set(core.map(lesson => lesson.id));
    const extended = routeLessons(id).filter(lesson => !coreIds.has(lesson.id));
    const done = core.filter(lesson => state.completed[lesson.id]).length;
    const units = routeUnitProgress(core);
    const next = core.find(lesson => !engine.lessonRead(state,lesson));
    const nextUnit = next && engine.unitsFor(next).find(unit => !engine.unitDone(state,next.id,unit.id));
    main.innerHTML = `<div class="page route-page"><header class="discovery-header"><h1>${esc(definition.title)}</h1><p>${core.length} 篇核心 · 已讀 ${done} 篇 · 已讀 ${units.done}/${units.total} 單元</p>${guide.prerequisite ? `<p class="route-prerequisite">先備：<a href="${href('route', guide.prerequisite)}">${esc(routeGuides[guide.prerequisite].title)}</a></p>` : ''}</header>${nextUnit ? `<a class="button-link button-primary route-start" href="${unitHref(next.id, nextUnit.id, id)}">${units.done ? '接著讀' : '開始閱讀'} ${icon('right')}</a>` : ''}${guide.steps.map(([title, ids], index) => {
      const items = ids.map(id => byId.get(id)).filter(lesson => lesson?.status === 'ready');
      return items.length ? `<section class="route-step"><div class="map-stage-heading"><span>${String(index + 1).padStart(2, '0')}</span><h2>${esc(title)}</h2></div>${listLessons(items, id).replaceAll('<h2>', '<h3>').replaceAll('</h2>', '</h3>')}</section>` : '';
    }).join('')}${extended.length ? `<section class="route-more"><h2>延伸閱讀</h2><div class="extension-groups">${topics.map(topic => { const items = extended.filter(lesson => subjectOf(lesson) === topic); return items.length ? `<details><summary>${esc(topic)}<span>${items.length} 篇</span></summary>${listLessons(items, id).replaceAll('<h2>', '<h3>').replaceAll('</h2>', '</h3>')}</details>` : ''; }).join('')}</div></section>` : ''}</div>`;
  }
  function sourceLinks(lesson) {
    const links = [];
    for (const source of lesson.sources || []) {
      if (source.url && source.kind === 'video') links.push({url: source.url, label: source.label || (links.some(item => item.kind === 'video') ? source.title : '原始影片'), kind: 'video'});
      else if (source.url && source.kind === 'slides') links.push({url: source.url, label: source.label || (source.year ? `${source.year} 投影片` : '投影片'), kind: 'slides'});
      if (source.pdf && source.kind !== 'paper' && source.kind !== 'assignment' && !(lesson.sources || []).some(item => item.kind === 'slides' && item.url)) links.push({url: source.pdf, label: '投影片', kind: 'pdf'});
    }
    if (!links.length && lesson.sources?.length) links.push({url: lesson.sources[0].url, label: lesson.origin === 'original-extension' ? '延伸參考' : '原始來源', kind: 'source'});
    const result = [];
    const seen = new Set();
    for (const link of links) {
      if (link.url && !seen.has(link.url)) { seen.add(link.url); result.push(link); }
    }
    return result.slice(0, 4).map(link => external(link.url, link.label)).join('');
  }
// === RELEASE_ZIP_REWRITER_START ===
  const RELEASE_ZIP_BASE = "https://github.com/susuky/hung-yi-lee-course-v2/releases/download/labs-zip-v1/";
  const REWRITE_ON_FILE_PROTOCOL = true;
  const RELEASE_ZIP_PATHS = new Set([
    "assets/downloads/mlds2017-fall-a2-caption.zip",
    "assets/labs/attention_fall_2015/attention-fall-2015-full-lab.zip",
    "assets/labs/audio_bert_models_2020/audio-bert-models-complete.zip",
    "assets/labs/caffe_fall_2015/caffe-fall-2015-full-lab.zip",
    "assets/labs/circuit_variables_2014/circuit-first-lesson.zip",
    "assets/labs/conference_asr_separation_2020/conference-four-complete.zip",
    "assets/labs/dcnn2015/dcnn2015-full-lab.zip",
    "assets/labs/deepmore2015-full.zip",
    "assets/labs/deeprl_fall_2015/deeprl-fall-2015-full-lab.zip",
    "assets/labs/dnn_basic_fall_2015/dnn-basic-fall-2015-full-lab.zip",
    "assets/labs/dnn_tips_fall_2015/dnn-tips-fall-2015-full-lab.zip",
    "assets/labs/gan_2017_versions/gan-2017-recordings-full-lab.zip",
    "assets/labs/graphical_fall_2015/graphical-fall-2015-full-lab.zip",
    "assets/labs/hidden_fall_2015/hidden-information-fall-2015-full-lab.zip",
    "assets/labs/hidden_more_2015/hidden-more-2015-full-lab.zip",
    "assets/labs/hw1_presentations_2018/homework1-presentations-2018-full-lab.zip",
    "assets/labs/hw3-2017fall-full.zip",
    "assets/labs/hw3_presentations_2018/hw3-presentations-2018-complete.zip",
    "assets/labs/hw4-2017fall-full.zip",
    "assets/labs/hw4_presentations_2018/hw4-presentations-2018-complete.zip",
    "assets/labs/hw6-2017fall.zip",
    "assets/labs/ml2016-fall-hw4-document-clustering.zip",
    "assets/labs/ml2017-fall-hw5-recommendation.zip",
    "assets/labs/ml2019_hw5/hw5-complete.zip",
    "assets/labs/mlds2015_fall_hw2/hw2-fall-2015-full-lab.zip",
    "assets/labs/mlds2015_spring_homework/mlds2015-spring-homework-full-lab.zip",
    "assets/labs/mlintro_fall_2015/mlintro-fall-2015-full-lab.zip",
    "assets/labs/mlintro_spring_2015/mlintro-spring-2015-full-lab.zip",
    "assets/labs/mln_spring_2015/mln-spring-2015-full-lab.zip",
    "assets/labs/mrf_gibbs_2015/mrf-gibbs-2015-full-lab.zip",
    "assets/labs/nlp2015/nlp2015-full-lab.zip",
    "assets/labs/nlp_continuation_2022/nlp-continuation-2022-complete.zip",
    "assets/labs/rbm2015/rbm-fall-2015-full-lab.zip",
    "assets/labs/rbm2015/rbm2015-full-lab.zip",
    "assets/labs/rnn_fall_2015/rnn-fall-2015-full-lab.zip",
    "assets/labs/rnnmemory2015/rnnmemory2015-full-lab.zip",
    "assets/labs/sequence1_2015/sequence1-2015-full-lab.zip",
    "assets/labs/sequence_labeling_fall_2015/sequence-labeling-fall-2015-full-lab.zip",
    "assets/labs/speech2015/speech2015-full-lab.zip",
    "assets/labs/speech_codecs_dialogue_2024/moshi-complete.zip",
    "assets/labs/speech_codecs_dialogue_2024/speech-codecs-three-complete.zip",
    "assets/labs/speech_editing_superb/speech-editing-superb-complete.zip",
    "assets/labs/speech_foundation_2023/speech-foundation-2023-complete.zip",
    "assets/labs/structured_fall_2015/structured-fall-2015-full-lab.zip",
    "assets/labs/structured_hidden_2015/structured-hidden-2015-full-lab.zip",
    "assets/labs/structuredintro2015-full.zip",
    "assets/labs/summarization_hidden_2015/summarization-hidden-2015-full-lab.zip",
    "assets/labs/voice_conversion_vocoder/voice-conversion-vocoder-complete.zip"
  ]);
  function rewriteReleaseZipLinks(root) {
    if (!REWRITE_ON_FILE_PROTOCOL && location.protocol === 'file:') return;
    root.querySelectorAll('a[href$=".zip"]').forEach(a => {
      const raw = (a.getAttribute('href') || '').replace(/^\.\//, '');
      if (!RELEASE_ZIP_PATHS.has(raw)) return;
      const filename = raw.slice(raw.lastIndexOf('/') + 1);
      a.href = RELEASE_ZIP_BASE + encodeURIComponent(filename);
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
    });
  }
// === RELEASE_ZIP_REWRITER_END ===

  function renderLesson(id, sectionId = '', routeId = '', unitId = '') {
    const lesson = byId.get(id);
    if (!lesson) {
      renderNavigation('topics'); setBreadcrumbs([{title: '主題', url: '#/topics'}]);
      main.innerHTML = '<div class="page"><h1>這篇講義尚未建立</h1><a href="#/topics">查看已完成的主題</a></div>'; return;
    }
    const readingRoute = routeDefs.find(item => item.id === routeId && (item.lessonIds.includes(id) || engine.prerequisiteOrder(lessons,item.lessonIds).ids.includes(id)) && lesson.status === 'ready');
    currentLesson = lesson;
    isReading = true;
    currentUnitId = unitId;
    currentRouteId = readingRoute?.id || '';
    state.lastLesson = id;
    state.lastRoute = currentRouteId;
    renderNavigation('topics');
    setBreadcrumbs(readingRoute ? [{title: '學習地圖', url: '#/map'}, {title: readingRoute.title, url: href('route', readingRoute.id)}, {title: lesson.title}] : [{title: '全部講義', url: '#/topics'}, {title: subjectOf(lesson), url: href('topic', subjectOf(lesson))}, {title: lesson.title}]);
    document.title = `${lesson.title}｜李宏毅・學習講義`;
    const prerequisites = (lesson.prerequisites || []).map(item => byId.get(item)).filter(Boolean);
    const related = (lesson.related || []).map(item => byId.get(item)).filter(Boolean);
    const routeCore = readingRoute ? coreLessons(readingRoute.id) : [];
    const coreIds = new Set(routeCore.map(item => item.id));
    const readingList = readingRoute
      ? (coreIds.has(id) ? routeCore : readingRoute.lessonIds.includes(id) ? routeLessons(readingRoute.id).filter(item => !coreIds.has(item.id)) : engine.prerequisiteOrder(lessons,readingRoute.lessonIds).ids.map(id=>byId.get(id)).filter(item=>item?.status==='ready'))
      : subjectLessons(subjectOf(lesson));
    const index = readingList.findIndex(item => item.id === id);
    const previous = readingList[index - 1];
    const next = readingList[index + 1];
    const units = engine.unitsFor(lesson);
    const activeUnit = units.find(unit => unit.id === unitId);
    currentUnitId = activeUnit?.id || '';
    state.lastUnit = currentUnitId;
    state.lastReadingAt = new Date().toISOString();
    saveState();
    const sections = activeUnit ? (lesson.sections || []).filter(section => activeUnit.sectionIds.includes(section.id)) : lesson.sections || [];
    const exerciseIndices = activeUnit ? activeUnit.exerciseIndices : (lesson.exercises || []).map((_, index) => index);
    const completeUnitButton = () => `<button data-unit-complete="${esc(activeUnit.id)}" aria-pressed="${engine.unitDone(state, id, activeUnit.id)}" class="button-primary">${engine.unitDone(state, id, activeUnit.id) ? '本單元已讀完' : '本單元讀完'}</button>`;
    const completeButton = () => activeUnit ? completeUnitButton() : `<button data-complete="${esc(id)}" aria-pressed="${Boolean(state.completed[id])}" class="${state.completed[id] ? '' : 'button-primary'}">${state.completed[id] ? '已讀完' : '標記讀完'}</button>`;
    main.innerHTML = `<div class="reader-layout"><article class="reader"><header class="reader-header"><h1>${esc(lesson.title)}</h1><div class="reading-meta">${lesson.origin === 'original-extension' ? '<span>原創延伸講義</span> ' : ''}${lesson.minutes ? `約 ${esc(lesson.minutes)} 分鐘` : ''}${lesson.status === 'draft' ? '<span class="status-draft">待補</span>' : ''}</div></header>${prerequisites.length ? `<div class="lesson-prereqs"><span>先備知識</span>${prerequisites.map(item => `<a href="${lessonHref(item.id, currentRouteId)}">${esc(item.title)}</a>`).join('')}</div>` : ''}${sections.map(section => `<section id="section-${esc(section.id)}" data-section="${esc(section.id)}"><h2>${esc(section.title)}</h2>${sectionHtml(section,activeUnit)}</section>`).join('')}${exerciseIndices.length ? `<section id="section-exercises" data-section="exercises"><h2>練習 <small data-mastery-stat>${masteryText(lesson)}</small></h2>${exerciseIndices.map((index,position) => quizMarkup(lesson,index,false,false,position+1)).join('')}</section>` : ''}${related.length ? `<section id="section-related"><h2>接著讀</h2>${window.LectureGallery.list(related.map(item=>lessonCard(item,currentRouteId,{heading:3})),{label:'接著讀',className:'reader-gallery'})}</section>` : ''}<details class="source-notes" id="lesson-sources"><summary>來源與閱讀範圍</summary><ol>${(lesson.sources || []).map(source => `<li>${external(source.retrieved_url || source.resolved_url || source.url || source.pdf || '#', source.title || source.url)}${source.year ? `（${esc(source.year)}）` : ''}${source.read ? `<span class="source-read">${esc(source.read)}</span>` : ''}${source.pdf ? `<div><a href="${esc(source.pdf)}" target="_blank" rel="noopener">${source.kind === 'paper' ? '論文 PDF' : source.kind === 'assignment' ? '作業 PDF' : '投影片'}</a></div>` : ''}</li>`).join('')}</ol></details><div class="lesson-notes"><label for="lesson-note">我的筆記</label><textarea id="lesson-note" placeholder="寫下自己的理解、問題或實驗結果…" aria-describedby="note-status">${esc(state.notes[id] || '')}</textarea><span class="note-status" id="note-status" role="status"></span></div><div class="reader-end">${completeButton()}<a href="${href(readingRoute ? 'route' : 'topic', readingRoute?.id || subjectOf(lesson))}">${readingRoute ? '回到路線' : '回到主題'}</a></div><nav class="lesson-pagination" aria-label="上一篇與下一篇">${window.LectureGallery.list([previous?lessonCard(previous,currentRouteId,{heading:3,badge:'上一篇'}):'',next?lessonCard(next,currentRouteId,{heading:3,badge:'下一篇'}):''].filter(Boolean),{label:'上一篇與下一篇',className:'reader-gallery'})}</nav></article><aside class="toc" aria-label="本文內容"><p>本文內容</p><ol>${sections.map(section => `<li><a href="${lessonHref(id, currentRouteId, section.id)}" data-scroll="${esc(section.id)}">${esc(section.title)}</a></li>`).join('')}${exerciseIndices.length ? `<li><a href="${lessonHref(id, currentRouteId, 'exercises')}" data-scroll="exercises">練習</a></li>` : ''}</ol><div class="toc-progress"><span id="reading-bar"></span></div><small id="reading-progress"></small><div class="toc-actions">${completeButton()}<button data-scroll-notes>寫筆記</button></div></aside></div>`;
    installReaderTools(lesson, units, activeUnit);
    rewriteReleaseZipLinks(main);
    const reasoning=(window.REASONING_CASES||[]).find(item=>item.lessonId===lesson.id||(item.lessonIds||[]).includes(lesson.id));
    if(reasoning)main.querySelector('.unit-toolbar')?.insertAdjacentHTML('beforeend',`<a href="#/reasoning?case=${encodeURIComponent(reasoning.id)}">推理實驗</a>`);
    const tocList = main.querySelector('.toc ol');
    if (tocList && sections.length) {
      const mobileToc = document.createElement('details');
      mobileToc.className = 'mobile-toc';
      mobileToc.innerHTML = '<summary>本文目錄</summary>' + tocList.outerHTML;
      main.querySelector('.unit-toolbar').appendChild(mobileToc);
    }
    main.querySelectorAll('.reader table').forEach(table => {
      if (!table.parentElement.classList.contains('table-scroll')) {
        const wrapper = document.createElement('div'); wrapper.className = 'table-scroll';
        table.parentNode.insertBefore(wrapper, table); wrapper.appendChild(table);
      }
      const region = table.parentElement;
      region.tabIndex = 0;
      region.setAttribute('role', 'region');
      if (!region.hasAttribute('aria-label') && !region.hasAttribute('aria-labelledby')) {
        region.setAttribute('aria-label', table.getAttribute('aria-label') || table.caption?.textContent || table.closest('section')?.querySelector('h2')?.textContent || '表格');
      }
    });
    main.querySelectorAll('a[target="_blank"]').forEach(anchor => anchor.rel = 'noopener noreferrer');
    main.querySelectorAll('.reader img').forEach(image => {
      image.addEventListener('error', () => {
        const figure = image.closest('figure');
        if (figure && !figure.querySelector('.image-error')) {
          const message = document.createElement('p'); message.className = 'image-error'; message.textContent = '圖片載入失敗。可從上方投影片查看原圖。'; figure.appendChild(message);
        }
      }, {once: true});
    });
    if (window.renderMathInElement) {
      window.renderMathInElement(main, {
        delimiters: [{left: '$$', right: '$$', display: true}, {left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
        throwOnError: false,
        strict: 'ignore',
      });
    }
    if (window.LectureLabs) window.LectureLabs.mount(main);
    focusScrollableContent(main);
    observer?.disconnect();
    if ('IntersectionObserver' in window) {
      observer = new IntersectionObserver(entries => {
        const visible = entries.filter(entry => entry.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible[0]) {
          const active = visible[0].target.dataset.section;
          main.querySelectorAll('.toc [data-scroll]').forEach(link => link.classList.toggle('active', link.dataset.scroll === active));
        }
      }, {rootMargin: '-90px 0px -65% 0px', threshold: 0});
      main.querySelectorAll('[data-section]').forEach(section => observer.observe(section));
    }
    const note = document.getElementById('lesson-note');
    note.addEventListener('input', () => {
      document.getElementById('note-status').textContent = '儲存中…';
      engine.setLessonNote(state, id, note.value, Date.now(), editorId);
      clearTimeout(noteTimer);
      noteTimer = setTimeout(() => {
        const saved = saveState();
        const status = document.getElementById('note-status');
        if (status) status.textContent = saved ? '已儲存' : '儲存失敗，請匯出筆記';
      }, 300);
    });
    const readerUrl = location.hash, readerRevision = renderRevision;
    currentReaderUrl = readerUrl;
    const positionKey = id + (currentUnitId ? '::' + currentUnitId : '');
    const savedEntry = history.state?.readerPosition;
    const initialResume = renderRevision === 1 && ['reload','back_forward'].includes(window.performance?.getEntriesByType?.('navigation')?.[0]?.type);
    const restorePosition = savedEntry?.url === readerUrl && savedEntry.key === positionKey
      ? savedEntry.y : initialResume ? state.positions[positionKey] : undefined;
    requestAnimationFrame(() => {
      if (readerRevision !== renderRevision || !isReading || currentLesson?.id !== id || location.hash !== readerUrl) return;
      const sources = sectionId === 'sources' ? document.getElementById('lesson-sources') : null;
      if (sources) sources.open = true;
      if (Number.isFinite(Number(restorePosition))) window.scrollTo(0, Number(restorePosition));
      else if (sources) scrollToReaderSection(sources);
      else if (sectionId) scrollToReaderSection(document.getElementById(`section-${sectionId}`));
      else window.scrollTo(0, Number(state.positions[positionKey]) || 0);
      history.replaceState({...history.state, readerPosition: {url:readerUrl, key:positionKey, y:Math.max(0, Math.round(window.scrollY))}}, '');
      updateReadingProgress();
    });
  }
  function scrollToReaderSection(target, behavior = 'auto') {
    if (!target) return;
    target.style.scrollMarginTop = (Math.ceil(document.querySelector('.topbar').getBoundingClientRect().height) + 12) + 'px';
    target.scrollIntoView({behavior, block: 'start'});
  }
  function focusScrollableContent(root) {
    root.querySelectorAll('.katex-display, pre').forEach(region => {
      region.tabIndex = 0;
      region.setAttribute('role', 'region');
      if (!region.hasAttribute('aria-label') && !region.hasAttribute('aria-labelledby')) {
        region.setAttribute('aria-label', region.matches('pre') ? '程式碼' : '公式');
      }
    });
  }
  function updateReadingProgress() {
    if (!currentLesson) return;
    const article = main.querySelector('article');
    if (!article) return;
    const progress = Math.max(0, Math.min(100, Math.round(window.scrollY / Math.max(1, article.offsetHeight - window.innerHeight + 100) * 100)));
    const bar = document.getElementById('reading-bar');
    const label = document.getElementById('reading-progress');
    if (bar) bar.style.width = `${progress}%`;
    if (label) label.textContent = `閱讀位置 ${progress}%`;
  }
  function toggleComplete(id) {
    const completed=!state.completed[id];
    engine.setLessonComplete(state,id,completed);
    if(!completed) for(const unit of engine.unitsFor(byId.get(id))) engine.completeUnit(state,id,unit.id,Date.now(),false);
    saveState();
    main.querySelectorAll('[data-complete]').forEach(button => {
      button.textContent = state.completed[id] ? '已讀完' : '標記讀完';
      button.setAttribute('aria-pressed', String(Boolean(state.completed[id])));
      button.classList.toggle('button-primary', !state.completed[id]);
    });
    syncCompletionUI();
    renderNavigation('topics');
  }
  function highlighted(text, query) {
    const terms = query.trim().split(/\s+/).filter(Boolean).sort((a,b) => b.length - a.length);
    if (!terms.length) return esc(text);
    const expression = new RegExp('(' + terms.map(term => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'gi');
    return String(text || '').split(expression).map((part,index) => index % 2 ? '<mark>' + esc(part) + '</mark>' : esc(part)).join('');
  }
  async function renderSearch(query = '', type = 'all') {
    renderNavigation('topics'); setBreadcrumbs([{title: '搜尋'}]);
    if (document.activeElement !== searchInput) searchInput.value = query;
    const revision = renderRevision, expected = location.hash;
    const types = {all:'全部',text:'正文',formula:'公式',code:'程式碼',source:'來源'};
    if (!types[type]) type = 'all';
    const shell = results => `<div class="page search-page"><div class="section-topline"><h1>搜尋講義</h1><label class="search-type">範圍 <select id="search-type">${Object.entries(types).map(([key,label]) => `<option value="${key}"${key===type?' selected':''}>${label}</option>`).join('')}</select></label></div><div id="search-results" aria-live="polite">${results}</div></div>`;
    const bindFilter = () => document.getElementById('search-type')?.addEventListener('change', event => { location.hash = '/search?q=' + encodeURIComponent(query) + '&type=' + event.target.value; });
    if (!query.trim()) { main.innerHTML = shell('<p class="empty-state">輸入課名、概念、公式或程式碼。</p>'); bindFilter(); return; }
    const preview = window.LectureSearch.preview(query, {type,limit:8});
    main.innerHTML = shell('<p class="result-count" role="status">搜尋段落中…</p>' + searchResultsMarkup(Array.isArray(preview) ? preview : preview.results || [], query));
    bindFilter();
    let offset=0,shown=0;
    async function loadPage(append=false) {
      const button=document.getElementById('more-search');
      if(button){button.disabled=true;button.textContent='載入中…';}
      try {
        const result = await window.LectureSearch.search(query, {type,offset,limit:40});
        if (revision !== renderRevision || location.hash !== expected) return;
        shown+=result.results.length;offset=result.nextOffset;
        const count=`「${esc(query)}」${result.hasMore?'已顯示 ':''}${shown} 個結果`;
        if(!append) {
          document.getElementById('search-results').innerHTML=`<p class="result-count" id="search-count">${count}</p>${result.results.length?searchResultsMarkup(result.results,query):'<p class="empty-state">沒有相符段落。可換成完整名詞，或切換搜尋範圍。</p>'}${result.hasMore?'<button id="more-search" class="more-button">顯示更多</button>':''}`;
          document.getElementById('more-search')?.addEventListener('click',()=>loadPage(true));
        } else {
          document.querySelector('#search-results .search-results').insertAdjacentHTML('beforeend',searchResultsMarkup(result.results,query,false));
          document.getElementById('search-count').textContent=`「${query}」${result.hasMore?'已顯示 ':''}${shown} 個結果`;
          if(result.hasMore){button.disabled=false;button.textContent='顯示更多';}else button.remove();
        }
      } catch(error) {
        if(revision!==renderRevision||location.hash!==expected)return;
        if(append&&button){button.disabled=false;button.textContent='重新載入下一頁';toast('下一頁載入失敗，已保留目前結果');}
        else document.getElementById('search-results').innerHTML='<p class="empty-state">搜尋資料載入失敗。</p><button data-retry>重新載入</button>';
      }
    }
    await loadPage();
  }

function searchResultsMarkup(results, query, wrap=true) {
    const rows=results.map(result=>{
      const lesson=byId.get(result.lessonId), title=result.sectionTitle||result.title||lesson?.title||'';
      return window.LectureGallery.card({id:result.lessonId,title,summary:result.snippet||lesson?.summary||'',
        href:lessonHref(result.lessonId,'',result.sectionId||''),query,
        meta:[title===lesson?.title?'':lesson?.title,{formula:'公式',code:'程式碼',source:'來源'}[result.type]||'正文'].filter(Boolean)});
    });
    return wrap?window.LectureGallery.list(rows,{label:'搜尋結果',className:'search-results'}):rows.join('');
  }
  const familyLabels = {'GenAI-ML': '生成式 AI 與機器學習', 'Generative AI': '生成式 AI', 'Machine Learning': '機器學習', MLDS: '深度學習與應用', DLHLP: '語音與語言處理', 'Linear Algebra': '線性代數', Circuit: '電路學'};
  const courseName = course => `${familyLabels[course.family] || course.family || course.title} ${course.year || ''}${course.term === 'spring' ? ' 春' : course.term === 'fall' ? ' 秋' : ''}`;
  const categoriesForRow = row => /(?:HW|Homework)\s*\d+\s*(?:Released|Due)\b/i.test(row.title || '') || (row.categories || []).includes('announcement') ? ['announcement'] : row.categories || [];
  const rowsForCourse = id => (production.items || []).filter(row => (row.courses || []).includes(id));
  const lessonsForRows = rows => unique(rows.flatMap(row => row.entry_lesson_ids ?? row.ready_lesson_ids ?? [])).map(id => byId.get(id)).filter(Boolean);
  function courseEntriesForRows(rows) {
    const priority = ['announcement', 'assignment', 'tutorial', 'course-information', 'lecture', 'supplement'];
    const homeworkNames = value => unique([...String(value || '').normalize('NFKC').replace(/%20/gi, ' ').matchAll(/(?:^|[\s/_.-])(?:HW|Homework)[\s_-]*(\d+)(?:-(\d+))?(?![a-z0-9])/gi)]
      .map(match => 'HW' + Number(match[1]) + (match[2] ? '-' + Number(match[2]) : '')));
    const sectionsByTopic = new Map(), sectionsByLesson = new Map();
    const sourceName = row => String(row.title || '').normalize('NFKC').replace(/\s+/g, ' ').trim().toLocaleLowerCase();
    for (const row of rows) {
      for (const [lessonId, section] of Object.entries(row.lesson_sections || {})) {
        if (!section) continue;
        const key = lessonId + '\n' + sourceName(row);
        if (!sectionsByTopic.has(key)) sectionsByTopic.set(key, new Set());
        if (!sectionsByLesson.has(lessonId)) sectionsByLesson.set(lessonId, new Set());
        sectionsByTopic.get(key).add(section);
        sectionsByLesson.get(lessonId).add(section);
      }
    }
    return rows.flatMap(row => {
      const rowKinds = categoriesForRow(row);
      const rowKind = priority.find(kind => rowKinds.includes(kind)) || 'supplement';
      const rowLessons = lessonsForRows([row]), links = row.links || [];
      const originalTitle = (row.title || '').replace(/\([^()]*\)/g, group => group.slice(1, -1).split(/[\s,，/;；]+/).filter(Boolean).every(word => /^(?:link|pdf|pptx?|video|slides?)$/i.test(word)) ? '' : group).trim();
      const describe = (lesson, related, options = {}) => {
        const sourceNumbers = homeworkNames(related.map(link => [link.title, link.column, link.url].join(' ')).join(' '));
        const sourceTitles = related.map(link => link.title || '').filter(title => /[A-Za-z0-9\u3400-\u9fff]/.test(title) && !/^(?:link|pdf|pptx?|video|slides?|code|here)$/i.test(title));
        const primary = links[0]?.lesson_ids || [];
        const ownRowTitle = !lesson || row.entry_lesson_ids?.includes(lesson.id) || primary.includes(lesson.id) || (rowLessons.length > 1 && !primary.length) || (rowLessons.length === 1 && !links.some(link => link.lesson_ids?.length));
        const aliases = unique([ownRowTitle ? originalTitle : '', ...sourceTitles].filter(Boolean));
        let kind = options.kind || rowKind;
        const lessonTitle = lesson?.title || '';
        if (!options.kind && lesson && kind !== 'announcement') {
          if (related.some(link => link.role === 'course-information') || /(?:^|-)(?:course-guide|course-rules)(?:-|$)/i.test(lesson.id)) kind = 'course-information';
          else if (related.some(link => link.role === 'assignment' || /\b(?:Homework|Assignment)\b|作業|功課/i.test([link.title, link.column].join(' ')))) kind = 'assignment';
          else if (related.some(link => link.role === 'tutorial')) kind = 'tutorial';
        }
        const section = options.section || (lesson ? row.lesson_sections?.[lesson.id] || '' : '');
        const sectionTitle = lesson ? row.lesson_section_titles?.[lesson.id] || '' : '';
        const shortOriginal = originalTitle.replace(/\s*\(optional\)\s*$/i, '').trim();
        const genericOriginal = /^(?:example(?:\s*\d+)?|proof(?:\s*\(part\s*[ivx\d]+\))?|review|例題?|複習)$/i.test(shortOriginal);
        const repeatedTopic = lesson && (sectionsByTopic.get(lesson.id + '\n' + sourceName(row))?.size || 0) > 1;
        const repeatedBook = lesson && (sectionsByLesson.get(lesson.id)?.size || 0) > 1;
        const topicTitle = section && ['lecture', 'tutorial', 'supplement'].includes(kind)
          ? (rowLessons.length === 1 && ownRowTitle
            ? ((genericOriginal || repeatedTopic) ? sectionTitle : originalTitle)
            : rowLessons.length > 1 && repeatedBook ? sectionTitle : '') : '';
        const title = options.title || (kind === 'announcement' ? row.title : topicTitle || lessonTitle || row.title);
        const rowAssignment = rowKinds.includes('assignment') || kind === 'announcement' ? [row.number, row.title].filter(Boolean).join(' ') : '';
        const assignmentNumbers = unique([...homeworkNames(rowAssignment), ...sourceNumbers]);
        const assignmentText = kind === 'assignment' || kind === 'announcement'
          ? [assignmentNumbers.length ? assignmentNumbers.join(' ') : title, rowAssignment, ...aliases].filter(Boolean).join(' ') : '';
        return {
          row, lesson, kind, title,
          section,
          url: options.url || '', source: options.source,
          summary: lesson ? (section ? '' : [originalTitle && originalTitle !== lessonTitle ? '原課列：' + originalTitle : '', lesson.summary].filter(Boolean).join(' · ')) : options.source ? '開啟原始作業' : '',
          searchText: [title, lessonTitle, sectionTitle, ...(section ? [] : [lesson?.summary, ...(lesson?.keywords || [])]), row.number, row.date, ...aliases, ...assignmentNumbers].filter(Boolean).join(' '),
          segmentText: [row.number, ...aliases].filter(Boolean).join(' '),
          assignmentText
        };
      };
      const entries = rowLessons.length ? rowLessons.flatMap(lesson => {
        const related = links.filter(link => (link.lesson_ids || []).includes(lesson.id));
        const separate = related.some(link => link.role !== 'assignment')
          ? related.filter(link => link.role === 'assignment' && link.lesson_sections?.[lesson.id] && link.lesson_sections[lesson.id] !== row.lesson_sections?.[lesson.id]) : [];
        const result = [describe(lesson, related.filter(link => !separate.includes(link)))];
        const sections = new Set();
        for (const link of separate) {
          const section = link.lesson_sections[lesson.id];
          if (sections.has(section)) continue;
          sections.add(section);
          result.push(describe(lesson, [link], {kind:'assignment', title:link.title, section}));
        }
        return result;
      }) : [describe(null, links)];
      if (rowKind !== 'assignment' && rowKind !== 'announcement') {
        for (const link of links.filter(link => link.role === 'assignment' && !(link.lesson_ids || []).length)) {
          entries.push(describe(null, [link], {kind:'assignment', title:link.title, url:link.url, source:link}));
        }
      }
      return entries;
    });
  }
  function courseEntryMatches(entry, query) {
    const normalize = value => String(value || '').normalize('NFKC').replace(/\b(?:HW|Homework)\s*(\d+)/gi, (_, number) => 'hw' + Number(number)).replace(/\bChapter\s*(\d+)/gi, (_, number) => 'chapter' + Number(number)).toLocaleLowerCase();
    const terms = normalize(query).trim().split(/\s+/).filter(Boolean);
    const text = normalize(entry.searchText);
    return terms.every(term => {
      if (/^hw\d+(?:-\d+)?$/.test(term)) return new RegExp('\\b' + term + '(?!\\d)').test(normalize(entry.assignmentText));
      if (/^chapter\d+$/.test(term)) return new RegExp('\\b' + term + '(?![0-9])').test(text);
      if (/^\d+(?:-\d+)+$/.test(term)) return new RegExp('(^|[^0-9.-])' + term + '(?![0-9.-])').test(normalize(entry.segmentText ?? entry.searchText));
      return text.includes(term);
    });
  }
  const compareCourses = (a,b) => getYear(b)-getYear(a) || ({fall:2,spring:1}[b.term]||0)-({fall:2,spring:1}[a.term]||0) || courseName(a).localeCompare(courseName(b));
  function renderCourses(parameters = new URLSearchParams()) {
    renderNavigation('courses'); setBreadcrumbs([{title: '歷年課程'}]);
    document.title = '歷年課程｜李宏毅・學習講義';
    const years = unique(catalog.courses.map(course => getYear(course)).filter(Boolean)).sort((a,b) => b-a);
    const families = unique(catalog.courses.map(course => course.family));
    main.innerHTML = `<div class="page discovery-page"><header class="discovery-header"><h1>歷年課程</h1><p>每門課的講義、作業、助教補充與原始教材放在一起。</p></header><form class="filter-bar course-filters" id="course-filter-form"><div><label for="course-family">課系</label><select id="course-family"><option value="">全部課系</option>${families.map(family => `<option value="${esc(family)}">${esc(familyLabels[family] || family)}</option>`).join('')}</select></div><div><label for="course-year">年度</label><select id="course-year"><option value="">全部年度</option>${years.map(year => `<option value="${year}">${year}</option>`).join('')}</select></div><div><label for="course-query">搜尋課程</label><input id="course-query" type="search" placeholder="課名或年度" value="${esc(parameters.get('q') || '')}"></div></form><p class="result-count" id="course-count" role="status"></p><div id="course-results"></div></div>`;
    const family = document.getElementById('course-family'), year = document.getElementById('course-year'), query = document.getElementById('course-query');
    family.value = parameters.get('family') || ''; year.value = parameters.get('year') || '';
    const filterRevision = renderRevision;
    const update = () => {
      if (filterRevision !== renderRevision || !query.isConnected) return;
      const terms = query.value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
      const filtered = catalog.courses.filter(course => (!family.value || course.family === family.value) && (!year.value || String(getYear(course)) === year.value) && terms.every(term => [courseName(course), course.title].join(' ').toLocaleLowerCase().includes(term)));
      document.getElementById('course-count').textContent = `${filtered.length} 門課程`;
      const courses = filtered.sort(compareCourses);
      document.getElementById('course-results').innerHTML = courses.length ? `<ul class="gallery-grid course-gallery" role="list">${courses.map(course => {
        const rows = rowsForCourse(course.id), lessons = lessonsForRows(rows);
        const entries = courseEntriesForRows(rows);
        const assignments = entries.filter(entry => entry.kind === 'assignment').length;
        const tutorials = entries.filter(entry => entry.kind === 'tutorial').length;
        return window.LectureGallery.card({id:lessons[0]?.id,title:courseName(course),href:href('course',course.id),heading:2,meta:[`${lessons.length} 篇講義`,assignments ? `${assignments} 項作業` : '',tutorials ? `${tutorials} 項助教補充` : ''].filter(Boolean)});
      }).join('')}</ul>` : '<p class="empty-state">沒有符合這個條件的課程。</p>';
      const params = new URLSearchParams();
      if (family.value) params.set('family', family.value);
      if (year.value) params.set('year', year.value);
      if (query.value) params.set('q', query.value);
      history.replaceState(null, '', '#/courses' + (params.size ? '?' + params.toString() : ''));
    };
    family.addEventListener('change', update); year.addEventListener('change', update);
    query.addEventListener('input', () => { clearTimeout(filterTimer); filterTimer = setTimeout(update, 150); });
    document.getElementById('course-filter-form').addEventListener('submit', event => { event.preventDefault(); clearTimeout(filterTimer); update(); });
    update();
  }
  function renderCourse(id, parameters = new URLSearchParams()) {
    const course = courseById.get(id);
    if (!course) { renderCourses(); return; }
    const rows = rowsForCourse(id), entries = courseEntriesForRows(rows);
    let selectedKind = parameters.get('kind') || '';
    const categories = [['', '全部'], ['lecture', '講課'], ['assignment', '作業'], ['tutorial', '助教補充'], ['supplement', '補充教材'], ['course-information', '課程說明'], ['announcement', '課務公告']];
    const countKind = key => key ? entries.filter(entry => entry.kind === key).length : entries.length;
    const available = categories.filter(([key]) => countKind(key));
    renderNavigation('courses');
    setBreadcrumbs([{title: '歷年課程', url: '#/courses'}, {title: courseName(course)}]);
    document.title = `${courseName(course)}｜李宏毅・學習講義`;
    main.innerHTML = `<div class="page course-page"><header class="discovery-header"><h1>${esc(courseName(course))}</h1></header><div class="course-kind-filters" aria-label="課程內容篩選">${available.map(([key,label]) => `<button type="button" data-course-kind="${key}" aria-pressed="${key === selectedKind}">${label}<span>${countKind(key)}</span></button>`).join('')}</div><form id="course-row-search" class="course-row-search"><select id="course-kind-select" class="course-kind-select" aria-label="課程內容篩選">${available.map(([key,label]) => `<option value="${key}">${label} ${countKind(key)}</option>`).join('')}</select><label for="course-row-query">搜尋這門課</label><input id="course-row-query" type="search" value="${esc(parameters.get('q') || '')}" placeholder="課題、HW 或關鍵字"></form><div class="course-results-bar"><p class="result-count" id="course-row-count" role="status"></p><details class="course-sources"><summary>來源</summary><div class="course-source-links">${external(course.url, '官方課程頁')}<a href="#/sources?type=materials&amp;course=${encodeURIComponent(id)}">投影片與素材 ${icon('right')}</a></div></details></div><div id="course-rows"></div></div>`;
    const query = document.getElementById('course-row-query'), kindSelect = document.getElementById('course-kind-select');
    const filterRevision = renderRevision;
    const update = () => {
      if (filterRevision !== renderRevision || !query.isConnected) return;
      const filtered = entries.filter(entry => (!selectedKind || entry.kind === selectedKind) && courseEntryMatches(entry, query.value));
      document.querySelectorAll('[data-course-kind]').forEach(button => button.setAttribute('aria-pressed', button.dataset.courseKind === selectedKind));
      kindSelect.value = selectedKind;
      const listed = new Set();
      const cards = filtered.map(entry => {
        const {row, lesson, title, summary, kind} = entry;
        const category = categories.find(([key]) => key === kind)?.[1];
        if (lesson) {
          listed.add(lesson.id);
          return window.LectureGallery.card({
            id:lesson.id,title,summary,
            href:lessonHref(lesson.id,'',entry.section||''),
            heading:2,query:query.value.trim(),badge:state.completed[lesson.id]?'已讀':'',
            meta:[category,!entry.section && lesson.minutes ? `約 ${lesson.minutes} 分鐘` : '',row.number ? `原課 ${row.number}` : '',row.date].filter(Boolean)
          });
        }
        const links = (row.links || []).filter(link => link.url);
        const activity = !entry.source && row.status === 'blocked';
        const url = activity ? 'docs/source-gaps.html#item-' + encodeURIComponent(row.id) : entry.url || links[0]?.url || course.url;
        const cover = window.LectureGallery.sourceCover(entry.source || row);
        return `<li class="gallery-item"><article class="gallery-card">${window.LectureGallery.coverMarkup(cover,{href:url,title})}<div class="gallery-body"><h2 class="gallery-title"><a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(title)}</a></h2><p class="gallery-summary">${activity ? '查看活動紀錄' : summary || (row.status==='complete'?'開啟原始教材':row.status==='blocked'?'待補原始教材':'講義整理中')}</p><div class="gallery-meta">${[category,row.number,row.date].filter(Boolean).map(text=>`<span>${esc(text)}</span>`).join('')}</div></div></article></li>`;
      });
      document.getElementById('course-row-count').textContent = `${listed.size} 篇講義 · ${filtered.length} 個課程入口`;
      document.getElementById('course-rows').innerHTML = cards.length ? `<ul class="gallery-grid course-row-gallery" aria-label="課程講義">${cards.join('')}</ul>` : '<p class="empty-state">沒有符合這個條件的課程內容。</p>';
      const params = new URLSearchParams();
      if (selectedKind) params.set('kind', selectedKind);
      if (query.value) params.set('q', query.value);
      history.replaceState(null, '', href('course', id) + (params.size ? '?' + params.toString() : ''));
    };
    document.querySelectorAll('[data-course-kind]').forEach(button => button.addEventListener('click', () => { selectedKind = button.dataset.courseKind; update(); }));
    kindSelect.addEventListener('change', () => { selectedKind = kindSelect.value; update(); });
    query.addEventListener('input', () => { clearTimeout(filterTimer); filterTimer = setTimeout(update, 150); });
    document.getElementById('course-row-search').addEventListener('submit', event => { event.preventDefault(); clearTimeout(filterTimer); update(); });
    update();
  }

  let sourceView = {type: 'videos', year: '', course: '', query: '', limit: 80};
  function renderSources(parameters = new URLSearchParams()) {
    sourceView = {type:['videos','materials','courses'].includes(parameters.get('type')) ? parameters.get('type') : 'videos',year:parameters.get('year') || '',course:parameters.get('course') || '',query:parameters.get('q') || '',limit:80};
    renderNavigation('sources'); setBreadcrumbs([{title: '來源'}]);
    const years = unique((catalog.courses || []).map(course => getYear(course)).filter(Boolean)).sort((a, b) => b - a);
    main.innerHTML = `<div class="page"><div class="section-topline"><h1>來源</h1><span class="count">${format((catalog.courses || []).length)} 門課程</span></div><div class="filter-bar"><label>類型<select id="source-type"><option value="videos">影片</option><option value="materials">投影片與素材</option><option value="courses">課程</option></select></label><label>年度<select id="source-year"><option value="">全部年度</option>${years.map(year => `<option value="${year}">${year}</option>`).join('')}</select></label><label>課程<select id="source-course"><option value="">全部課程</option>${[...(catalog.courses || [])].sort(compareCourses).map(course => `<option value="${esc(course.id)}">${esc(course.title || course.id)}</option>`).join('')}</select></label><label>搜尋來源<input id="source-query" type="search" placeholder="名稱或關鍵字…" value="${esc(sourceView.query)}"></label></div><div id="source-results"></div><details class="scope-details"><summary>收錄範圍與整理進度</summary><p>已收錄 ${production.summary?.total || (catalog.videos || []).length} 支影片、${(catalog.materials || []).length} 份素材；${ready.length} 篇主題講義可閱讀。</p><div id="source-scope"></div></details></div>`;
    document.getElementById('source-type').value = sourceView.type;
    document.getElementById('source-year').value = sourceView.year;
    document.getElementById('source-course').value = sourceView.course;
    ['source-type', 'source-year', 'source-course', 'source-query'].forEach(id => document.getElementById(id).addEventListener(id === 'source-query' ? 'input' : 'change', () => {
      sourceView = {type: document.getElementById('source-type').value, year: document.getElementById('source-year').value, course: document.getElementById('source-course').value, query: document.getElementById('source-query').value, limit: 80};
      updateSourceResults();
    }));
    const scope = catalog.scope || {};
    const scopeElement = document.getElementById('source-scope');
    const labels = {description: '', notes: '', note: '', basis: '收錄依據', channel_status: '頻道', coverage: '範圍', last_updated: '更新時間', generated_at: '整理時間'};
    if (typeof scope === 'string') scopeElement.textContent = scope;
    else if (scope.coverage_note) scopeElement.innerHTML = `<p>${esc(scope.coverage_note)}</p>`;
    else {
      const paragraphs = [];
      if (scope.method && /Official/i.test(scope.method)) paragraphs.push('<p>已收錄官方課程頁直接連結的影片與素材，同一影片依 YouTube ID 合併。</p>');
      const statusLabels = {not_yet_enumerated: '頻道影片清單待整理', enumerated: '頻道影片清單已整理', completed: '頻道影片清單已整理', blocked: '頻道影片清單尚未取得', indexed_not_yet_expanded: '播放清單尚待展開'};
      for (const [key, value] of Object.entries(scope)) {
        if (key === 'channel_status') { if (statusLabels[value]) paragraphs.push(`<p>${statusLabels[value]}</p>`); continue; }
        if (Object.hasOwn(labels, key) && (typeof value === 'string' || Array.isArray(value))) paragraphs.push(`<p>${labels[key] ? `${esc(labels[key])}：` : ''}${esc(Array.isArray(value) ? value.join('；') : value)}</p>`);
      }
      scopeElement.innerHTML = paragraphs.join('');
    }
    updateSourceResults();
  }
  function sourceFormat(source) {
    const labels = {pdf:'PDF',ppt:'PPT',pptx:'PPTX',ipynb:'Notebook',notebook:'Notebook','google-slides':'Google Slides','google-doc':'Google Docs',zip:'ZIP'};
    const extension = ((source.url || source.local_path || '').match(/\.(pdf|pptx?|ipynb|zip)(?:[?#]|$)/i) || [])[1]?.toLowerCase();
    return labels[extension] || labels[source.kind] || labels[source.type] || (/^https?:\/\/colab\.research\.google\.com\//i.test(source.url || '') ? 'Notebook' : '');
  }
  function updateSourceResults() {
    let sources = sourceView.type === 'videos' ? [...(catalog.videos || []), ...(catalog.legacy_videos || [])] : catalog[sourceView.type] || [];
    const query = sourceView.query.trim().toLocaleLowerCase();
    sources = sources.filter(source => {
      const courses = sourceView.type === 'courses' ? [source] : sourceCourses(source);
      if (sourceView.year && !courses.some(course => String(getYear(course)) === sourceView.year) && String(getYear(source)) !== sourceView.year) return false;
      if (sourceView.course && !courses.some(course => course.id === sourceView.course)) return false;
      if (!query) return true;
      return [source.display_title, source.title, source.video_id, source.url, ...courses.map(course => course.title)].join(' ').toLocaleLowerCase().includes(query);
    });
    if (sourceView.type === 'courses') sources.sort(compareCourses);
    const target = document.getElementById('source-results');
    target.innerHTML = `<p class="result-count">${format(sources.length)} 筆</p><ul class="gallery-grid source-gallery">${sources.slice(0,sourceView.limit).map(source=>{
      const courses=sourceView.type==='courses'?[source]:sourceCourses(source);
      const related=sourceView.type==='courses' ? lessonsForRows(rowsForCourse(source.id)) : (source.lesson_ids||[]).map(id=>byId.get(id)).filter(Boolean);
      const cover=window.LectureGallery.sourceCover(source,related);
      const pageCount=source.page_count||source.pages||(typeof source.slides==='number'?source.slides:0);
      const url=sourceView.type==='courses'?href('course',source.id):(source.url||(source.video_id?`https://www.youtube.com/watch?v=${source.video_id}`:source.local_path||(related[0] ? lessonHref(related[0].id) : '')));
      const title=source.display_title||source.title||source.video_id||source.id;
      return `<li class="gallery-item"><article class="gallery-card source-card">${window.LectureGallery.coverMarkup(cover,{href:url,title})}<div class="gallery-body"><h2 class="gallery-title">${url?`<a href="${esc(url)}"${url.startsWith('http')?' target="_blank" rel="noopener noreferrer"':''}>${esc(title)}</a>`:esc(title)}</h2><div class="gallery-meta">${[sourceFormat(source),source.year,pageCount?pageCount+' 頁':'',courses.map(course=>courseName(course)).join('／')].filter(Boolean).map(text=>`<span>${esc(text)}</span>`).join('')}</div>${source.local_path?`<div class="source-actions"><a href="${esc(source.local_path)}" target="_blank" rel="noopener">本機檔案</a></div>`:''}${related.length?`<details class="source-related"><summary>相關講義 ${related.length}</summary><ul class="gallery-grid">${related.map(lesson=>window.LectureGallery.card({id:lesson.id,title:lesson.title,href:lessonHref(lesson.id),heading:3})).join('')}</ul></details>`:''}</div></article></li>`;
    }).join('')}</ul>${sources.length>sourceView.limit?'<button class="more-button" id="more-sources">顯示更多</button>':''}${sources.length?'':'<p class="empty-state">沒有相符來源。</p>'}`;
    document.getElementById('more-sources')?.addEventListener('click', () => { sourceView.limit += 80; updateSourceResults(); });
    const parameters = new URLSearchParams();
    for (const key of ['type','year','course','query']) if (sourceView[key] && !(key==='type' && sourceView.type==='videos')) parameters.set(key==='query'?'q':key,sourceView[key]);
    history.replaceState(null, '', '#/sources'+(parameters.size?'?'+parameters.toString():''));
  }

  const progressLabels = {complete: '圖文完成', partial: '部分整理', in_progress: '製作中', pending: '未製作', blocked: '素材待補'};
  const kindLabels = {lecture: '講課', assignment: '作業', tutorial: '助教補充', supplement: '補充教材', 'course-information': '課程說明', live: '直播', 'legacy-video': '舊站影片'};
  let progressView = {mode: 'videos', year: '', course: '', kind: '', status: '', query: '', limit: 60};
  function progressUrl(changes = {}) {
    const values = {...progressView, ...changes};
    const parameters = new URLSearchParams();
    for (const key of ['mode', 'year', 'course', 'kind', 'status', 'query']) {
      if (values[key] && !(key === 'mode' && values[key] === 'videos')) parameters.set(key === 'query' ? 'q' : key, values[key]);
    }
    return '#/progress' + (parameters.size ? '?' + parameters.toString() : '');
  }
  function countProgress(rows) {
    const counts = {total: rows.length, complete: 0, started: 0, unstarted: 0, pending: 0, blocked: 0, remaining: 0};
    for (const row of rows) {
      if (row.status === 'complete') counts.complete++;
      else if (['partial', 'in_progress'].includes(row.status)) counts.started++;
      else { counts.unstarted++; counts[row.status === 'blocked' ? 'blocked' : 'pending']++; }
    }
    counts.remaining = counts.total - counts.complete;
    return counts;
  }
  function progressStats(counts, interactive = false) {
    const unstartedLabel = counts.pending ? (counts.blocked ? '未製作與素材待補' : '未製作') : '素材待補';
    const metrics = [
      ['', counts.total || 0, progressView.mode === 'items' && interactive ? '項課程內容' : '支影片'],
      ['complete', counts.complete || 0, '圖文完成'],
      ['started', counts.started || 0, '部分整理'],
      ['unstarted', counts.unstarted || 0, unstartedLabel],
    ];
    return '<div class="production-stats">' + metrics.map(([status, value, label]) => {
      const body = '<strong>' + format(value) + '</strong><span>' + label + '</span>';
      return interactive ? '<a href="' + esc(progressUrl({status})) + '" class="' + (progressView.status === status ? 'selected' : '') + '"' + (progressView.status === status ? ' aria-current="page"' : '') + '>' + body + '</a>' : '<div>' + body + '</div>';
    }).join('') + '</div>';
  }
  function renderProgress(parameters = new URLSearchParams()) {
    renderNavigation('progress');
    setBreadcrumbs([{title: '製作進度'}]);
    progressView = {
      mode: parameters.get('mode') === 'items' ? 'items' : 'videos',
      year: parameters.get('year') || '', course: parameters.get('course') || '',
      kind: parameters.get('kind') || '', status: parameters.get('status') || '',
      query: parameters.get('q') || '', limit: 60,
    };
    const years = unique((production.courses || []).map(course => course.year).filter(Boolean)).sort((a, b) => b - a);
    const courses = production.courses || [];
    main.innerHTML = '<div class="page production-page"><div class="section-topline"><h1>製作進度</h1><span class="count" id="production-remaining"></span></div>' +
      '<nav class="production-tabs" aria-label="製作項目"><a href="' + esc(progressUrl({mode: 'videos', status: ''})) + '" ' + (progressView.mode === 'videos' ? 'aria-current="page"' : '') + '>影片</a><a href="' + esc(progressUrl({mode: 'items', status: ''})) + '" ' + (progressView.mode === 'items' ? 'aria-current="page"' : '') + '>課程目錄・作業・助教</a></nav>' +
      '<div id="production-stats"></div><details class="production-courses"><summary>各課程進度 <span>' + courses.length + ' 門課</span></summary><ul>' +
      courses.map(course => {
        const counts = course[progressView.mode] || {};
        return '<li><a href="' + esc(progressUrl({course: course.id, year: '', status: '', query: ''})) + '"><span class="production-course-title">' + esc(course.title) + '</span><span class="production-course-count">' + format(counts.complete || 0) + ' 完成<span>／' + format(counts.total || 0) + (progressView.mode === 'videos' ? ' 支' : ' 項') + '</span></span><span class="production-course-remaining">剩 ' + format(counts.remaining || 0) + '</span></a></li>';
      }).join('') + '</ul></details><form class="filter-bar production-filters" id="production-filters" role="search">' +
      '<label>年度<select id="production-year"><option value="">全部年度</option>' + years.map(year => '<option value="' + year + '">' + year + '</option>').join('') + '</select></label>' +
      '<label>課程<select id="production-course"><option value="">全部課程</option>' + courses.map(course => '<option value="' + esc(course.id) + '">' + esc(course.title) + '</option>').join('') + (progressView.mode === 'videos' ? '<option value="__unassigned">頻道其他影片</option>' : '') + '</select></label>' +
      '<label>類型<select id="production-kind"><option value="">全部類型</option>' + Object.entries(kindLabels).map(([value, title]) => '<option value="' + esc(value) + '">' + title + '</option>').join('') + '</select></label>' +
      '<label>狀態<select id="production-status"><option value="">全部狀態</option><option value="remaining">待完成</option><option value="complete">圖文完成</option><option value="started">部分整理與製作中</option><option value="unstarted">未製作與素材待補</option><option value="blocked">素材待補</option></select></label>' +
      '<label class="production-search">搜尋<input id="production-query" type="search" placeholder="影片、課程、作業…" value="' + esc(progressView.query) + '"></label><button type="button" id="production-reset">清除篩選</button></form>' +
      '<div id="production-results"></div><details class="production-scope"><summary>製作狀態與收錄範圍</summary><dl><dt>圖文完成</dt><dd>完整講解已核對，關鍵畫面已放入講義，圖文已覆核。</dd><dt>部分整理</dt><dd>已有對應主題講義，還有原片內容或圖組待補。</dd><dt>未製作</dt><dd>已列入來源清單，尚未編成講義。</dd></dl><p>影片按 YouTube ID 或舊站影片網址去重，同一支影片會列在相關年度課程中。課程目錄保留各年度的講課、作業與助教補充項目。</p>' +
      (production.catalog_scope?.coverage_note ? '<p>' + esc(production.catalog_scope.coverage_note) + '</p>' : '') +
      (production.outline_gaps?.length ? '<ul>' + production.outline_gaps.map(gap => '<li>' + esc(courseById.get(gap.course_id)?.title || gap.course_id || '') + '：' + esc(gap.reason || '') + (gap.source_url ? ' ' + external(gap.source_url, '官方來源') : '') + '</li>').join('') + '</ul>' : '') +
      (production.generated_at ? '<p>更新時間：' + esc(new Date(production.generated_at).toLocaleString('zh-TW', {timeZone: 'Asia/Taipei', hour12: false})) + '</p>' : '') + '</details></div>';
    for (const key of ['year', 'course', 'kind', 'status']) document.getElementById('production-' + key).value = progressView[key];
    const change = () => {
      for (const key of ['year', 'course', 'kind', 'status', 'query']) progressView[key] = document.getElementById('production-' + key).value;
      progressView.limit = 60;
      history.replaceState(null, '', progressUrl());
      updateProgressResults();
    };
    document.getElementById('production-filters').addEventListener('submit', event => { event.preventDefault(); change(); });
    for (const key of ['year', 'course', 'kind', 'status']) document.getElementById('production-' + key).addEventListener('change', change);
    document.getElementById('production-query').addEventListener('input', change);
    document.getElementById('production-reset').addEventListener('click', () => { location.hash = progressUrl({year: '', course: '', kind: '', status: '', query: ''}); });
    updateProgressResults();
  }
  function updateProgressResults() {
    const terms = progressView.query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
    const scoped = (production[progressView.mode] || []).filter(row => {
      if (progressView.year && !(row.years || []).some(year => String(year) === progressView.year)) return false;
      if (progressView.course === '__unassigned' && row.courses?.length) return false;
      if (progressView.course && progressView.course !== '__unassigned' && !row.courses?.includes(progressView.course)) return false;
      if (progressView.kind && !row.categories?.includes(progressView.kind)) return false;
      const text = [row.title, row.id, row.note, row.section, ...(row.courses || []).map(id => courseById.get(id)?.title || id), ...(row.categories || []).map(kind => kindLabels[kind]), ...(row.links || []).map(link => [link.title, link.kind].join(' ')), ...(row.remaining || []), ...(row.ready_lesson_ids || []).map(id => byId.get(id)?.title || '')].join(' ').toLocaleLowerCase();
      return terms.every(term => text.includes(term));
    });
    const counts = countProgress(scoped);
    document.getElementById('production-stats').innerHTML = progressStats(counts, true);
    document.getElementById('production-remaining').textContent = '剩 ' + format(counts.remaining) + (progressView.mode === 'videos' ? ' 支' : ' 項');
    const filtered = scoped.filter(row => {
      const status = progressView.status;
      if (!status) return true;
      if (status === 'remaining') return row.status !== 'complete';
      if (status === 'started') return ['partial', 'in_progress'].includes(row.status);
      if (status === 'unstarted') return ['pending', 'blocked'].includes(row.status);
      return row.status === status;
    });
    const course = courseById.get(progressView.course);
    const target = document.getElementById('production-results');
    target.innerHTML = '<div class="production-results-top"><p class="result-count">' + format(filtered.length) + (progressView.mode === 'videos' ? ' 支影片' : ' 項內容') + '</p>' + (course?.url ? external(course.url, '官方課程頁') : '') + '</div>' +
      '<ul class="gallery-grid production-gallery" aria-label="製作項目">' + filtered.slice(0, progressView.limit).map(row => progressRow(row)).join('') + '</ul>' +
      (filtered.length > progressView.limit ? '<button class="more-button" id="more-production">顯示更多（剩 ' + format(filtered.length - progressView.limit) + '）</button>' : '') +
      (filtered.length ? '' : '<p class="empty-state">' + (progressView.mode === 'items' && !(production.items || []).length ? '課程目錄尚未建置。' : '沒有符合篩選的項目。') + '</p>');
    document.getElementById('more-production')?.addEventListener('click', () => { progressView.limit += 60; updateProgressResults(); });
  }
  function progressRow(row) {
    const item = progressView.mode === 'items';
    const availableLessons = (row.ready_lesson_ids || []).map(id => byId.get(id)).filter(Boolean);
    const courses = (row.courses || []).map(id => courseById.get(id)).filter(Boolean);
    const category = (row.categories || []).map(kind => kindLabels[kind] || kind).join('・');
    const actions = [];
    if (row.url) actions.push(external(row.url, item ? '官方課程頁' : '原片'));
    for (const lesson of availableLessons) actions.push('<a href="' + lessonHref(lesson.id, '', row.lesson_sections?.[lesson.id] || '') + '">' + esc(lesson.title) + '</a>');
    let details = '';
    if (item) {
      const resourceLinks = (row.links || []).map(link => external(link.url, link.title || link.kind || '教材'));
      const genericRemaining = ['尚未編寫講義', '完整資料待核對', '圖文待覆核'];
      const specificRemaining = (row.remaining || []).filter(reason => !genericRemaining.includes(reason));
      const remaining = specificRemaining.length ? specificRemaining : (row.remaining || []);
      const note = remaining.reduce((text, reason) => text.replace(reason, ''), row.note || '').trim();
      details = (note ? '<p>' + esc(note) + '</p>' : '') +
        (row.availability === 'no-public-link' && !specificRemaining.length ? '<p>官方頁面尚未提供公開連結。</p>' : '') +
        (resourceLinks.length ? '<ul class="production-resources">' + resourceLinks.map(link => '<li>' + link + '</li>').join('') + '</ul>' : '') +
        (remaining.length ? '<p class="production-next">' + esc(remaining.join('；')) + '</p>' : '');
    } else {
      details = '<dl class="production-evidence"><dt>原始字幕</dt><dd>' + (row.subtitle_available ? '已取得' : row.subtitle_status === 'no_public_subtitle' ? '無公開字幕' : '尚未取得') + '</dd>' + (row.local_asr_available ? '<dt>本機轉錄</dt><dd>已取得</dd>' : '') + '<dt>完整講解</dt><dd>' + (row.source_complete ? '已核對' : '待核對') + '</dd><dt>講義內原片圖</dt><dd>' + format(row.frame_count || 0) + ' 張</dd><dt>圖文覆核</dt><dd>' + (row.reviewed ? '已覆核' : '待覆核') + '</dd></dl>' +
        (row.note ? '<p>' + esc(row.note) + '</p>' : '') +
        (row.remaining?.length ? '<p class="production-next">' + esc(row.remaining.join('；')) + '</p>' : '');
    }
    const url = availableLessons[0] ? lessonHref(availableLessons[0].id,'',row.lesson_sections?.[availableLessons[0].id] || '') : row.url || row.links?.find(link=>link.url)?.url || '';
    const cover = window.LectureGallery.sourceCover(row,availableLessons);
    return '<li class="gallery-item" data-production-id="' + esc(row.id) + '"><article class="gallery-card production-card">' + window.LectureGallery.coverMarkup(cover,{href:url,title}) + '<div class="gallery-body"><div class="production-row-head"><h2 class="gallery-title">' + (url ? '<a href="' + esc(url) + '"' + (/^https?:/.test(url) ? ' target="_blank" rel="noopener noreferrer"' : '') + '>' + esc(row.title) + '</a>' : esc(row.title)) + '</h2><span class="production-status is-' + esc(row.status) + '">' + esc(progressLabels[row.status] || row.status) + '</span></div>' +
      '<div class="production-row-meta"><span>' + esc(category) + '</span>' + (courses.length ? courses.map(course => '<a href="' + esc(progressUrl({course: course.id, year: '', query: ''})) + '">' + esc(course.title) + '</a>').join('') : '<span>頻道其他影片</span>') + '</div>' +
      (actions.length ? '<div class="production-row-actions">' + actions.join('') + '</div>' : '') +
      (details ? '<details class="production-row-details"><summary>' + (item ? '教材與連結' : '素材與待補內容') + '</summary>' + details + '</details>' : '') + '</div></article></li>';
  }

  function sectionHtml(section, unit) {
    const fragment=unit?.sectionFragments?.find(fragment=>fragment.sectionId===section.id);
    if(fragment)return fragment.html;
    const range=unit?.sectionRanges?.find(range=>range.sectionId===section.id);
    if(!range)return section.html||'';
    const template=document.createElement('template');template.innerHTML=section.html||'';
    const nodes=Array.from(template.content.childNodes).filter(node=>node.nodeType===1||(node.nodeType===3&&node.textContent.trim()));
    const output=document.createElement('div');
    for(const node of nodes.slice(range.start,range.end))output.appendChild(node.cloneNode(true));
    return output.innerHTML;
  }
  function masteryText(lesson, unitId = currentLesson?.id === lesson.id ? currentUnitId : '') {
    const unit = unitId && engine.unitsFor(lesson).find(item => item.id === unitId);
    const scoped = unit ? {...lesson, exercises: unit.exerciseIndices.map(index => lesson.exercises?.[index]).filter(Boolean)} : lesson;
    const summary = unit && !scoped.exercises.length
      ? {total: 0, answered: 0, correct: 0, mastered: 0}
      : engine.lessonMastery(state, scoped);
    return `${unit ? '本單元' : '全篇'}已答 ${summary.answered}/${summary.total} · 最近答對 ${summary.correct} · 跨日答對 ${summary.mastered}`;
  }
  function mathIn(root) {
    if (window.renderMathInElement) window.renderMathInElement(root, {
      delimiters: [{left:'$$',right:'$$',display:true},{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false}],
      throwOnError:false, strict:'ignore'
    });
    focusScrollableContent(root);
  }
  function answerMarkup(lesson, exercise, record) {
    if (!record) return '';
    const explanation = exercise.option_explanations?.[Number(record.selected)] || exercise.explanation || '';
    const sectionId = exercise.section_id || exercise.section || '';
    const validSection = lesson.sections?.some(section => section.id === sectionId);
    const unit = currentLesson?.id === lesson.id && currentUnitId && engine.unitsFor(lesson).find(item => item.id === currentUnitId);
    const targetSection = unit && !unit.sectionIds.includes(sectionId) ? '' : sectionId;
    const readingHref = unit ? unitHref(lesson.id,unit.id,currentRouteId,targetSection) : lessonHref(lesson.id,currentRouteId,sectionId);
    return `<div class="quiz-feedback ${record.correct ? 'correct' : 'incorrect'}"><p><strong>${record.correct ? '答對了。' : `正確答案：${esc(exercise.options[exercise.answer])}。`}</strong> ${esc(explanation).replace(/\r?\n/g,'<br>')}</p>${validSection ? `<a href="${readingHref}"${targetSection ? ` data-scroll="${esc(targetSection)}"` : ''}>${unit && !targetSection ? '回到本單元' : '回到相關段落'}</a>` : ''}</div><p class="quiz-saved">已作答 ${record.history.length} 次 · 下次複習 ${esc(record.due)}</p>`;
  }
  function quizHistoryItems(exercise, record) {
    return record.history.slice(-8).reverse().map(attempt => `<li>${displayDate(attempt.at)} · ${attempt.correct ? '答對' : '答錯'} · ${esc(exercise.options[attempt.selected])}</li>`).join('');
  }
  function renderQuizRecord(container, lesson, exercise, record, saved = true) {
    const pending = container.dataset.quizPending === 'true';
    if (!pending) container.querySelectorAll('.quiz-options input').forEach(input => {
      input.checked = record?.selected === Number(input.value);
    });
    const answer = container.querySelector('.quiz-answer');
    answer.innerHTML = pending ? '' : answerMarkup(lesson,exercise,record) + (saved ? '' : '<p class="save-error">本次尚未儲存，請到我的筆記匯出。</p>');
    container.querySelector('[data-check-quiz]').textContent = record && !pending ? '再次作答' : '送出答案';
    let history = container.querySelector('.quiz-history');
    if (record) {
      if (!history) {
        container.insertAdjacentHTML('beforeend','<details class="quiz-history"><summary></summary><ol></ol></details>');
        history = container.querySelector('.quiz-history');
      }
      history.querySelector('summary').textContent = `作答紀錄（${record.history.length} 次）`;
      history.querySelector('ol').innerHTML = quizHistoryItems(exercise,record);
    } else if (history) history.remove();
    if (record && !pending) mathIn(answer);
  }
  function syncQuizUI(previousAttempts) {
    if (!currentLesson) return;
    main.querySelectorAll('.quiz[data-quiz]').forEach(container => {
      const exercise = currentLesson.exercises?.[Number(container.dataset.quiz)];
      if (!exercise) return;
      const key = engine.quizKey(currentLesson.id,exercise), record = state.attempts[key];
      if (JSON.stringify(previousAttempts[key]) !== JSON.stringify(record)) renderQuizRecord(container,currentLesson,exercise,record);
    });
    main.querySelectorAll('[data-mastery-stat]').forEach(element => element.textContent = masteryText(currentLesson));
  }
  function practiceLesson(preferredId = state.lastLesson) {
    const preferred = byId.get(preferredId);
    const available = lesson => lesson && (Array.isArray(lesson.exercises) ? lesson.exercises.length > 0 : lesson.exerciseCount > 0);
    if (available(preferred)) return preferred;
    return [...(preferred?.related || []), ...(preferred?.prerequisites || [])].map(id => byId.get(id)).find(available)
      || (preferred && ready.find(lesson => subjectOf(lesson) === subjectOf(preferred) && available(lesson)))
      || coreLessons(state.preferences.route || 'foundations').find(available)
      || ready.find(available);
  }
  function quizOptionOrder(lesson, exercise) {
    const key = engine.quizKey(lesson.id, exercise);
    const attempt = engine.day() + ':' + (state.attempts[key]?.history.length || 0);
    const storageId = 'hylee-quiz-order:' + key;
    let previous;
    try { previous = JSON.parse(sessionStorage.getItem(storageId) || 'null'); } catch {}
    if (previous?.attempt === attempt && previous.order?.length === exercise.options.length) return previous.order;
    const order = exercise.options.map((_, index) => index);
    for (let index = order.length - 1; index > 0; index--) {
      const swap = Math.floor(Math.random() * (index + 1));
      [order[index], order[swap]] = [order[swap], order[index]];
    }
    if (order.length > 1 && previous?.order?.every((value, index) => value === order[index])) order.push(order.shift());
    try { sessionStorage.setItem(storageId, JSON.stringify({attempt, order})); } catch {}
    return order;
  }
  function quizMarkup(lesson, index, fresh = false, standalone = false, number = index + 1) {
    const exercise = lesson.exercises[index];
    if (!exercise || !Array.isArray(exercise.options)) return '';
    const record = state.attempts[engine.quizKey(lesson.id, exercise)];
    return `<div class="quiz" data-quiz="${index}" role="group" aria-labelledby="quiz-question-${index}"><${standalone ? 'h1' : 'h3'} id="quiz-question-${index}"${standalone ? ' class="practice-question"' : ''}>${number}. ${esc(exercise.question)}</${standalone ? 'h1' : 'h3'}><div class="quiz-options">${quizOptionOrder(lesson,exercise).map(i => `<label><input type="radio" name="quiz-${index}" value="${i}"${!fresh && record?.selected === i ? ' checked' : ''}><span>${esc(exercise.options[i])}</span></label>`).join('')}</div><button data-check-quiz="${index}">${record && !fresh ? '再次作答' : '送出答案'}</button><div class="quiz-answer" aria-live="polite">${!fresh ? answerMarkup(lesson,exercise,record) : ''}</div>${record ? `<details class="quiz-history"><summary>作答紀錄（${record.history.length} 次）</summary><ol>${quizHistoryItems(exercise,record)}</ol></details>` : ''}</div>`;
  }
  function installReaderTools(lesson, units, activeUnit) {
    const header = main.querySelector('.reader-header');
    const practice = practiceLesson(lesson.id);
    const practiceIndices = activeUnit ? activeUnit.exerciseIndices : (lesson.exercises || []).map((_,index) => index);
    const primarySources = sourceLinks(lesson);
    const sectionTitles=new Set((lesson.sections||[]).map(section=>section.title));
    const objectives=(activeUnit ? activeUnit.objectives||[] : lesson.learning_objectives||[])
      .filter(objective=>objective!==activeUnit?.title&&!sectionTitles.has(objective));
    header.querySelector('.reading-meta').innerHTML = `${lesson.origin === 'original-extension' ? '<span>原創延伸講義</span>' : ''}<span>${activeUnit ? `本單元約 ${activeUnit.minutes} 分鐘` : `全文約 ${lesson.minutes} 分鐘`}</span><span>${esc(lesson.level || '')}</span><span data-mastery-stat>${masteryText(lesson)}</span>${primarySources ? `<details class="reader-sources"><summary>原始教材</summary><div class="source-links">${primarySources}</div></details>` : ''}`;
    header.insertAdjacentHTML('beforeend', `<div class="unit-toolbar"><label class="sr-only" for="unit-select">閱讀單元</label><select id="unit-select"><option value="">完整講義 · ${units.length} 個單元</option>${units.map((unit,index) => `<option value="${esc(unit.id)}"${activeUnit?.id === unit.id ? ' selected' : ''}>${index+1}/${units.length} ${esc(unit.title)} · ${unit.minutes} 分${engine.unitDone(state,lesson.id,unit.id) ? ' ✓' : ''}</option>`).join('')}</select>${activeUnit ? `<a href="${lessonHref(lesson.id,currentRouteId,activeUnit.sectionIds[0] || '')}">完整講義</a>` : units.length ? `<a href="${unitHref(lesson.id,(units.find(unit=>!engine.unitDone(state,lesson.id,unit.id))||units[0]).id,currentRouteId)}">分次閱讀</a>` : ''}${practiceIndices.length ? `<a href="${practiceHref(lesson.id,practiceIndices[0],'new',{unitId:activeUnit?.id || '',routeId:currentRouteId})}">練習</a>` : activeUnit ? '<span>本單元為閱讀活動</span>' : `<span>本篇為心得活動</span>${practice ? `<a href="${practiceHref(practice.id,0,'new')}" title="${esc(practice.title)}">相關練習</a>` : ''}`}</div>${objectives.length ? `<ul class="unit-objectives">${objectives.map(objective=>`<li>${esc(objective)}</li>`).join('')}</ul>` : ''}`);
    if(activeUnit?.taskHtml)header.insertAdjacentHTML('afterend',`<div class="unit-task">${activeUnit.taskHtml}</div>`);
    document.getElementById('unit-select').addEventListener('change', event => {
      location.hash = event.target.value ? unitHref(lesson.id,event.target.value,currentRouteId) : lessonHref(lesson.id,currentRouteId);
    });
    state.sectionLabels = state.sectionLabels || {};
    for (const section of main.querySelectorAll('.reader > section[data-section]:not(#section-exercises)')) {
      const id = section.dataset.section;
      const title = section.querySelector('h2');
      if (!title) continue;
      state.sectionLabels[engine.sectionKey(lesson.id,id)] = title.textContent;
      const heading = document.createElement('div'); heading.className = 'section-heading';
      title.before(heading); heading.appendChild(title);
      const key = engine.sectionKey(lesson.id,id);
      const active = state.bookmarks[key]?.active;
      const note = state.sectionNotes[key] || '';
      heading.insertAdjacentHTML('beforeend', `<div class="section-tools"><button data-bookmark="${esc(id)}" aria-label="${active ? '取消書籤' : '加入書籤'}：${esc(title.textContent)}" aria-pressed="${Boolean(active)}" title="段落書籤">${active ? '★' : '☆'}</button><button data-section-note="${esc(id)}" aria-expanded="${Boolean(note)}" aria-controls="note-${esc(id)}">筆記${note ? ' •' : ''}</button></div>`);
      const content = document.createElement('div'); content.className='section-content';
      while (heading.nextSibling) content.appendChild(heading.nextSibling);
      section.appendChild(content);
      section.insertAdjacentHTML('beforeend', `<div class="section-note" id="note-${esc(id)}"${note ? '' : ' hidden'}><label for="note-text-${esc(id)}">${esc(title.textContent)} — 我的筆記</label><textarea id="note-text-${esc(id)}" data-note-section="${esc(id)}" placeholder="寫下這一段的理解或問題…">${esc(note)}</textarea><span class="note-status" role="status"></span></div>`);
      applyHighlights(content,(state.highlights[key]||[]).filter(quote=>!quote.deleted));
    }
    main.insertAdjacentHTML('beforeend','<button id="save-highlight" class="selection-action" hidden>標記選取文字</button>');
    document.getElementById('save-highlight').addEventListener('pointerdown', event=>event.preventDefault());
    if (activeUnit) {
      const next = units[units.findIndex(unit=>unit.id===activeUnit.id)+1];
      const pager = main.querySelector('.lesson-pagination');
      pager.setAttribute('aria-label','下一個閱讀單元');
      pager.innerHTML = next ? window.LectureGallery.list([lessonCard(lesson,currentRouteId,{title:next.title,summary:(next.objectives||[]).join('；'),href:unitHref(lesson.id,next.id,currentRouteId),heading:3,badge:'下一單元',meta:[`約 ${next.minutes} 分鐘`]})],{label:'下一個閱讀單元',className:'reader-gallery'}) : '';
    }
    main.querySelectorAll('.quiz-answer').forEach(mathIn);
  }
  function applyHighlights(root, quotes) {
    for (const quote of quotes) {
      if(!quote.text)continue;
      const walker=document.createTreeWalker(root,NodeFilter.SHOW_TEXT,{acceptNode(node){return node.parentElement.closest('mark,script,style,textarea,.katex,.section-tools')?NodeFilter.FILTER_REJECT:NodeFilter.FILTER_ACCEPT;}});
      const nodes=[];let text='',node,lastBlock=null;
      while((node=walker.nextNode())) {
        const block=node.parentElement.closest('p,li,div,h1,h2,h3,h4,h5,h6,td,th,pre,blockquote,figcaption,summary');
        if(lastBlock&&block!==lastBlock&&text&&!/\s$/.test(text))text+=' ';
        nodes.push({node,start:text.length,end:text.length+node.textContent.length});text+=node.textContent;lastBlock=block;
      }
      let normalized='';const positions=[];
      for(let index=0;index<text.length;index++) {
        const character=/\s/.test(text[index])?' ':text[index];
        if(character===' '&&normalized.endsWith(' '))continue;
        normalized+=character;positions.push(index);
      }
      const needle=quote.text.replace(/\s+/g,' ').trim(),at=normalized.indexOf(needle);
      if(at<0)continue;
      const start=positions[at],end=positions[at+needle.length-1]+1;
      for(const item of nodes.filter(item=>item.end>start&&item.start<end).reverse()) {
        const from=Math.max(0,start-item.start),to=Math.min(item.node.textContent.length,end-item.start);
        if(from>=to)continue;
        const range=document.createRange();range.setStart(item.node,from);range.setEnd(item.node,to);
        const mark=document.createElement('mark');mark.className='saved-highlight';mark.title='已存到我的筆記';range.surroundContents(mark);
      }
    }
  }
  function selectedQuote() {
    if (!isReading || !currentLesson) return null;
    const selection = window.getSelection();
    if (!selection || selection.isCollapsed || !selection.rangeCount) return null;
    const range=selection.getRangeAt(0), start=range.startContainer.nodeType===3?range.startContainer.parentElement:range.startContainer;
    const end=range.endContainer.nodeType===3?range.endContainer.parentElement:range.endContainer;
    const section=start.closest?.('section[data-section]');
    if (!section || section.dataset.section === 'exercises' || section !== end.closest?.('section[data-section]') || !start.closest('.section-content') || !end.closest('.section-content')) return null;
    const text=selection.toString().trim();
    return text ? {lessonId:currentLesson.id,sectionId:section.dataset.section,text,range:range.cloneRange()} : null;
  }
  function reviewRecords(view='due') {
    const records=Object.values(state.attempts).filter(record=>byId.has(record.lessonId));
    if(view==='due') return engine.dueReviews(state,lessons);
    if(view==='weak') return records.filter(record=>!record.correct).sort((a,b)=>b.lastAnsweredAt.localeCompare(a.lastAnsweredAt));
    return records.sort((a,b)=>b.lastAnsweredAt.localeCompare(a.lastAnsweredAt));
  }
  async function renderReview(parameters = new URLSearchParams()) {
    const revision = renderRevision, expected = location.hash;
    const lesson = practiceLesson();
    if (lesson && !Array.isArray(lesson.exercises)) main.innerHTML = '<div class="page"><h1>練習與複習</h1><p role="status">準備練習題…</p></div>';
    await Promise.all([lesson ? ensureLesson(lesson.id) : Promise.resolve(), ensureMath()]);
    if (revision !== renderRevision || location.hash !== expected) return;
    renderNavigation('review'); setBreadcrumbs([{title:'練習與複習'}]);
    const view=['due','weak','all'].includes(parameters.get('view')) ? parameters.get('view') : 'due';
    const records=reviewRecords(view), all=reviewRecords('all'), due=reviewRecords('due'), weak=reviewRecords('weak');
    if (!lesson) {
      main.innerHTML = '<div class="page"><h1>練習與複習</h1><p>先選一篇講義開始學習。</p><a class="button-link" href="#/topics">瀏覽講義</a></div>';
      return;
    }
    const future=all.filter(record=>record.due>engine.day()).sort((a,b)=>a.due.localeCompare(b.due))[0];
    const nextUnanswered=(lesson.exercises||[]).findIndex(exercise=>!state.attempts[engine.quizKey(lesson.id,exercise)]);
    main.innerHTML=`<div class="page review-page"><header class="today-header"><h1>練習與複習</h1><a class="button-link" href="${practiceHref(lesson.id,Math.max(0,nextUnanswered),'new')}">${lesson.id === state.lastLesson ? '練習目前講義' : '練習相關講義'} ${icon('right')}</a></header><nav class="view-tabs" aria-label="題目篩選">${[['due','今日到期',due.length],['weak','待加強',weak.length],['all','所有紀錄',all.length]].map(([id,title,count])=>`<a href="#/review?view=${id}"${id===view?' aria-current="page"':''}>${title} <span>${count}</span></a>`).join('')}</nav>${records.length ? `${window.LectureGallery.list(records.map(record=>({id:record.lessonId,title:record.question,href:practiceHref(record.lessonId,record.exerciseIndex,view),summary:byId.get(record.lessonId).title,meta:[record.correct?'上次答對':'上次答錯',`${record.history.length} 次作答`],badge:record.due<=engine.day()?'已到期':record.due})),{label:'複習題目'})}` : `<div class="empty-state"><p>${view==='weak'?'目前沒有待加強的題目。':view==='all'?'完成第一題，就會建立作答與複習紀錄。':'今天沒有到期題目。'}${view==='due'&&future?`下次複習：${esc(future.due)}。`:''}</p><a class="button-link button-primary" href="${practiceHref(lesson.id,Math.max(0,nextUnanswered),'new')}">開始練習</a></div>`}<details class="review-schedule"><summary>複習怎麼安排</summary><p>第一次作答後，隔天再回想。到期日答對後，間隔依序為 3、7、14、30、60 天；答錯會排到明天。同一天重答會留下紀錄，間隔維持不變。</p><p>「跨日答對」表示至少兩個到期日回想正確。閱讀進度與答題紀錄各自保存。</p></details></div>`;
    mathIn(main);
  }
  function renderPractice(id, parameters) {
    const lesson = byId.get(id), view = parameters.get('view') || 'new';
    const activeUnit = lesson && view === 'new' ? engine.unitsFor(lesson).find(unit => unit.id === parameters.get('unit')) : null;
    const routeId = view === 'new' && routeDefs.some(route => route.id === parameters.get('route') && (route.lessonIds.includes(id) || engine.prerequisiteOrder(lessons,route.lessonIds).ids.includes(id))) ? parameters.get('route') : '';
    const readingHref = activeUnit ? unitHref(id,activeUnit.id,routeId) : lessonHref(id,routeId);
    if (!lesson?.exercises?.length) {
      const related = practiceLesson(id);
      renderNavigation('review'); setBreadcrumbs([{title:'練習與複習',url:'#/review'},{title:lesson?.title || '選擇練習'}]);
      main.innerHTML = `<div class="page practice-page"><h1>${lesson ? '這篇是心得活動' : '選擇練習講義'}</h1>${lesson ? `<p>${esc(lesson.title)}</p><a class="button-link" href="${readingHref}">閱讀與寫心得</a>` : ''}${related ? `<p>接著練習：${esc(related.title)}</p><a class="button-link button-primary" href="${practiceHref(related.id,0,'new')}">開始相關練習 ${icon('right')}</a>` : '<a class="button-link" href="#/topics">瀏覽講義</a>'}</div>`;
      return;
    }
    const exerciseIndices = activeUnit ? activeUnit.exerciseIndices.filter(index => lesson.exercises[index]) : lesson.exercises.map((_,index) => index);
    if (!exerciseIndices.length) {
      renderNavigation('review'); setBreadcrumbs([{title:'練習與複習',url:'#/review'},{title:activeUnit.title}]);
      main.innerHTML = `<div class="page practice-page"><h1>本單元為閱讀活動</h1><p>${esc(activeUnit.title)}</p><a class="button-link" href="${readingHref}">回到本單元</a></div>`;
      return;
    }
    const requested = Number(parameters.get('exercise') || 0);
    const index = exerciseIndices.includes(requested) ? requested : exerciseIndices[0];
    const position = exerciseIndices.indexOf(index), exercise = lesson.exercises[index];
    currentLesson = lesson; currentRouteId = routeId; currentUnitId = activeUnit?.id || ''; isReading = false;
    renderNavigation('review'); setBreadcrumbs([{title:'練習與複習',url:'#/review'},{title:activeUnit?.title || lesson.title}]);
    const queue = view === 'new' ? [] : reviewRecords(view);
    const queueIndex = queue.findIndex(record => record.key === engine.quizKey(id,exercise));
    const next = queue[queueIndex + 1], nextIndex = exerciseIndices[position + 1];
    const hasNext = view === 'new' ? nextIndex !== undefined : Boolean(next);
    const context = {unitId: activeUnit?.id || '', routeId};
    const nextHref = view === 'new'
      ? (hasNext ? practiceHref(id,nextIndex,'new',context) : activeUnit ? readingHref : '#/review')
      : next ? practiceHref(next.lessonId,next.exerciseIndex,view) : '#/review';
    const backHref = view === 'new' ? readingHref : lessonHref(id,'',exercise.section_id || exercise.section || '');
    main.innerHTML = `<div class="page practice-page"><header class="practice-header"><a href="${backHref}">${esc(activeUnit?.title || lesson.title)}</a><span>${activeUnit ? '本單元 ' : ''}${position+1} / ${exerciseIndices.length}</span></header><article class="reader">${quizMarkup(lesson,index,true,true,position+1)}</article><nav class="practice-pager"><a href="${activeUnit ? readingHref : '#/review'}">${activeUnit ? '回到本單元' : '回到複習清單'}</a><a class="button-link" href="${nextHref}">${hasNext ? '下一題' : activeUnit ? '完成單元練習' : '完成這輪複習'} ${icon('right')}</a></nav><p class="result-count" data-mastery-stat>${masteryText(lesson)}</p></div>`;
    mathIn(main);
  }
  function challengeNumericResult(challenge,values={}) {
    const p=challenge.memoryBudget;
    if(challenge.id!=='local-llm-memory'||!p)return null;
    const gib=2**30,weights=bits=>p.parameters*bits/8;
    const perToken=(heads,batch,bytes)=>2*p.layers*heads*p.headDimension*bytes*batch;
    const total=(heads,batch,context)=>(weights(p.weightBits)+perToken(heads,batch,p.kvBytes)*context)/gib+p.reservedGiB;
    const maxContext=(bits,bytes)=>Math.max(0,Math.floor(((p.capacityGiB-p.reservedGiB)*gib-weights(bits))/perToken(8,1,bytes)));
    const fields=[
      {id:'total_gqa',label:'8 KV heads · batch 1 · context 4096',unit:'GiB',answer:total(8,1,4096),tolerance:0.0000005,hint:'總預算包含權重、KV cache 與預留空間。這列 KV bytes = 2×'+p.layers+'×8×'+p.headDimension+'×'+p.kvBytes+'×4096×1；與權重 bytes 相加後除以 2³⁰，再加 '+p.reservedGiB+' GiB。'},
      {id:'total_mha',label:'32 KV heads · batch 4 · context 16384',unit:'GiB',answer:total(32,4,16384),tolerance:0.0000005,hint:'這列 KV heads 與 batch 都變大：KV bytes = 2×'+p.layers+'×32×'+p.headDimension+'×'+p.kvBytes+'×16384×4。換成 GiB 後仍需加上權重與 '+p.reservedGiB+' GiB 預留。'},
      {id:'context_base',label:'原設定最大 context',unit:'tokens',answer:maxContext(p.weightBits,p.kvBytes),integer:true,hint:'先從 '+p.capacityGiB+' GiB 扣除 '+p.reservedGiB+' GiB 預留與 '+p.parameters+'×'+p.weightBits+'/8 bytes 權重，再除以每 token 的 2×'+p.layers+'×8×'+p.headDimension+'×'+p.kvBytes+' bytes，最後向下取整。'},
      {id:'context_weights8',label:'僅權重改為 8-bit',unit:'tokens',answer:maxContext(8,p.kvBytes),integer:true,hint:'只把權重改成 '+p.parameters+'×8/8 bytes；KV 仍每元素 '+p.kvBytes+' bytes。用剩餘 byte 預算除以每 token 的 KV bytes，最後向下取整。'},
      {id:'context_kv1',label:'僅 KV 改為 1 byte',unit:'tokens',answer:maxContext(p.weightBits,1),integer:true,hint:'權重維持 '+p.weightBits+'-bit，只將 KV 每元素改為 1 byte。從原始 byte 預算重新計算，最後才向下取整，保留取整前的餘量。'}
    ];
    const results=fields.map(field=>{
      const value=window.ReasoningLab.parseNumber(values[field.id],field);
      const correct=value!==null&&(field.integer?Number.isInteger(value)&&value===field.answer:Math.abs(value-field.answer)<=field.tolerance+1e-12);
      return {...field,value,correct};
    });
    return {parameters:p,results,count:results.filter(field=>field.correct).length,total:fields.length};
  }
  function challengeNumericFeedback(result,checked) {
    if(!result||!checked)return '';
    return '<strong>'+result.count+'/'+result.total+' 數值通過。</strong> '+(result.count===result.total?'兩列總預算與三個受控設定都一致。':result.results.filter(field=>!field.correct).map(field=>'<p><strong>'+esc(field.label)+'（'+esc(field.unit)+'）：</strong> '+(field.value===null?'請填入有效數值，可用小數、分數或全形數字。':field.integer&&!Number.isInteger(field.value)?'請填入整數 token。':'')+esc(field.hint)+'</p>').join(''));
  }
  function challengeNumericSummary(challenge,record) {
    const result=challengeNumericResult(challenge,record.numericCheck?.values);
    if(!result)return '';
    return ' · 數值 '+(record.numericCheck?.checked?result.count+'/'+result.total:record.numericCheck?.attempts?'待復驗':'未核對');
  }
  function challengeNumericMarkup(challenge,record) {
    const numeric=record.numericCheck||{},result=challengeNumericResult(challenge,numeric.values);
    if(!result)return '';
    const p=result.parameters,checked=Boolean(numeric.checked);
    return '<div class="challenge-numeric"><h3>數值核對</h3><p>'+p.parameters.toLocaleString('en-US')+' 個參數 · '+p.layers+' 層 · head dimension '+p.headDimension+' · '+p.weightBits+'-bit 權重 · KV 每元素 '+p.kvBytes+' bytes · 容量 '+p.capacityGiB+' GiB。</p><p>兩列總 GiB 均含 '+p.reservedGiB+' GiB 預留；三個最大 context 固定 8 KV heads、batch 1，每次只改欄位指定的條件。</p><div class="reasoning-fields challenge-numeric-fields">'+result.results.map(field=>'<div class="reasoning-field"><label for="challenge-number-'+field.id+'">'+esc(field.label)+' <span>('+esc(field.unit)+')</span></label><input id="challenge-number-'+field.id+'" data-challenge-number="'+field.id+'" type="text" inputmode="'+(field.integer?'numeric':'decimal')+'" autocomplete="off" spellcheck="false" aria-describedby="challenge-number-help-'+field.id+'" aria-invalid="'+(checked&&!field.correct)+'" value="'+esc(numeric.values?.[field.id]??'')+'"><small id="challenge-number-help-'+field.id+'">'+(field.integer?'整數 tokens，需完全相同':'可保留 6 位小數 · 誤差 ≤ '+field.tolerance+' GiB')+'</small></div>').join('')+'</div><button type="button" class="button-link button-primary" data-challenge-verify>核對數值</button><div class="reasoning-feedback '+(checked?(result.count===result.total?'is-correct':'is-retry'):'')+'" data-challenge-feedback role="status" aria-live="polite">'+challengeNumericFeedback(result,checked)+'</div></div>';
  }
  async function renderChallenges(parameters=new URLSearchParams()) {
    renderNavigation('map');setBreadcrumbs([{title:'實作挑戰'}]);
    const revision=renderRevision;
    if(!window.SKILL_CHALLENGES){main.innerHTML='<div class="page"><h1>實作挑戰</h1><p role="status">載入題目…</p></div>';await ensureData('data/skill-challenges.js');if(revision!==renderRevision)return;}
    const routeId=parameters.get('route')||'';
    const caseId=parameters.get('case')||'';
    const challenges=window.SKILL_CHALLENGES.filter(item=>(!routeId||item.routeId===routeId)&&(!caseId||item.id===caseId));
    if(!caseId){
      main.innerHTML=`<div class="page challenges-page"><div class="section-topline"><h1>實作挑戰</h1><div class="inline-actions"><a href="#/reasoning${routeId?'?route='+encodeURIComponent(routeId):''}">推理實驗</a><label class="sr-only" for="challenge-route">挑戰路線</label><select id="challenge-route"><option value="">全部路線</option>${Object.keys(routeGuides).map(id=>`<option value="${id}"${id===routeId?' selected':''}>${esc(routeGuides[id].title)}</option>`).join('')}</select></div></div>${window.LectureGallery.list(challenges.map(challenge=>({id:challenge.lessonIds[0],title:challenge.title,summary:challenge.prompt,href:'#/challenges?case='+encodeURIComponent(challenge.id),meta:[`${challenge.minutes} 分鐘`,{code:'程式',math:'推導',experiment:'實驗'}[challenge.type]||challenge.type],badge:window.ChallengeChecks.summary(challenge,state.challenges?.[challenge.id]||{})})),{label:'實作挑戰'})}</div>`;
      document.getElementById('challenge-route').addEventListener('change',event=>location.hash='/challenges'+(event.target.value?'?route='+encodeURIComponent(event.target.value):''));
      return;
    }
    if(!challenges.length){main.innerHTML='<div class="page"><h1>選擇實作挑戰</h1><a href="#/challenges">返回挑戰圖庫</a></div>';return;}

    main.innerHTML=`<div class="page challenges-page"><div class="section-topline"><h1>實作挑戰</h1><a href="#/challenges">全部挑戰</a><label class="sr-only" for="challenge-route">挑戰路線</label><select id="challenge-route"><option value="">全部路線</option>${Object.keys(routeGuides).map(id=>`<option value="${id}"${id===routeId?' selected':''}>${esc(routeGuides[id].title)}</option>`).join('')}</select></div>${challenges.map(challenge=>{
      const record=state.challenges?.[challenge.id]||{checks:[],evidence:''};
      const score=challenge.rubric.filter(item=>record.checks.includes(item.label)).reduce((sum,item)=>sum+item.points,0);
      const total=challenge.rubric.reduce((sum,item)=>sum+item.points,0);
      return `<article class="challenge" data-challenge="${esc(challenge.id)}"><div class="challenge-heading"><h2>${esc(challenge.title)}</h2><span>${esc({code:'程式',math:'推導',experiment:'實驗'}[challenge.type]||challenge.type)} · ${challenge.minutes} 分</span></div><p>${esc(challenge.prompt)}</p><ol>${challenge.steps.map(step=>`<li>${esc(step)}</li>`).join('')}</ol><h3>交付成果</h3><ul>${challenge.deliverables.map(item=>`<li>${esc(item)}</li>`).join('')}</ul><div class="challenge-links">${challenge.links.map(link=>`<a href="${esc(link.href)}" download>${esc(link.label)} ${icon('external')}</a>`).join('')}</div>${window.LectureGallery.list(challenge.lessonIds.map(id=>byId.get(id)).filter(Boolean).map(lesson=>lessonCard(lesson,'',{heading:3})),{label:'相關講義',className:'gallery-grid--compact'})}${window.ChallengeChecks.render(challenge,record)}<details class="challenge-rubric"><summary>自評規準 <span data-challenge-score>${score}/${total}${challengeNumericSummary(challenge,record)}</span></summary>${challengeNumericMarkup(challenge,record)}${challenge.rubric.map((item,index)=>`<label><input type="checkbox" data-challenge-check="${index}"${record.checks.includes(item.label)?' checked':''}><span>${esc(item.label)}</span><span>${item.points} 分</span></label>`).join('')}<label for="evidence-${esc(challenge.id)}">結果與證據</label><textarea id="evidence-${esc(challenge.id)}" data-challenge-evidence placeholder="貼上你的輸出、推導或結果，並記錄仍需改進的地方。">${esc(record.evidence)}</textarea><span class="note-status" role="status"></span></details></article>`;
    }).join('')}</div>`;
    document.getElementById('challenge-route').addEventListener('change',event=>location.hash='/challenges'+(event.target.value?'?route='+encodeURIComponent(event.target.value):''));
    main.querySelectorAll('[data-challenge-verify]').forEach(button=>button.addEventListener('click',()=>saveChallenge(button.closest('[data-challenge]'),true)));
    main.querySelectorAll('[data-transfer-verify]').forEach(button=>button.addEventListener('click',()=>saveChallenge(button.closest('[data-challenge]'),false,true)));
    main.querySelectorAll('[data-transfer-next]').forEach(button=>button.addEventListener('click',()=>{
      const container=button.closest('[data-challenge]');
      saveChallenge(container);
      const challenge=window.SKILL_CHALLENGES.find(item=>item.id===container.dataset.challenge);
      state.challenges[challenge.id]={...window.ChallengeChecks.next(challenge,state.challenges[challenge.id]),at:new Date().toISOString()};
      saveState();
      renderChallenges(parameters).then(()=>main.querySelector('[data-transfer-input]')?.focus({preventScroll:true}));
    }));
  }
  function saveChallenge(container,verifyNumbers=false,verifyTransfer=false) {
    const challenge=window.SKILL_CHALLENGES.find(item=>item.id===container.dataset.challenge);
    const checks=Array.from(container.querySelectorAll('[data-challenge-check]:checked')).map(input=>challenge.rubric[Number(input.dataset.challengeCheck)].label);
    state.challenges=state.challenges||{};
    const previous=state.challenges[challenge.id]||{};
    let record={...previous,checks,evidence:container.querySelector('[data-challenge-evidence]').value,at:new Date().toISOString()};
    const inputs=Array.from(container.querySelectorAll('[data-challenge-number]'));
    if(inputs.length) {
      const values=Object.fromEntries(inputs.map(input=>[input.dataset.challengeNumber,input.value]));
      const before=previous.numericCheck||{};
      const changed=inputs.some(input=>before.values?.[input.dataset.challengeNumber]!==input.value);
      const checked=verifyNumbers||Boolean(before.checked&&!changed);
      const result=challengeNumericResult(challenge,values);
      record.numericCheck={values,checked,attempts:(before.attempts||0)+(verifyNumbers?1:0),results:checked?Object.fromEntries(result.results.map(field=>[field.id,field.correct])):{}};
      const feedback=container.querySelector('[data-challenge-feedback]');
      feedback.innerHTML=challengeNumericFeedback(result,checked);
      feedback.className='reasoning-feedback '+(checked?(result.count===result.total?'is-correct':'is-retry'):'');
      for(const field of result.results)container.querySelector('[data-challenge-number="'+field.id+'"]').setAttribute('aria-invalid',String(checked&&!field.correct));
    }
    record=window.ChallengeChecks.save(challenge,record,container,verifyTransfer);
    state.challenges[challenge.id]=record;
    const saved=saveState(),score=challenge.rubric.filter(item=>checks.includes(item.label)).reduce((sum,item)=>sum+item.points,0);
    container.querySelector('[data-challenge-score]').textContent=score+'/'+challenge.rubric.reduce((sum,item)=>sum+item.points,0)+challengeNumericSummary(challenge,record);
    container.querySelector('.note-status').textContent=saved?'已儲存':'儲存失敗，請匯出紀錄';
  }
  function noteEntries() {
    const entries=[];
    for(const [id,text] of Object.entries(state.notes)) if(typeof text==='string'&&text.trim()&&byId.has(id)) entries.push({kind:'note',lessonId:id,sectionId:'',title:byId.get(id).title,text});
    for(const [key,text] of Object.entries(state.sectionNotes)) {
      const [id,sectionId]=key.split('::');
      if(typeof text==='string'&&text.trim()&&byId.has(id)) entries.push({kind:'note',lessonId:id,sectionId,title:state.sectionLabels?.[key]||byId.get(id).sections?.find(section=>section.id===sectionId)?.title||'段落筆記',text});
    }
    for(const values of Object.values(state.highlights)) for(const quote of values) if(!quote.deleted&&byId.has(quote.lessonId)) entries.push({kind:'quote',...quote,title:state.sectionLabels?.[engine.sectionKey(quote.lessonId,quote.sectionId)]||byId.get(quote.lessonId).sections?.find(section=>section.id===quote.sectionId)?.title||byId.get(quote.lessonId).title,sectionId:quote.sectionId||''});
    for(const bookmark of Object.values(state.bookmarks)) if(bookmark.active&&byId.has(bookmark.lessonId)) entries.push({kind:'bookmark',...bookmark,text:'',title:bookmark.title||byId.get(bookmark.lessonId).title});
    return entries;
  }
  function renderNotes(query='',kind='all') {
    renderNavigation('notes');setBreadcrumbs([{title:'我的筆記'}]);
    main.innerHTML=`<div class="page notes-page"><div class="section-topline"><h1>我的筆記</h1><div class="notes-toolbar"><button id="export-notes">匯出</button><button id="import-notes">匯入</button><input hidden id="notes-file" type="file" accept=".json,application/json" aria-label="選擇筆記檔案"></div></div><div class="notes-filters"><label class="sr-only" for="notes-query">搜尋我的筆記</label><input id="notes-query" type="search" placeholder="搜尋筆記、摘錄或書籤…" value="${esc(query)}"><label class="sr-only" for="notes-kind">筆記類型</label><select id="notes-kind">${[['all','全部'],['note','筆記'],['quote','摘錄'],['bookmark','書籤']].map(([id,name])=>`<option value="${id}"${id===kind?' selected':''}>${name}</option>`).join('')}</select></div><div id="note-conflicts"></div><p id="notes-count" class="result-count" role="status"></p><ul class="gallery-grid note-gallery" id="notes-results"></ul><p class="result-count">匯出包含筆記、摘錄、書籤、閱讀單元、作答、複習日期、實作與推理實驗紀錄。</p></div>`;
    const update=()=>{
      const conflicts=state.noteConflicts;
      document.getElementById('note-conflicts').innerHTML=conflicts.length?`<section class="note-conflicts"><h2>選擇要保留的版本（${conflicts.length}）</h2>${conflicts.map((conflict,index)=>{const id=conflict.key.split('::')[0];return `<article><h3>${esc(byId.get(id)?.title||id)}</h3><div class="conflict-versions"><div><strong>目前版本</strong><p>${esc(conflict.local)||'（空白）'}</p></div><div><strong>匯入版本</strong><p>${esc(conflict.incoming)||'（空白）'}</p></div></div><div class="conflict-actions"><button data-conflict="${index}" data-choice="both">保留兩份</button><button data-conflict="${index}" data-choice="local">保留目前版本</button><button data-conflict="${index}" data-choice="incoming">保留匯入版本</button></div></article>`;}).join('')}</section>`:'';
      const term=document.getElementById('notes-query').value.trim().toLocaleLowerCase(),filter=document.getElementById('notes-kind').value;
      const filtered=noteEntries().filter(entry=>(filter==='all'||entry.kind===filter)&&[entry.title,entry.text,byId.get(entry.lessonId)?.title].join(' ').toLocaleLowerCase().includes(term));
      document.getElementById('notes-count').textContent=filtered.length+' 則紀錄';
      document.getElementById('notes-results').innerHTML=filtered.length?filtered.map(entry=>`<li class="gallery-item"><article class="gallery-card note-card">${galleryImage(entry.lessonId,lessonHref(entry.lessonId,'',entry.sectionId),entry.title)}<div class="gallery-body"><div class="note-entry-heading"><h2><a href="${lessonHref(entry.lessonId,'',entry.sectionId)}">${esc(entry.title)}</a></h2><span>${{note:'筆記',quote:'摘錄',bookmark:'書籤'}[entry.kind]}</span>${entry.kind==='quote'?`<button class="icon-button" data-remove-quote="${esc(entry.lessonId)}" data-section="${esc(entry.sectionId)}" data-quote="${esc(entry.text)}" aria-label="刪除摘錄">${icon('close')}</button>`:entry.kind==='bookmark'?`<button class="icon-button" data-remove-bookmark="${esc(entry.lessonId)}" data-section="${esc(entry.sectionId)}" aria-label="取消書籤">${icon('close')}</button>`:''}</div>${entry.sectionId&&entry.title!==byId.get(entry.lessonId).title?`<a class="note-lesson" href="${lessonHref(entry.lessonId,'',entry.sectionId)}">${esc(byId.get(entry.lessonId).title)}</a>`:''}${entry.text?`<p class="note-preview">${highlighted(entry.text,term)}</p>`:''}</div></article></li>`).join(''):'<li class="empty-state">還沒有符合條件的紀錄。閱讀時可在段落旁寫筆記、加書籤，或選取文字作摘錄。</li>';
    };
    document.getElementById('notes-query').addEventListener('input',update);document.getElementById('notes-kind').addEventListener('change',update);update();
    document.getElementById('export-notes').addEventListener('click',()=>{
      const blob=new Blob([JSON.stringify(exportLearningState(),null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');
      link.href=url;link.download=`hylee-notes-${engine.day()}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    });
    const input=document.getElementById('notes-file');
    document.getElementById('import-notes').addEventListener('click',()=>input.click());
    input.addEventListener('change',async()=>{
      const file=input.files[0];if(!file)return;
      try {
        const result=importLearningState(await file.text());state=result.state;
        const saved=saveState();renderNotes();toast(saved?(result.conflicts.length?'已合併；請選擇衝突筆記要保留的版本':'紀錄已合併'):'已匯入，請匯出以保留這次紀錄');
      } catch(error) {toast(error.message||'筆記檔案格式不符');}
    });
  }
  async function route() {
    clearTimeout(searchTimer);
    clearTimeout(filterTimer);
    clearTimeout(noteTimer);
    flushReading();
    const revision = ++renderRevision;
    currentLesson = null; currentRouteId = ''; currentUnitId = ''; isReading = false; noteSelection = null;
    observer?.disconnect();
    const raw = location.hash.slice(1) || '/';
    const [path, queryString = ''] = raw.split('?');
    const [kind = '', rawId = ''] = path.replace(/^\//, '').split('/');
    let id = ''; try { id = decodeURIComponent(rawId); } catch {}
    const parameters = new URLSearchParams(queryString);
    const pageTitles = {'':'今日學習',map:'學習地圖',topics:'全部講義',topic:'主題講義',courses:'歷年課程',course:'課程',route:'學習路線',sources:'原始素材',progress:'製作進度',notes:'我的筆記',review:'練習與複習',practice:'練習',challenges:'實作挑戰',reasoning:'推理實驗',search:'搜尋講義'};
    document.title = (pageTitles[kind] ? pageTitles[kind]+'｜' : '')+'李宏毅・學習講義';
    document.body.classList.remove('sidebar-open'); syncSidebar();
    try {
      if (kind === 'lesson' || kind === 'practice') {
        if (byId.has(id)) {
          if (!Array.isArray(byId.get(id).sections)) main.innerHTML = '<div class="page"><p role="status">載入講義…</p></div>';
          await Promise.all([ensureLesson(id),ensureMath(),kind === 'lesson' ? ensureLabs() : Promise.resolve()]);
          if (revision !== renderRevision) return;
        }
        if (kind === 'lesson') renderLesson(id,parameters.get('section')||'',parameters.get('route')||'',parameters.get('unit')||'');
        else {renderPractice(id,parameters);window.scrollTo(0,0);}
        return;
      }
      if (['courses','course','progress'].includes(kind) && !window.PRODUCTION) {
        main.innerHTML = '<div class="page"><p role="status">載入課程目錄…</p></div>';
        await ensureProduction(); if (revision !== renderRevision) return;
      }
      if (kind === 'sources' && (!window.CATALOG || !window.PRODUCTION)) {
        main.innerHTML = '<div class="page"><p role="status">載入原始素材…</p></div>';
        await Promise.all([ensureCatalog(), ensureProduction()]); if (revision !== renderRevision) return;
      }
      if (kind === 'topics') renderTopics();
      else if (kind === 'topic') renderTopics(id,parameters);
      else if (kind === 'map') renderMap();
      else if (kind === 'courses') renderCourses(parameters);
      else if (kind === 'course') renderCourse(id,parameters);
      else if (kind === 'route') {
        const next = coreLessons(id).find(lesson => !engine.lessonRead(state,lesson));
        if (next && !Array.isArray(next.sections) && !engine.unitsFor(next).some(unit => !engine.unitDone(state,next.id,unit.id))) {
          await ensureLesson(next.id);
          if (revision !== renderRevision) return;
        }
        renderRoutePage(id);
        const start = main.querySelector('.route-start');
        const activities=`<a class="quiet-link" href="#/reasoning?route=${encodeURIComponent(id)}">推理實驗 ${icon('right')}</a><a class="quiet-link" href="#/challenges?route=${encodeURIComponent(id)}">實作挑戰 ${icon('right')}</a>`;
        if(start) { const actions=document.createElement('div');actions.className='route-actions';start.before(actions);actions.append(start);actions.insertAdjacentHTML('beforeend',activities); }
        else main.querySelector('.route-page .discovery-header')?.insertAdjacentHTML('afterend',`<div class="route-actions"><a class="button-link button-primary" href="#/reasoning?route=${encodeURIComponent(id)}">核心課已讀完 · 挑戰推理 ${icon('right')}</a><a class="quiet-link" href="#/challenges?route=${encodeURIComponent(id)}">實作挑戰 ${icon('right')}</a></div>`);
      }
      else if (kind === 'sources') renderSources(parameters);
      else if (kind === 'progress') {
        renderProgress(parameters);
        main.querySelector('h1')?.insertAdjacentHTML('afterend','<a class="source-gap-link" href="docs/source-gaps.html" target="_blank" rel="noopener">逐項來源缺件紀錄 ↗</a>');
      }
      else if (kind === 'notes') renderNotes();
      else if (kind === 'review') await renderReview(parameters);
      else if (kind === 'reasoning') { renderNavigation('reasoning');setBreadcrumbs([{title:'推理實驗'}]);document.title='推理實驗｜李宏毅・學習講義';window.ReasoningLab.render(main,{routeId:parameters.get('route')||'',caseId:parameters.get('case')||'',cover:id=>window.LectureGallery.cover(id)}); }
      else if (kind === 'challenges') await renderChallenges(parameters);
      else if (kind === 'search') await renderSearch(parameters.get('q')||'',parameters.get('type')||'all');
      else await renderHome();
      if (revision === renderRevision) window.scrollTo(0,0);
    } catch (error) {
      if (revision === renderRevision) main.innerHTML = '<div class="page"><h1>內容載入失敗</h1><p>重新載入這一頁即可繼續。</p><button data-retry>重新載入</button><a class="quiet-link" href="#/">今日學習</a></div>';
      console.error(error);
    }
  }
  document.getElementById('open-sidebar').innerHTML = icon('menu');
  document.getElementById('close-sidebar').innerHTML = icon('left');
  document.getElementById('search-icon').innerHTML = icon('search');
  document.getElementById('close-image').innerHTML = icon('close');
  document.getElementById('open-sidebar').addEventListener('click', openSidebar);
  document.getElementById('close-sidebar').addEventListener('click', closeSidebar);
  document.getElementById('sidebar-backdrop').addEventListener('click', closeSidebar);
  window.addEventListener('resize', syncSidebar);
  syncSidebar();
  const imageDialog = document.getElementById('image-dialog');
  const imageViewport = document.getElementById('image-viewport');
  const imageSizeButton = document.getElementById('toggle-image-size');
  function setImageNaturalSize(enabled) {
    imageViewport.classList.toggle('is-natural', enabled);
    imageSizeButton.setAttribute('aria-pressed', String(enabled));
    imageViewport.scrollTop = 0;
    imageViewport.scrollLeft = 0;
  }
  imageSizeButton.addEventListener('click', () => setImageNaturalSize(!imageViewport.classList.contains('is-natural')));
  document.getElementById('close-image').addEventListener('click', () => imageDialog.close());
  document.addEventListener('keydown', event => {
    if (event.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName) && !document.activeElement.isContentEditable) { event.preventDefault(); searchInput.focus(); }
    if (event.key === 'Escape' && document.body.classList.contains('sidebar-open')) closeSidebar();
  });
  document.querySelector('.skip-link').addEventListener('click', event => { event.preventDefault(); main.focus(); main.scrollIntoView({block:'start'}); });
  document.getElementById('global-search-form').addEventListener('submit', event => {
    event.preventDefault();
    location.hash = `/search?q=${encodeURIComponent(searchInput.value.trim())}`;
  });
  searchInput.addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      const hash = '#/search?q=' + encodeURIComponent(searchInput.value.trim());
      if (!location.hash.startsWith('#/search')) location.hash = hash;
      else { history.replaceState(null,'',hash); route(); }
    },180);
  });
  document.addEventListener('selectionchange', () => {
    const button=document.getElementById('save-highlight');if(!button)return;
    const quote=selectedQuote();
    if(quote) {noteSelection=quote;button.hidden=false;}
    else if(document.activeElement!==button) {noteSelection=null;button.hidden=true;}
  });
  main.addEventListener('input',event=>{
    const note=event.target.closest('[data-note-section]');
    if(note&&currentLesson) {
      engine.setSectionNote(state,currentLesson.id,note.dataset.noteSection,note.value,Date.now(),editorId);
      clearTimeout(noteTimer);noteTimer=setTimeout(()=>{
        const saved=saveState();note.parentElement.querySelector('.note-status').textContent=saved?'已儲存':'儲存失敗，請匯出筆記';
      },300);
    }
    const challengeInput=event.target.closest('[data-challenge-evidence], [data-challenge-number], [data-transfer-input]');
    if(challengeInput) saveChallenge(challengeInput.closest('[data-challenge]'));
  });
  main.addEventListener('change',event=>{
    if(event.target.matches('[data-challenge-check]')) saveChallenge(event.target.closest('[data-challenge]'));
    if(event.target.matches('.quiz-options input')) {
      const container=event.target.closest('.quiz');container.dataset.quizPending='true';container.querySelector('.quiz-answer').innerHTML='';
      container.querySelector('[data-check-quiz]').textContent='送出答案';
    }
  });
  function syncCompletionUI() {
    if(!currentLesson)return;
    const id=currentLesson.id, units=engine.unitsFor(currentLesson);
    main.querySelectorAll('[data-complete]').forEach(button=>{
      const completed=Boolean(state.completed[id]);
      button.textContent=completed?'已讀完':'標記讀完';button.setAttribute('aria-pressed',String(completed));button.classList.toggle('button-primary',!completed);
    });
    main.querySelectorAll('[data-unit-complete]').forEach(button=>{
      const completed=engine.unitDone(state,id,button.dataset.unitComplete);
      button.textContent=completed?'本單元已讀完':'本單元讀完';button.setAttribute('aria-pressed',String(completed));
    });
    const select=document.getElementById('unit-select');
    if(select) for(const [index,unit] of units.entries()) {
      const option=Array.from(select.options).find(option=>option.value===unit.id);
      if(option)option.textContent=`${index+1}/${units.length} ${unit.title} · ${unit.minutes} 分${engine.unitDone(state,id,unit.id)?' ✓':''}`;
    }
  }
  function syncNoteInput(input, value) {
    if(!input || input.value===value)return;
    const active=document.activeElement===input, atEnd=input.selectionStart===input.value.length;
    const start=input.selectionStart,end=input.selectionEnd;
    input.value=value;
    if(active) input.setSelectionRange(atEnd?value.length:Math.min(start,value.length),atEnd?value.length:Math.min(end,value.length));
  }
  window.addEventListener('storage',event=>{
    if(event.key!==storageKey||!event.newValue)return;
    const previousHighlights=state.highlights;
    const conflicts=mergeExternal(event.newValue)||0;
    if(conflicts||versionsNeedSave){const saved=saveState();if(conflicts&&saved)toast('另一分頁的筆記已保留，可到「我的筆記」選擇版本');}
    if(isReading&&currentLesson) {
      syncCompletionUI();
      syncNoteInput(document.getElementById('lesson-note'),state.notes[currentLesson.id]||'');
      main.querySelectorAll('[data-note-section]').forEach(input=>syncNoteInput(input,state.sectionNotes[engine.sectionKey(currentLesson.id,input.dataset.noteSection)]||''));
      main.querySelectorAll('section[data-section] > .section-content').forEach(content=>{
        const key=engine.sectionKey(currentLesson.id,content.parentElement.dataset.section);
        const before=(previousHighlights[key]||[]).filter(quote=>!quote.deleted);
        const quotes=(state.highlights[key]||[]).filter(quote=>!quote.deleted);
        if(before.length===quotes.length&&quotes.every((quote,index)=>quote.text===before[index].text))return;
        content.querySelectorAll('mark.saved-highlight').forEach(mark=>mark.replaceWith(...mark.childNodes));
        applyHighlights(content,quotes);
      });
      main.querySelectorAll('[data-bookmark]').forEach(button=>{
        const active=Boolean(state.bookmarks[engine.sectionKey(currentLesson.id,button.dataset.bookmark)]?.active);
        button.setAttribute('aria-pressed',String(active));button.setAttribute('aria-label',(active?'取消書籤：':'加入書籤：')+button.closest('section').querySelector('h2').textContent);button.textContent=active?'★':'☆';
      });
      main.querySelectorAll('[data-mastery-stat]').forEach(element=>element.textContent=masteryText(currentLesson));
    } else {
      const hash=location.hash;
      if(hash.startsWith('#/notes')){document.getElementById('notes-query')?.dispatchEvent(new Event('input'));return;}
      if(document.activeElement?.matches('textarea,input,select'))return;
      if(hash.startsWith('#/review'))renderReview(new URLSearchParams(hash.split('?')[1]||''));
      else if(!hash||hash==='#/')renderHome();
    }
  });
  document.addEventListener('click', event => {
    if (isReading && event.target.closest('a[href^="#/"]') && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) flushReading();
  }, {capture:true});
  main.addEventListener('click', event => {
    const complete = event.target.closest('[data-complete]');
    if (complete) { toggleComplete(complete.dataset.complete); return; }
    if(event.target.closest('[data-retry]')){route();return;}
    const budget=event.target.closest('[data-budget]');
    if(budget){engine.setPreferences(state,{minutes:Number(budget.dataset.budget),route:document.getElementById('plan-route').value});saveState();renderHome();return;}
    const finish=event.target.closest('[data-unit-complete]');
    if(finish&&currentLesson){
      const done=!engine.unitDone(state,currentLesson.id,finish.dataset.unitComplete);
      engine.completeUnit(state,currentLesson.id,finish.dataset.unitComplete,Date.now(),done);
      const units=engine.unitsFor(currentLesson);
      engine.setLessonComplete(state,currentLesson.id,units.every(unit=>engine.unitDone(state,currentLesson.id,unit.id)));
      const saved=saveState();
      main.querySelectorAll('[data-unit-complete]').forEach(button=>{button.setAttribute('aria-pressed',String(done));button.textContent=done?'本單元已讀完':'本單元讀完';});
      syncCompletionUI();
      if(saved)toast(done?'單元進度已儲存':'已改為尚未讀完');
      return;
    }
    const bookmark=event.target.closest('[data-bookmark]');
    if(bookmark&&currentLesson){
      const title=bookmark.closest('section').querySelector('h2').textContent;
      const active=engine.toggleBookmark(state,currentLesson.id,bookmark.dataset.bookmark,title);
      saveState();bookmark.setAttribute('aria-pressed',String(active));bookmark.setAttribute('aria-label',(active?'取消書籤：':'加入書籤：')+title);bookmark.textContent=active?'★':'☆';return;
    }
    const noteButton=event.target.closest('[data-section-note]');
    if(noteButton){const target=document.getElementById(noteButton.getAttribute('aria-controls'));target.hidden=!target.hidden;noteButton.setAttribute('aria-expanded',String(!target.hidden));if(!target.hidden)target.querySelector('textarea').focus();return;}
    if(event.target.closest('#save-highlight')&&noteSelection){
      const quote=noteSelection;
      engine.addHighlight(state,quote.lessonId,quote.sectionId,quote.text);
      const saved=saveState();
      const content=document.getElementById('section-'+quote.sectionId)?.querySelector('.section-content');
      if(content)applyHighlights(content,[quote]);
      window.getSelection()?.removeAllRanges();noteSelection=null;document.getElementById('save-highlight').hidden=true;
      if(saved)toast('摘錄已儲存');return;
    }
    const conflict=event.target.closest('[data-conflict]');
    if(conflict){engine.resolveConflict(state,Number(conflict.dataset.conflict),conflict.dataset.choice,Date.now(),editorId);saveState();renderNotes();return;}
    const removeQuote=event.target.closest('[data-remove-quote]');
    if(removeQuote){engine.removeHighlight(state,removeQuote.dataset.removeQuote,removeQuote.dataset.section,removeQuote.dataset.quote);saveState();renderNotes();return;}
    const removeBookmark=event.target.closest('[data-remove-bookmark]');
    if(removeBookmark){engine.toggleBookmark(state,removeBookmark.dataset.removeBookmark,removeBookmark.dataset.section);saveState();renderNotes();return;}
    const scroll = event.target.closest('[data-scroll]');
    if (scroll && currentLesson) {
      const target=document.getElementById('section-'+scroll.dataset.scroll);
      if(target&&isReading){
        event.preventDefault();scrollToReaderSection(target,matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth');
        history.replaceState(null,'',lessonHref(currentLesson.id,currentRouteId,scroll.dataset.scroll)+(currentUnitId?'&unit='+encodeURIComponent(currentUnitId):''));
        currentReaderUrl = location.hash;
      }
      return;
    }
    if (event.target.closest('[data-scroll-notes]')) {
      document.getElementById('lesson-note')?.scrollIntoView({block: 'center', behavior: 'smooth'});
      document.getElementById('lesson-note')?.focus({preventScroll: true});
      return;
    }
    const checkQuiz = event.target.closest('[data-check-quiz]');
    if(checkQuiz&&currentLesson){
      const index=Number(checkQuiz.dataset.checkQuiz),exercise=currentLesson.exercises[index],container=checkQuiz.closest('.quiz'),selected=container.querySelector('input:checked');
      if(!selected){toast('請先選擇答案');container.querySelector('input')?.focus();return;}
      engine.recordAnswer(state,currentLesson,exercise,Number(selected.value));
      const saved=saveState();
      delete container.dataset.quizPending;
      renderQuizRecord(container,currentLesson,exercise,state.attempts[engine.quizKey(currentLesson.id,exercise)],saved);
      main.querySelectorAll('[data-mastery-stat]').forEach(element=>element.textContent=masteryText(currentLesson));
      return;
    }
    const imageLink = event.target.closest('.reader figure a');
    const image = event.target.closest('.reader figure img') || imageLink?.querySelector('img');
    if (image) {
      event.preventDefault();
      setImageNaturalSize(false);
      imageDialog.scrollTop = 0;
      document.getElementById('expanded-image').src = image.src;
      document.getElementById('expanded-image').alt = image.alt;
      const figure = image.closest('figure');
      document.getElementById('expanded-caption').textContent = figure?.querySelector('figcaption')?.textContent || '';
      const videoSource = Array.from(figure?.querySelectorAll('a[href]') || []).find(link => {
        const url = new URL(link.href, location.href);
        return ['youtube.com', 'www.youtube.com', 'm.youtube.com', 'youtu.be'].includes(url.hostname)
          || /\.(?:mp4|webm)(?:\/index\.html)?$/i.test(url.pathname);
      });
      const expandedVideo = document.getElementById('expanded-video');
      document.getElementById('expanded-video-wrap').hidden = !videoSource;
      if (videoSource) expandedVideo.href = videoSource.href;
      else expandedVideo.removeAttribute('href');
      if (typeof imageDialog.showModal === 'function') imageDialog.showModal();
      else window.open(image.src, '_blank', 'noopener');
    }
  });
  window.addEventListener('scroll', () => {
    updateReadingProgress();
    clearTimeout(scrollTimer);
    scrollTimer = setTimeout(flushReading, 450);
  }, {passive: true});
  window.addEventListener('pagehide', () => { flushReading(); saveState(); });
  window.addEventListener('hashchange', route);
  window.HyleeStudy = {
    version: 2,
    exportState: () => exportLearningState(),
    importState: payload => {
      const result=importLearningState(payload);state=result.state;
      const saved=saveState();route();return {saved,conflicts:result.conflicts.length};
    },
    getProgress: () => {
      const records=Object.values(state.attempts);
      return {
        readLessons:Object.values(state.completed).filter(Boolean).length,
        completedUnits:Object.values(state.units).flatMap(units=>Object.values(units)).filter(unit=>unit===true||unit?.completed===true).length,
        answered:records.length,correct:records.filter(record=>record.correct).length,
        mastered:records.filter(record=>record.correct&&record.streak>=2).length,
        due:engine.dueReviews(state,lessons).length,updatedAt:new Date().toISOString()
      };
    }
  };
  document.dispatchEvent(new CustomEvent('hylee:ready',{detail:{version:2}}));
  route();
})();
