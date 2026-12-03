(() => {
  'use strict';
  const lessons = Array.isArray(window.LESSONS) ? window.LESSONS : [];
  const catalog = window.CATALOG || {courses: [], videos: [], materials: [], playlists: []};
  const production = window.PRODUCTION || {videos: [], items: [], courses: [], summary: {total: 0, complete: 0, started: 0, unstarted: 0, remaining: 0}};
  const byId = new Map(lessons.map(lesson => [lesson.id, lesson]));
  const ready = lessons.filter(lesson => lesson.status === 'ready');
  window.LESSON_PAGES = Object.create(null);
  const pageLoads = new Map();
  let searchLoad;
  function loadDataScript(path) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = path;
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
  function ensureSearch() {
    if (window.LESSON_SEARCH) return Promise.resolve();
    if (!searchLoad) searchLoad = loadDataScript('data/lesson-search.js').then(() => {
      if (!window.LESSON_SEARCH) throw new Error('search index');
    }).catch(error => { searchLoad = null; throw error; });
    return searchLoad;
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
      ['看懂參數更新', ['backpropagation', 'gradient-optimization', 'adaptive-optimizers']],
      ['判斷模型學得如何', ['generalization-validation', 'regularization-dropout', 'training-diagnosis']],
      ['接到程式與架構', ['pytorch-training-loop', 'cnn', 'attention-basics']]
    ]},
    'linear-algebra': {title: '線性代數', prerequisite: '', steps: [
      ['向量、方程與空間', ['vectors-matrices-products-2016', 'span-linear-combinations-2016', 'solving-linear-equations-2016', 'basis-dimension-2016']],
      ['換一組座標看矩陣', ['matrix-inverse-2016', 'eigenvalues', 'diagonalization']],
      ['投影與降維', ['orthogonal-projection', 'pca', 'svd-low-rank']]
    ]},
    'local-llm': {title: '語言模型與推論', prerequisite: 'foundations', steps: [
      ['文字怎麼變成能力', ['genai-principles-2025', 'llm-pretraining-2024', 'llm-instruction-tuning-2024']],
      ['走一遍 Transformer', ['attention-basics', 'transformer-generation', 'position-encoding']],
      ['把推論跑得更快', ['kv-cache', 'flash-attention', 'long-context', 'linear-attention-mamba']],
      ['推理與成本', ['reasoning-scaling', 'compression']]
    ]},
    'train-small-model': {title: '模型訓練與微調', prerequisite: 'foundations', steps: [
      ['跑順訓練迴圈', ['pytorch-training-loop', 'training-diagnosis', 'adaptive-optimizers', 'normalization']],
      ['控制泛化與資料', ['regularization-dropout', 'generalization-validation', 'training-transformer-workshop']],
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
      ['電流、電位與方程', ['circuit-variables-laws-2014', 'circuit-node-analysis-2014', 'circuit-mesh-analysis-2014']],
      ['把網路換成好算的形式', ['circuit-equivalence-2014', 'circuit-superposition-2014', 'circuit-thevenin-norton-2014']],
      ['受控源與回授', ['circuit-controlled-sources-2014', 'circuit-controlled-analysis-2014']]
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
  function routeCard(id) {
    const definition = routeDefs.find(item => item.id === id);
    const core = coreLessons(id);
    const done = core.filter(lesson => state.completed[lesson.id]).length;
    return `<li><a class="map-card" href="${href('route', id)}"><div><h3>${esc(definition.title)}</h3><span class="map-card-arrow" aria-hidden="true">↗</span></div><p>${routeGuides[id].steps.map(step => esc(step[0])).join(' · ')}</p><div class="map-card-meta"><span>${core.length} 篇核心</span><span>${done ? `已讀 ${done} 篇` : '從第一課開始'}</span></div><progress value="${done}" max="${core.length || 1}" aria-label="${esc(definition.title)}閱讀進度"></progress></a></li>`;
  }
  function subjectCards(level = 2) {
    return `<ul class="subject-grid" role="list">${topics.filter(topic => subjectLessons(topic).length).map(topic => `<li><a href="${href('topic', topic)}"><h${level}>${esc(topic)}</h${level}><p>${esc(subjectDescriptions[topic])}</p><span>${subjectLessons(topic).length} 篇 ${icon('right')}</span></a></li>`).join('')}</ul>`;
  }

  const main = document.getElementById('main');
  const searchInput = document.getElementById('global-search');
  const storageKey = 'hylee-study-notes-v1';
  let state;
  try { state = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch { state = {}; }
  state = {completed: {}, notes: {}, positions: {}, lastLesson: '', lastRoute: '', ...state};
  for (const key of ['completed', 'notes', 'positions']) {
    if (!state[key] || typeof state[key] !== 'object' || Array.isArray(state[key])) state[key] = {};
  }
  let currentLesson = null;
  let currentRouteId = '';
  let observer = null;
  let scrollTimer = null;
  let noteTimer = null;
  let searchTimer = null;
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
    const definition = routeDefs.find(item => item.id === routeId && item.lessonIds.includes(id) && byId.get(id)?.status === 'ready');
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
  function saveState() {
    try { localStorage.setItem(storageKey, JSON.stringify(state)); }
    catch {
      if (!storageErrorShown) { toast('筆記儲存失敗，請先匯出筆記。'); storageErrorShown = true; }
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
    if (currentLesson) {
      state.positions[currentLesson.id] = Math.max(0, Math.round(window.scrollY));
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
    const links = [{id: 'home', name: '首頁', url: '#/', icon: 'home'}, {id: 'map', name: '學習地圖', url: '#/map', icon: 'link'}, {id: 'topics', name: '全部講義', url: '#/topics', icon: 'book'}, {id: 'courses', name: '歷年課程', url: '#/courses', icon: 'book'}, {id: 'notes', name: '我的筆記', url: '#/notes', icon: 'note'}];
    document.getElementById('primary-nav').innerHTML = `<ul>${links.map(item => `<li><a href="${item.url}" class="${active === item.id ? 'active' : ''}"${active === item.id ? ' aria-current="page"' : ''}>${icon(item.icon)}${item.name}</a></li>`).join('')}</ul>`;
    const currentTopic = currentLesson ? subjectOf(currentLesson) : '';
    document.getElementById('sidebar-topics').innerHTML = `<p class="sidebar-label">主題</p><ul class="sidebar-subjects">${topics.filter(topic => subjectLessons(topic).length).map(topic => `<li><a href="${href('topic', topic)}"${currentTopic === topic ? ' class="active"' : ''}><span>${esc(topic)}</span><span class="sidebar-count">${subjectLessons(topic).length}</span></a></li>`).join('')}</ul><div class="sidebar-secondary"><a href="#/sources">原始素材</a><a href="#/progress">製作進度</a></div>`;
  }
  function listLessons(items, routeId = '') {
    if (!items.length) return '<p class="empty-state">這個主題的講義正在整理。</p>';
    return `<ol class="lesson-list">${items.map((lesson, index) => `<li><a href="${lessonHref(lesson.id, routeId)}"><span class="lesson-number">${String(index + 1).padStart(2, '0')}</span><div><h2>${esc(lesson.title)}${lesson.status === 'draft' ? '<span class="status-draft">待補</span>' : ''}</h2>${lesson.summary ? `<p>${esc(lesson.summary)}</p>` : ''}<div class="lesson-meta"><span>${esc(subjectOf(lesson))}</span>${lesson.minutes ? `<span>約 ${esc(lesson.minutes)} 分鐘</span>` : ''}${lesson.imageCount ? `<span>${lesson.imageCount} 張圖</span>` : ''}</div></div>${state.completed[lesson.id] ? `<span class="complete-check" aria-label="已讀完">${icon('check')}</span>` : '<span></span>'}</a></li>`).join('')}</ol>`;
  }
  function renderHome() {
    renderNavigation('home'); setBreadcrumbs([{title: '首頁'}]);
    const last = byId.get(state.lastLesson);
    main.innerHTML = `<div class="page discovery-page"><header class="discovery-header"><h1>學習講義</h1><p>${format(ready.length)} 篇講義 · ${format(catalog.courses.length)} 門歷年課程</p></header>${last ? `<div class="continue-row"><div><small>繼續閱讀</small><a href="${lessonHref(last.id, state.lastRoute)}">${esc(last.title)}</a></div><a class="button-link" href="${lessonHref(last.id, state.lastRoute)}">接著讀 ${icon('right')}</a></div>` : ''}<div class="entry-grid"><a href="#/map"><span class="entry-icon">${icon('link')}</span><div><h2>學習地圖</h2><p>從核心課開始，接到你想深入的方向</p></div>${icon('right')}</a><a href="#/courses"><span class="entry-icon">${icon('book')}</span><div><h2>歷年課程</h2><p>按學期找講課、作業與助教補充</p></div>${icon('right')}</a></div><section><div class="section-topline"><h2>依主題閱讀</h2><a href="#/topic/all">全部 ${format(ready.length)} 篇 ${icon('right')}</a></div>${subjectCards(3)}</section></div>`;
  }
  function renderMap() {
    renderNavigation('map'); setBreadcrumbs([{title: '學習地圖'}]);
    document.title = '學習地圖｜李宏毅・學習講義';
    main.innerHTML = `<div class="page discovery-page"><header class="discovery-header"><h1>學習地圖</h1><p>每條路線先列核心課，延伸內容收在路線下方。</p></header><section class="map-stage"><div class="map-stage-heading"><span>01</span><h2>打好基礎</h2></div><ul class="map-cards" role="list">${['foundations', 'linear-algebra'].map(routeCard).join('')}</ul></section><section class="map-stage"><div class="map-stage-heading"><span>02</span><h2>選擇模型方向</h2></div><ul class="map-cards" role="list">${['local-llm', 'train-small-model', 'generation', 'speech'].map(routeCard).join('')}</ul></section><section class="map-stage"><div class="map-stage-heading"><span>03</span><h2>把模型接到任務</h2></div><ul class="map-cards" role="list">${['coding-agent', 'reinforcement', 'research-engineering'].map(routeCard).join('')}</ul></section><section class="map-stage"><div class="map-stage-heading"><h2>獨立課程</h2></div><ul class="map-cards" role="list">${routeCard('circuits')}</ul></section></div>`;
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
    const update = () => {
      const terms = query.value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
      const filtered = items.filter(lesson => terms.every(term => [lesson.title, lesson.summary, ...(lesson.keywords || [])].join(' ').toLocaleLowerCase().includes(term)) && (!read.value || Boolean(state.completed[lesson.id]) === (read.value === 'read')));
      document.getElementById('lesson-count').textContent = `${filtered.length} 篇講義`;
      document.getElementById('lesson-results').innerHTML = filtered.length ? listLessons(filtered) : '<p class="empty-state">這個條件下沒有講義。</p>';
      const params = new URLSearchParams();
      if (query.value) params.set('q', query.value);
      if (read.value) params.set('read', read.value);
      history.replaceState(null, '', href('topic', topic) + (params.size ? '?' + params.toString() : ''));
    };
    let timer;
    query.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(update, 150); });
    read.addEventListener('change', update);
    document.getElementById('lesson-filter-form').addEventListener('submit', event => { event.preventDefault(); clearTimeout(timer); update(); });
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
    const next = core.find(lesson => !state.completed[lesson.id]) || core[0];
    main.innerHTML = `<div class="page route-page"><header class="discovery-header"><h1>${esc(definition.title)}</h1><p>${core.length} 篇核心 · 已讀 ${done} 篇</p>${guide.prerequisite ? `<p class="route-prerequisite">先備：<a href="${href('route', guide.prerequisite)}">${esc(routeGuides[guide.prerequisite].title)}</a></p>` : ''}</header>${next ? `<a class="button-link button-primary route-start" href="${lessonHref(next.id, id)}">${done ? '接著讀' : '開始閱讀'} ${icon('right')}</a>` : ''}${guide.steps.map(([title, ids], index) => {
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
  function renderLesson(id, sectionId = '', routeId = '') {
    const lesson = byId.get(id);
    if (!lesson) {
      renderNavigation('topics'); setBreadcrumbs([{title: '主題', url: '#/topics'}]);
      main.innerHTML = '<div class="page"><h1>這篇講義尚未建立</h1><a href="#/topics">查看已完成的主題</a></div>'; return;
    }
    const readingRoute = routeDefs.find(item => item.id === routeId && item.lessonIds.includes(id) && lesson.status === 'ready');
    currentLesson = lesson;
    currentRouteId = readingRoute?.id || '';
    state.lastLesson = id;
    state.lastRoute = currentRouteId;
    saveState();
    renderNavigation('topics');
    setBreadcrumbs(readingRoute ? [{title: '學習地圖', url: '#/map'}, {title: readingRoute.title, url: href('route', readingRoute.id)}, {title: lesson.title}] : [{title: '全部講義', url: '#/topics'}, {title: subjectOf(lesson), url: href('topic', subjectOf(lesson))}, {title: lesson.title}]);
    document.title = `${lesson.title}｜李宏毅・學習講義`;
    const prerequisites = (lesson.prerequisites || []).map(item => byId.get(item)).filter(Boolean);
    const related = (lesson.related || []).map(item => byId.get(item)).filter(Boolean);
    const routeCore = readingRoute ? coreLessons(readingRoute.id) : [];
    const coreIds = new Set(routeCore.map(item => item.id));
    const readingList = readingRoute
      ? (coreIds.has(id) ? routeCore : routeLessons(readingRoute.id).filter(item => !coreIds.has(item.id)))
      : subjectLessons(subjectOf(lesson));
    const index = readingList.findIndex(item => item.id === id);
    const previous = readingList[index - 1];
    const next = readingList[index + 1];
    const sections = lesson.sections || [];
    const completeButton = () => `<button data-complete="${esc(id)}" aria-pressed="${Boolean(state.completed[id])}" class="${state.completed[id] ? '' : 'button-primary'}">${state.completed[id] ? '已讀完' : '標記讀完'}</button>`;
    main.innerHTML = `<div class="reader-layout"><article class="reader"><header class="reader-header"><h1>${esc(lesson.title)}</h1><div class="source-links">${sourceLinks(lesson)}</div><div class="reading-meta">${lesson.origin === 'original-extension' ? '<span>原創延伸講義</span> ' : ''}${lesson.minutes ? `約 ${esc(lesson.minutes)} 分鐘` : ''}${lesson.status === 'draft' ? '<span class="status-draft">待補</span>' : ''}</div></header>${prerequisites.length ? `<div class="lesson-prereqs"><span>先備知識</span>${prerequisites.map(item => `<a href="${lessonHref(item.id, currentRouteId)}">${esc(item.title)}</a>`).join('')}</div>` : ''}${sections.map(section => `<section id="section-${esc(section.id)}" data-section="${esc(section.id)}"><h2>${esc(section.title)}</h2>${section.html || ''}</section>`).join('')}${lesson.exercises?.length ? `<section id="section-exercises" data-section="exercises"><h2>練習</h2>${lesson.exercises.map((exercise, index) => `<div class="quiz" data-quiz="${index}"><h3>${index + 1}. ${esc(exercise.question)}</h3><div class="quiz-options">${exercise.options.map((option, optionIndex) => `<label><input type="radio" name="quiz-${index}" value="${optionIndex}"><span>${esc(option)}</span></label>`).join('')}</div><button data-check-quiz="${index}">查看解析</button><div class="quiz-answer" aria-live="polite"></div></div>`).join('')}</section>` : ''}${related.length ? `<section id="section-related"><h2>接著讀</h2><ul>${related.map(item => `<li><a href="${lessonHref(item.id, currentRouteId)}">${esc(item.title)}</a></li>`).join('')}</ul></section>` : ''}<details class="source-notes" id="lesson-sources"><summary>來源與閱讀範圍</summary><ol>${(lesson.sources || []).map(source => `<li>${external(source.retrieved_url || source.resolved_url || source.url || source.pdf || '#', source.title || source.url)}${source.year ? `（${esc(source.year)}）` : ''}${source.read ? `<span class="source-read">${esc(source.read)}</span>` : ''}${source.pdf ? `<div><a href="${esc(source.pdf)}" target="_blank" rel="noopener">${source.kind === 'paper' ? '論文 PDF' : source.kind === 'assignment' ? '作業 PDF' : '投影片'}</a></div>` : ''}</li>`).join('')}</ol></details><div class="lesson-notes"><label for="lesson-note">我的筆記</label><textarea id="lesson-note" placeholder="寫下自己的理解、問題或實驗結果…" aria-describedby="note-status">${esc(state.notes[id] || '')}</textarea><span class="note-status" id="note-status" role="status"></span></div><div class="reader-end">${completeButton()}<a href="${href(readingRoute ? 'route' : 'topic', readingRoute?.id || subjectOf(lesson))}">${readingRoute ? '回到路線' : '回到主題'}</a></div><nav class="lesson-pager" aria-label="上一篇與下一篇">${previous ? `<a href="${lessonHref(previous.id, currentRouteId)}"><small>上一篇</small>${esc(previous.title)}</a>` : '<span></span>'}${next ? `<a class="next" href="${lessonHref(next.id, currentRouteId)}"><small>下一篇</small>${esc(next.title)}</a>` : '<span></span>'}</nav></article><aside class="toc" aria-label="本文內容"><p>本文內容</p><ol>${sections.map(section => `<li><a href="${lessonHref(id, currentRouteId, section.id)}" data-scroll="${esc(section.id)}">${esc(section.title)}</a></li>`).join('')}${lesson.exercises?.length ? `<li><a href="${lessonHref(id, currentRouteId, 'exercises')}" data-scroll="exercises">練習</a></li>` : ''}</ol><div class="toc-progress"><span id="reading-bar"></span></div><small id="reading-progress"></small><div class="toc-actions">${completeButton()}<button data-scroll-notes>寫筆記</button></div></aside></div>`;
    const tocList = main.querySelector('.toc ol');
    if (tocList && sections.length) {
      const mobileToc = document.createElement('details');
      mobileToc.className = 'mobile-toc';
      mobileToc.innerHTML = '<summary>本文目錄</summary>' + tocList.outerHTML;
      (main.querySelector('.lesson-prereqs') || main.querySelector('.reader-header')).after(mobileToc);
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
      state.notes[id] = note.value;
      clearTimeout(noteTimer);
      noteTimer = setTimeout(() => {
        saveState();
        const status = document.getElementById('note-status');
        if (status) { status.textContent = '已儲存'; setTimeout(() => { if (status.isConnected) status.textContent = ''; }, 1800); }
      }, 300);
    });
    requestAnimationFrame(() => {
      if (sectionId) document.getElementById(`section-${sectionId}`)?.closest('section[data-section]')?.scrollIntoView({block: 'start'});
      else window.scrollTo(0, Number(state.positions[id]) || 0);
      updateReadingProgress();
    });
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
    state.completed[id] = !state.completed[id];
    saveState();
    main.querySelectorAll('[data-complete]').forEach(button => {
      button.textContent = state.completed[id] ? '已讀完' : '標記讀完';
      button.setAttribute('aria-pressed', String(Boolean(state.completed[id])));
      button.classList.toggle('button-primary', !state.completed[id]);
    });
    renderNavigation('topics');
  }
  async function renderSearch(query = '') {
    renderNavigation('topics'); setBreadcrumbs([{title: '搜尋'}]);
    if (document.activeElement !== searchInput) searchInput.value = query;
    const terms = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
    const expected = location.hash;
    if (terms.length && !window.LESSON_SEARCH) {
      main.innerHTML = '<div class="page"><p role="status">載入全文索引…</p></div>';
      try { await ensureSearch(); }
      catch {
        if (location.hash === expected) main.innerHTML = '<div class="page"><h1>全文索引載入失敗</h1><p>請重新整理，或從全部講義選擇主題。</p><a href="#/topics">全部講義</a></div>';
        return;
      }
      if (location.hash !== expected) return;
    }
    const scored = (terms.length ? lessons : []).map(lesson => {
      const text = (window.LESSON_SEARCH?.[lesson.id] || lesson.searchText || [lesson.title, lesson.summary, ...(lesson.sections || []).map(section => stripHtml(section.html))].join(' ')).toLocaleLowerCase();
      const title = lesson.title.toLocaleLowerCase();
      return {lesson, match: terms.every(term => text.includes(term)), score: terms.reduce((score, term) => score + (title.includes(term) ? 4 : text.includes(term) ? 1 : 0), 0)};
    }).filter(result => result.match).sort((a, b) => b.score - a.score);
    main.innerHTML = `<div class="page"><h1>搜尋講義</h1>${terms.length ? `<p class="result-count">「${esc(query)}」找到 ${scored.length} 篇</p>${scored.length ? listLessons(scored.map(result => result.lesson)) : '<p class="empty-state">沒有相符講義。可以換成中文主題或英文名詞。</p>'}` : '<p class="empty-state">輸入課名、概念或正文中的關鍵字。</p>'}</div>`;
  }

  const familyLabels = {'GenAI-ML': '生成式 AI 與機器學習', 'Generative AI': '生成式 AI', 'Machine Learning': '機器學習', MLDS: '深度學習與應用', DLHLP: '語音與語言處理', 'Linear Algebra': '線性代數', Circuit: '電路學'};
  const courseName = course => `${familyLabels[course.family] || course.family || course.title} ${course.year || ''}${course.term === 'spring' ? ' 春' : course.term === 'fall' ? ' 秋' : ''}`;
  const categoriesForRow = row => /(?:HW|Homework)\s*\d+\s*(?:Released|Due)\b/i.test(row.title || '') || (row.categories || []).includes('announcement') ? ['announcement'] : row.categories || [];
  const rowsForCourse = id => (production.items || []).filter(row => (row.courses || []).includes(id));
  const lessonsForRows = rows => unique(rows.flatMap(row => row.ready_lesson_ids || [])).map(id => byId.get(id)).filter(Boolean);
  function renderCourses(parameters = new URLSearchParams()) {
    renderNavigation('courses'); setBreadcrumbs([{title: '歷年課程'}]);
    document.title = '歷年課程｜李宏毅・學習講義';
    const years = unique(catalog.courses.map(course => getYear(course)).filter(Boolean)).sort((a,b) => b-a);
    const families = unique(catalog.courses.map(course => course.family));
    main.innerHTML = `<div class="page discovery-page"><header class="discovery-header"><h1>歷年課程</h1><p>每門課的講義、作業、助教補充與原始教材放在一起。</p></header><form class="filter-bar course-filters" id="course-filter-form"><div><label for="course-family">課系</label><select id="course-family"><option value="">全部課系</option>${families.map(family => `<option value="${esc(family)}">${esc(familyLabels[family] || family)}</option>`).join('')}</select></div><div><label for="course-year">年度</label><select id="course-year"><option value="">全部年度</option>${years.map(year => `<option value="${year}">${year}</option>`).join('')}</select></div><div><label for="course-query">搜尋課程</label><input id="course-query" type="search" placeholder="課名或年度" value="${esc(parameters.get('q') || '')}"></div></form><p class="result-count" id="course-count" role="status"></p><div id="course-results"></div></div>`;
    const family = document.getElementById('course-family'), year = document.getElementById('course-year'), query = document.getElementById('course-query');
    family.value = parameters.get('family') || ''; year.value = parameters.get('year') || '';
    const update = () => {
      const terms = query.value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
      const filtered = catalog.courses.filter(course => (!family.value || course.family === family.value) && (!year.value || String(getYear(course)) === year.value) && terms.every(term => [courseName(course), course.title].join(' ').toLocaleLowerCase().includes(term)));
      document.getElementById('course-count').textContent = `${filtered.length} 門課程`;
      document.getElementById('course-results').innerHTML = filtered.length ? families.map(key => {
        const courses = filtered.filter(course => course.family === key).sort((a,b) => getYear(b)-getYear(a) || String(b.term).localeCompare(String(a.term)));
        return courses.length ? `<section class="course-family"><h2>${esc(familyLabels[key] || key)}</h2><ul class="course-grid" role="list">${courses.map(course => {
          const rows = rowsForCourse(course.id); const count = lessonsForRows(rows).length;
          const assignments = rows.filter(row => categoriesForRow(row).includes('assignment')).length;
          const tutorials = rows.filter(row => categoriesForRow(row).includes('tutorial')).length;
          return `<li><a class="course-card" href="${href('course', course.id)}"><div><h3>${course.year || ''}${course.term === 'spring' ? ' 春季' : course.term === 'fall' ? ' 秋季' : ''}</h3>${icon('right')}</div><p>${count} 篇講義</p><span>${assignments} 項作業 · ${tutorials} 項助教補充</span></a></li>`;
        }).join('')}</ul></section>` : '';
      }).join('') : '<p class="empty-state">沒有符合這個條件的課程。</p>';
      const params = new URLSearchParams();
      if (family.value) params.set('family', family.value);
      if (year.value) params.set('year', year.value);
      if (query.value) params.set('q', query.value);
      history.replaceState(null, '', '#/courses' + (params.size ? '?' + params.toString() : ''));
    };
    let timer;
    family.addEventListener('change', update); year.addEventListener('change', update);
    query.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(update, 150); });
    document.getElementById('course-filter-form').addEventListener('submit', event => { event.preventDefault(); clearTimeout(timer); update(); });
    update();
  }
  function renderCourse(id, parameters = new URLSearchParams()) {
    const course = courseById.get(id);
    if (!course) { renderCourses(); return; }
    const rows = rowsForCourse(id);
    let selectedKind = parameters.get('kind') || '';
    const categories = [['', '全部'], ['lecture', '講課'], ['assignment', '作業'], ['tutorial', '助教補充'], ['supplement', '補充教材'], ['course-information', '課程說明'], ['announcement', '課務公告']];
    const countKind = key => key ? rows.filter(row => categoriesForRow(row).includes(key)).length : rows.length;
    const available = categories.filter(([key]) => countKind(key));
    renderNavigation('courses');
    setBreadcrumbs([{title: '歷年課程', url: '#/courses'}, {title: courseName(course)}]);
    document.title = `${courseName(course)}｜李宏毅・學習講義`;
    main.innerHTML = `<div class="page course-page"><header class="discovery-header"><h1>${esc(courseName(course))}</h1><p>${lessonsForRows(rows).length} 篇講義 · ${rows.length} 項課程內容</p><div class="course-source-links">${external(course.url, '官方課程頁')}<a href="#/sources?type=materials&amp;course=${encodeURIComponent(id)}">投影片與素材 ${icon('right')}</a></div></header><div class="course-kind-filters" aria-label="課程內容篩選">${available.map(([key,label]) => `<button type="button" data-course-kind="${key}" aria-pressed="${key === selectedKind}">${label}<span>${countKind(key)}</span></button>`).join('')}</div><form id="course-row-search" class="course-row-search"><label for="course-row-query">搜尋這門課</label><input id="course-row-query" type="search" value="${esc(parameters.get('q') || '')}" placeholder="課題、HW 或關鍵字"></form><p class="result-count" id="course-row-count" role="status"></p><div id="course-rows"></div></div>`;
    const query = document.getElementById('course-row-query');
    const rowKind = row => ['announcement', 'assignment', 'tutorial', 'course-information', 'lecture', 'supplement'].find(kind => categoriesForRow(row).includes(kind)) || 'supplement';
    const update = () => {
      const terms = query.value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
      const filtered = rows.filter(row => (!selectedKind || categoriesForRow(row).includes(selectedKind)) && terms.every(term => [row.title, row.number, row.section, ...lessonsForRows([row]).map(lesson => lesson.title)].join(' ').toLocaleLowerCase().includes(term)));
      document.getElementById('course-row-count').textContent = `${filtered.length} 項課程內容`;
      document.querySelectorAll('[data-course-kind]').forEach(button => button.setAttribute('aria-pressed', button.dataset.courseKind === selectedKind));
      const groups = selectedKind ? [[selectedKind, categories.find(([key]) => key === selectedKind)?.[1] || '課程內容']] : categories.slice(1);
      document.getElementById('course-rows').innerHTML = filtered.length ? groups.map(([key,label]) => {
        const group = selectedKind ? filtered : filtered.filter(row => rowKind(row) === key);
        return group.length ? `<section class="course-section"><h2>${label}</h2><ol class="course-row-list">${group.map((row,index) => {
          const rowLessons = lessonsForRows([row]);
          const links = unique((row.links || []).map(link => link.url)).filter(Boolean).map(url => (row.links || []).find(link => link.url === url));
          return `<li><article><div class="course-row-heading"><span class="course-row-number">${esc(row.number || String(index + 1).padStart(2, '0'))}</span><div><h3>${esc(row.title)}</h3>${row.date ? `<p class="course-row-date">${esc(row.date)}</p>` : ''}</div></div>${rowLessons.length ? `<ul class="course-lesson-links">${rowLessons.map(lesson => `<li><a href="${lessonHref(lesson.id, '', row.lesson_sections?.[lesson.id] || '')}"><span>${esc(lesson.title)}</span>${state.completed[lesson.id] ? `<span class="complete-check" aria-label="已讀完">${icon('check')}</span>` : icon('right')}</a></li>`).join('')}</ul>` : `<p class="course-awaiting">${row.status === 'complete' ? '資料已收錄' : row.status === 'blocked' ? '待補原始教材' : '講義整理中'}</p>`}${links.length ? `<details class="course-originals"><summary>原始教材 <span>${links.length}</span></summary><ul>${links.map(link => `<li>${external(link.url, link.title || link.kind || '來源')}</li>`).join('')}</ul></details>` : ''}</article></li>`;
        }).join('')}</ol></section>` : '';
      }).join('') : '<p class="empty-state">沒有符合這個條件的課程內容。</p>';
      const params = new URLSearchParams();
      if (selectedKind) params.set('kind', selectedKind);
      if (query.value) params.set('q', query.value);
      history.replaceState(null, '', href('course', id) + (params.size ? '?' + params.toString() : ''));
    };
    let timer;
    document.querySelectorAll('[data-course-kind]').forEach(button => button.addEventListener('click', () => { selectedKind = button.dataset.courseKind; update(); }));
    query.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(update, 150); });
    document.getElementById('course-row-search').addEventListener('submit', event => { event.preventDefault(); clearTimeout(timer); update(); });
    update();
  }

  let sourceView = {type: 'videos', year: '', course: '', query: '', limit: 80};
  function renderSources(parameters = new URLSearchParams()) {
    for (const key of ['type', 'year', 'course']) if (parameters.has(key)) sourceView[key] = parameters.get(key);
    if (parameters.has('q')) sourceView.query = parameters.get('q');
    sourceView.limit = 80;
    renderNavigation('sources'); setBreadcrumbs([{title: '來源'}]);
    const years = unique((catalog.courses || []).map(course => getYear(course)).filter(Boolean)).sort((a, b) => b - a);
    main.innerHTML = `<div class="page"><div class="section-topline"><h1>來源</h1><span class="count">${format((catalog.courses || []).length)} 門課程</span></div><div class="filter-bar"><label>類型<select id="source-type"><option value="videos">影片</option><option value="materials">投影片與素材</option><option value="courses">課程</option></select></label><label>年度<select id="source-year"><option value="">全部年度</option>${years.map(year => `<option value="${year}">${year}</option>`).join('')}</select></label><label>課程<select id="source-course"><option value="">全部課程</option>${(catalog.courses || []).map(course => `<option value="${esc(course.id)}">${esc(course.title || course.id)}</option>`).join('')}</select></label><label>搜尋來源<input id="source-query" type="search" placeholder="名稱或關鍵字…" value="${esc(sourceView.query)}"></label></div><div id="source-results"></div><details class="scope-details"><summary>收錄範圍與整理進度</summary><p>已收錄 ${production.summary?.total || (catalog.videos || []).length} 支影片、${(catalog.materials || []).length} 份素材；${ready.length} 篇主題講義可閱讀。</p><div id="source-scope"></div></details></div>`;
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
    const target = document.getElementById('source-results');
    target.innerHTML = `<p class="result-count">${format(sources.length)} 筆</p><ul class="source-list">${sources.slice(0, sourceView.limit).map(source => {
      const courses = sourceView.type === 'courses' ? [] : sourceCourses(source);
      const lessonsForSource = (source.lesson_ids || []).map(id => byId.get(id)).filter(Boolean);
      const url = source.url || (source.video_id ? `https://www.youtube.com/watch?v=${source.video_id}` : '');
      return `<li>${url ? `<a class="source-title" href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(source.display_title || source.title || source.video_id || source.id)} ${icon('external')}</a>` : `<span class="source-title">${esc(source.display_title || source.title || source.id)}</span>`}<div class="source-details">${source.year ? `<span>${esc(source.year)}</span>` : ''}${courses.length ? `<span class="source-courses">${esc(courses.map(course => course.title || course.id).join('／'))}</span>` : ''}${source.page_count ? `<span>${source.page_count} 頁</span>` : ''}</div>${source.local_path || lessonsForSource.length ? `<div class="source-actions">${source.local_path ? `<a href="${esc(source.local_path)}" target="_blank" rel="noopener">本機檔案</a>` : ''}${lessonsForSource.map(lesson => `<a href="${href('lesson', lesson.id)}">${esc(lesson.title)}</a>`).join('')}</div>` : ''}</li>`;
    }).join('')}</ul>${sources.length > sourceView.limit ? '<button class="more-button" id="more-sources">顯示更多</button>' : ''}${sources.length ? '' : '<p class="empty-state">沒有相符來源。</p>'}`;
    document.getElementById('more-sources')?.addEventListener('click', () => { sourceView.limit += 80; updateSourceResults(); });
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
      '<ol class="production-list">' + filtered.slice(0, progressView.limit).map(row => progressRow(row)).join('') + '</ol>' +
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
    return '<li class="production-row" data-production-id="' + esc(row.id) + '"><div class="production-row-head"><h2>' + esc(row.title) + '</h2><span class="production-status is-' + esc(row.status) + '">' + esc(progressLabels[row.status] || row.status) + '</span></div>' +
      '<div class="production-row-meta"><span>' + esc(category) + '</span>' + (courses.length ? courses.map(course => '<a href="' + esc(progressUrl({course: course.id, year: '', query: ''})) + '">' + esc(course.title) + '</a>').join('') : '<span>頻道其他影片</span>') + '</div>' +
      (actions.length ? '<div class="production-row-actions">' + actions.join('') + '</div>' : '') +
      (details ? '<details class="production-row-details"><summary>' + (item ? '教材與連結' : '素材與待補內容') + '</summary>' + details + '</details>' : '') + '</li>';
  }

  function renderNotes() {
    renderNavigation('notes'); setBreadcrumbs([{title: '我的筆記'}]);
    const notes = lessons.filter(lesson => String(state.notes[lesson.id] || '').trim());
    main.innerHTML = `<div class="page"><h1>我的筆記</h1><div class="notes-toolbar"><button id="export-notes">匯出筆記與進度</button><button id="import-notes">匯入</button><input class="sr-only" id="notes-file" type="file" accept=".json,application/json" aria-label="選擇筆記檔案"></div>${notes.length ? `<ul class="notes-list">${notes.map(lesson => `<li><h2><a href="${href('lesson', lesson.id)}">${esc(lesson.title)}</a></h2><p>${esc(state.notes[lesson.id])}</p></li>`).join('')}</ul>` : '<p class="empty-state">還沒有筆記。每篇講義底部都可以書寫。</p>'}</div>`;
    document.getElementById('export-notes').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify({version: 1, exportedAt: new Date().toISOString(), ...state}, null, 2)], {type: 'application/json'});
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a'); link.href = url; link.download = `hylee-notes-${new Date().toISOString().slice(0, 10)}.json`; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    const fileInput = document.getElementById('notes-file');
    document.getElementById('import-notes').addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files[0];
      if (!file) return;
      try {
        if (file.size > 5 * 1024 * 1024) throw new Error('筆記檔案超過 5 MB。');
        const imported = JSON.parse(await file.text());
        if (imported.version !== 1 || !imported.notes || typeof imported.notes !== 'object') throw new Error('檔案格式不符。請選擇本講義匯出的 JSON。');
        for (const [id, value] of Object.entries(imported.notes)) if (typeof value === 'string' && byId.has(id)) state.notes[id] = value;
        for (const [id, value] of Object.entries(imported.completed || {})) if (typeof value === 'boolean' && byId.has(id)) state.completed[id] = value;
        for (const [id, value] of Object.entries(imported.positions || {})) if (typeof value === 'number' && value >= 0 && byId.has(id)) state.positions[id] = value;
        saveState(); renderNotes(); toast('筆記已匯入');
      } catch (error) { toast(error.message || '無法讀取筆記檔案。'); }
    });
  }
  async function route() {
    clearTimeout(searchTimer);
    flushReading();
    currentLesson = null;
    currentRouteId = '';
    observer?.disconnect();
    const raw = location.hash.slice(1) || '/';
    const [path, queryString = ''] = raw.split('?');
    const [kind = '', rawId = ''] = path.replace(/^\//, '').split('/');
    let id = '';
    try { id = decodeURIComponent(rawId); } catch {}
    const parameters = new URLSearchParams(queryString);
    document.title = '李宏毅・學習講義';
    document.body.classList.remove('sidebar-open');
    syncSidebar();
    if (kind === 'lesson') {
      const expected = location.hash;
      if (byId.has(id) && !Array.isArray(byId.get(id).sections)) {
        renderNavigation('topics');
        setBreadcrumbs([{title: '全部講義', url: '#/topics'}, {title: byId.get(id).title}]);
        main.innerHTML = '<div class="page"><p role="status">載入講義…</p></div>';
        try { await ensureLesson(id); }
        catch {
          if (location.hash === expected) main.innerHTML = '<div class="page"><h1>講義載入失敗</h1><p>請重新整理此頁。</p><a href="#/topics">全部講義</a></div>';
          return;
        }
        if (location.hash !== expected) return;
      }
      renderLesson(id, parameters.get('section') || '', parameters.get('route') || '');
    }
    else {
      if (kind === 'topics') renderTopics();
      else if (kind === 'topic') renderTopics(id, parameters);
      else if (kind === 'map') renderMap();
      else if (kind === 'courses') renderCourses(parameters);
      else if (kind === 'course') renderCourse(id, parameters);
      else if (kind === 'route') renderRoutePage(id);
      else if (kind === 'sources') renderSources(parameters);
      else if (kind === 'progress') renderProgress(parameters);
      else if (kind === 'notes') renderNotes();
      else if (kind === 'search') renderSearch(parameters.get('q') || '');
      else renderHome();
      window.scrollTo(0, 0);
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
    if (event.key === '/' && !['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName)) { event.preventDefault(); searchInput.focus(); }
    if (event.key === 'Escape' && document.body.classList.contains('sidebar-open')) closeSidebar();
  });
  document.getElementById('global-search-form').addEventListener('submit', event => {
    event.preventDefault();
    location.hash = `/search?q=${encodeURIComponent(searchInput.value.trim())}`;
  });
  searchInput.addEventListener('input', () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      if (searchInput.value.trim()) {
        flushReading(); currentLesson = null; currentRouteId = ''; observer?.disconnect();
        history.replaceState(null, '', `#/search?q=${encodeURIComponent(searchInput.value.trim())}`);
        renderSearch(searchInput.value.trim());
        window.scrollTo(0, 0);
      }
    }, 220);
  });
  main.addEventListener('click', event => {
    const complete = event.target.closest('[data-complete]');
    if (complete) { toggleComplete(complete.dataset.complete); return; }
    const scroll = event.target.closest('[data-scroll]');
    if (scroll) {
      event.preventDefault();
      document.getElementById(`section-${scroll.dataset.scroll}`)?.closest('section[data-section]')?.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start'});
      history.replaceState(null, '', lessonHref(currentLesson.id, currentRouteId, scroll.dataset.scroll));
      return;
    }
    if (event.target.closest('[data-scroll-notes]')) {
      document.getElementById('lesson-note')?.scrollIntoView({block: 'center', behavior: 'smooth'});
      document.getElementById('lesson-note')?.focus({preventScroll: true});
      return;
    }
    const checkQuiz = event.target.closest('[data-check-quiz]');
    if (checkQuiz && currentLesson) {
      const index = Number(checkQuiz.dataset.checkQuiz);
      const question = currentLesson.exercises[index];
      const container = checkQuiz.closest('.quiz');
      const selected = container.querySelector('input:checked');
      if (!selected) { toast('請先選擇答案'); return; }
      const correct = Number(selected.value) === Number(question.answer);
      const sectionId = question.section_id || question.section;
      const relatedSection = currentLesson.sections.find(section => section.id === sectionId);
      const sectionLink = relatedSection ? `<p><a data-scroll="${esc(relatedSection.id)}" href="${esc(lessonHref(currentLesson.id, currentRouteId, relatedSection.id))}">回到相關段落</a></p>` : '';
      const optionExplanation = Array.isArray(question.option_explanations) ? question.option_explanations[Number(selected.value)] : '';
      const feedbackExplanation = optionExplanation || question.explanation || '';
      container.querySelector('.quiz-answer').innerHTML = `<div class="quiz-feedback ${correct ? 'correct' : 'incorrect'}"><p><strong>${correct ? '答對了。' : `正確答案：${esc(question.options[question.answer].replace(/。$/, ''))}。`}</strong> ${esc(feedbackExplanation).replace(/\r?\n/g, '<br>')}</p>${sectionLink}</div>`;
      if (window.renderMathInElement) {
        window.renderMathInElement(container.querySelector('.quiz-answer'), {
          delimiters: [{left: '$', right: '$', display: true}, {left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
          throwOnError: false,
          strict: 'ignore',
        });
      }
      focusScrollableContent(container.querySelector('.quiz-answer'));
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
  route();
})();
