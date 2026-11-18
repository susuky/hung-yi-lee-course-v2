(() => {
  'use strict';
  const lessons = Array.isArray(window.LESSONS) ? window.LESSONS : [];
  const catalog = window.CATALOG || {courses: [], videos: [], materials: [], playlists: []};
  const production = window.PRODUCTION || {videos: [], items: [], courses: [], summary: {total: 0, complete: 0, started: 0, unstarted: 0, remaining: 0}};
  const byId = new Map(lessons.map(lesson => [lesson.id, lesson]));
  const ready = lessons.filter(lesson => lesson.status === 'ready');
  const topicOrder = ['基礎與訓練', '推論與架構', '模型訓練與調整', 'Agent與評估', '影像生成', '語音與語言', '深入專題', '數學'];
  const topics = [...new Set(lessons.map(lesson => lesson.topic).filter(Boolean))].sort((a, b) => topicOrder.indexOf(a) - topicOrder.indexOf(b));
  const routeDefs = [
  {
    "id": "local-llm",
    "title": "看懂本機模型與推論",
    "lessonIds": [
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
      "agent-collaboration-2024",
      "generative-agents-village-2023",
      "eigenvalues",
      "diagonalization"
    ]
  },
  {
    "id": "coding-agent",
    "title": "設計與改善 Coding Agent",
    "lessonIds": [
      "ml2026-course-guide",
      "genai2024-hw3-api-apps",
      "ai-hypnosis-workshop-2024",
      "agent-principles-2024",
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
      "agent-collaboration-2024",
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
      "reinforcement-learning-advanced-ta-2020"
    ]
  },
  {
    "id": "train-small-model",
    "title": "訓練與調整小模型",
    "lessonIds": [
      "ml2026-course-guide",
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
      "keras-mnist-workshop-2017",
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
      "computational-graph-2017",
      "fully-connected-rnn-2017",
      "cnn-pooling-2017",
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
      "regularization-dropout",
      "cnn",
      "voice-conversion-workshop-2020",
      "statistical-voice-conversion-2019",
      "voice-conversion-disentanglement-2020",
      "voice-conversion-cyclegan-stargan-2020",
      "breakout-dqn-hw2018",
      "spatial-transformer-2017",
      "image-classification-workshop",
      "image-representation-workshop-2023",
      "mygo-image-classification-workshop",
      "llm-anatomy-workshop",
      "interpretability",
      "ai-brain-science-2025",
      "llm-neuron-explanations-2023",
      "generative-model-interpretability-workshop",
      "explainable-ai-workshop",
      "autoencoder-2016",
      "more-autoencoder-2019",
      "unsupervised-hw9-2020",
      "autoencoder-anomaly",
      "anomaly-detection-decisions-2019",
      "anomaly-detection-workshop",
      "face-anomaly-latent-workshop-2023",
      "adversarial-examples",
      "adversarial-attack-workshop",
      "transfer-and-jpeg-attack-workshop-2022",
      "momentum-diversity-attack-workshop-2023",
      "nlp-adversarial-attacks-2022",
      "attention-basics",
      "attention-applications",
      "transformer-generation",
      "gemma-observation-workshop-2025",
      "training-transformer-workshop",
      "seq2seq-training-decoding",
      "non-autoregressive-generation-2020",
      "gated-rnn-sequence-generation-2017",
      "recursive-network-2018",
      "seq2seq-2018",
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
      "elmo-bert-gpt-2019",
      "bert-introduction-finetuning-2020",
      "bert-family-2020",
      "bert-workshop-2020",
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
      "domain-adaptation-workshop",
      "domain-adaptation-feature-report-2022",
      "domain-adaptation-feature-report-2023",
      "meta-learning",
      "maml-2019",
      "lstm-learned-optimizer-2019",
      "metric-meta-learning-2019",
      "train-test-rnn-meta-2019",
      "meta-learning-workshop",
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
      "continual-learning-mechanisms",
      "continual-learning-workshop",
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
      "gan-f-divergence-2018",
      "gan-wasserstein",
      "gan-evaluation-conditional",
      "gan-cycle-consistency",
      "gan-workshop",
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
      "least-squares-workshop"
    ]
  },
  {
    "id": "foundations",
    "title": "機器學習基礎",
    "lessonIds": [
      "ml2026-course-guide",
      "ml2022-course-guide",
      "genai-ml2025-course-guide",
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
      "agent-collaboration-2024",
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
      "keras-mnist-workshop-2017",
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
      "computational-graph-2017",
      "fully-connected-rnn-2017",
      "cnn-pooling-2017",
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
      "regularization-dropout",
      "cnn",
      "voice-conversion-workshop-2020",
      "voice-conversion-disentanglement-2020",
      "statistical-voice-conversion-2019",
      "breakout-dqn-hw2018",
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
      "anomaly-detection-workshop",
      "adversarial-examples",
      "adversarial-attack-workshop",
      "transfer-and-jpeg-attack-workshop-2022",
      "llm-anatomy-workshop",
      "gemma-observation-workshop-2025",
      "interpretability",
      "ai-brain-science-2025",
      "llm-neuron-explanations-2023",
      "generative-model-interpretability-workshop",
      "explainable-ai-workshop",
      "word-embedding-2016",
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
      "domain-adaptation-workshop",
      "domain-adaptation-feature-report-2022",
      "domain-adaptation-feature-report-2023",
      "continual-learning-qa-2021",
      "continual-learning-mechanisms",
      "continual-learning-workshop",
      "rotated-mnist-mas-workshop-2023",
      "meta-learning",
      "maml-2019",
      "lstm-learned-optimizer-2019",
      "metric-meta-learning-2019",
      "train-test-rnn-meta-2019",
      "meta-learning-workshop",
      "meta-learning-report-workshop-2023",
      "reinforcement-learning-2016",
      "policy-gradient-supplement-2018",
      "q-learning-2018",
      "reinforcement-basics",
      "pong-policy-gradient-hw2018",
      "actor-critic",
      "a3c-ddpg-2018",
      "sparse-reward-shaping",
      "sparse-reward-curriculum-2018",
      "imitation-learning",
      "reinforcement-learning-workshop",
      "reinforcement-learning-report-2022",
      "reinforcement-learning-advanced-ta-2020",
      "gated-rnn-sequence-generation-2017",
      "recursive-network-2018",
      "seq2seq-2018",
      "seq2seq-hw8-2020",
      "attention-based-model-2018",
      "attention-basics",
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
      "determinants"
    ]
  },
  {
    "id": "linear-algebra",
    "title": "線性代數與降維",
    "lessonIds": [
      "linear-algebra-introduction-2016",
      "colab-linear-algebra-tutorial-2021",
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
      "cnn",
      "voice-conversion-workshop-2020",
      "voice-conversion-disentanglement-2020",
      "voice-conversion-cyclegan-stargan-2020",
      "autoencoder-2016",
      "autoencoder-anomaly",
      "anomaly-detection-decisions-2019",
      "anomaly-detection-workshop",
      "face-anomaly-latent-workshop-2023",
      "image-generation-model-families-2023",
      "vae",
      "vae-loss-and-sampling-workshop-2022",
      "gan",
      "gan-f-divergence-2018",
      "gan-wasserstein",
      "gan-evaluation-conditional",
      "gan-cycle-consistency",
      "gan-workshop",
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
      "continuous-token-generation"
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
      "statistical-voice-conversion-2019"
    ]
  }
];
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
    document.getElementById('breadcrumbs').innerHTML = items.map((item, index) => `${index ? '<span aria-hidden="true">/</span>' : ''}${item.url ? `<a href="${esc(item.url)}">${esc(item.title)}</a>` : `<span class="current">${esc(item.title)}</span>`}`).join('');
  }
  function closeSidebar() {
    document.body.classList.remove('sidebar-open');
    if (window.innerWidth > 900) document.body.classList.add('sidebar-collapsed');
  }
  function openSidebar() {
    document.body.classList.remove('sidebar-collapsed');
    document.body.classList.add('sidebar-open');
  }
  function renderNavigation(active = 'home') {
    const links = [{id: 'home', name: '首頁', url: '#/', icon: 'home'}, {id: 'topics', name: '主題', url: '#/topics', icon: 'book'}, {id: 'progress', name: '製作進度', url: '#/progress', icon: 'check'}, {id: 'sources', name: '來源', url: '#/sources', icon: 'link'}, {id: 'notes', name: '我的筆記', url: '#/notes', icon: 'note'}];
    document.getElementById('primary-nav').innerHTML = links.map(item => `<a href="${item.url}" class="${active === item.id ? 'active' : ''}"${active === item.id ? ' aria-current="page"' : ''}>${icon(item.icon)}${item.name}</a>`).join('');
    document.getElementById('sidebar-topics').innerHTML = `<p class="sidebar-label">主題列表</p>${topics.map(topic => {
      const items = lessons.filter(lesson => lesson.topic === topic);
      const expanded = currentLesson?.topic === topic;
      return `<details class="topic-group"${expanded ? ' open' : ''}><summary>${icon('right')}${esc(topic)}</summary><ol>${items.map(lesson => `<li><a href="${lessonHref(lesson.id, currentRouteId)}" class="${currentLesson?.id === lesson.id ? 'active' : ''}"${currentLesson?.id === lesson.id ? ' aria-current="page"' : ''}>${state.completed[lesson.id] ? '<span class="check" aria-label="已讀完">✓</span>' : ''}<span>${esc(lesson.title)}</span>${lesson.status !== 'ready' ? '<span class="status-draft">待補</span>' : ''}</a></li>`).join('')}</ol></details>`;
    }).join('')}`;
  }
  function listLessons(items, routeId = '') {
    if (!items.length) return '<p class="empty-state">這個主題的講義正在整理。</p>';
    return `<ol class="lesson-list">${items.map((lesson, index) => `<li><a href="${lessonHref(lesson.id, routeId)}"><span class="lesson-number">${String(index + 1).padStart(2, '0')}</span><div><h2>${esc(lesson.title)}${lesson.status === 'draft' ? '<span class="status-draft">待補</span>' : ''}</h2>${lesson.summary ? `<p>${esc(lesson.summary)}</p>` : ''}<div class="lesson-meta"><span>${esc(lesson.topic || '')}</span>${lesson.minutes ? `<span>約 ${esc(lesson.minutes)} 分鐘</span>` : ''}${lesson.imageCount ? `<span>${lesson.imageCount} 張圖</span>` : ''}</div></div>${state.completed[lesson.id] ? `<span class="complete-check" aria-label="已讀完">${icon('check')}</span>` : '<span></span>'}</a></li>`).join('')}</ol>`;
  }
  function renderHome() {
    renderNavigation('home');
    setBreadcrumbs([{title: '首頁'}]);
    const last = byId.get(state.lastLesson);
    const routes = routeDefs.filter(route => routeLessons(route.id).length);
    const draftCount = lessons.length - ready.length;
    main.innerHTML = `<div class="page"><h1>學習講義</h1><div class="home-stats"><div><strong>${format(ready.length)}</strong><span>篇可閱讀</span></div><div><strong>${format(production.summary?.total || (catalog.videos || []).length)}</strong><span>支影片來源</span></div><div><strong>${format((catalog.courses || []).length)}</strong><span>門課程來源</span></div></div>${last ? `<div class="continue-row"><div><small>繼續閱讀</small><a href="${lessonHref(last.id, state.lastRoute)}">${esc(last.title)}</a></div><a class="button-link" href="${lessonHref(last.id, state.lastRoute)}">接著讀 ${icon('right')}</a></div>` : ''}<section><div class="section-topline production-home-heading"><h2>影片製作進度</h2><a href="#/progress">查看全部 ${icon('right')}</a></div>${progressStats(production.summary)}<p class="production-home-remaining">剩 ${format(production.summary?.remaining || 0)} 支待完成</p></section><div class="home-columns"><section><h2>學習路線</h2>${routes.length ? `<ul class="plain-list">${routes.map(route => `<li><a href="${href('route', route.id)}"><span class="list-title">${esc(route.title)}</span><span class="list-count">${routeLessons(route.id).length} 篇 ${icon('right')}</span></a></li>`).join('')}</ul>` : '<p class="empty-state">講義正在整理。</p>'}</section><section><h2>主題</h2><ul class="plain-list">${topics.map(topic => `<li><a href="${href('topic', topic)}"><span class="list-title">${esc(topic)}</span><span class="list-count">${ready.filter(lesson => lesson.topic === topic).length} 篇 ${icon('right')}</span></a></li>`).join('')}</ul></section></div><section><h2>來源</h2><ul class="plain-list"><li><a href="#/sources"><div><span class="list-title">原始課程、影片與投影片</span><div class="list-detail">${format(production.summary?.total || (catalog.videos || []).length)} 支影片・${format((catalog.materials || []).length)} 份素材</div></div>${icon('right')}</a></li><li><a href="#/topics"><div><span class="list-title">講義</span><div class="list-detail">${ready.length} 篇可閱讀${draftCount ? `・${draftCount} 篇待補` : ''}</div></div>${icon('right')}</a></li></ul></section></div>`;
  }
  function renderTopics(topic = '') {
    renderNavigation('topics');
    if (topic) {
      setBreadcrumbs([{title: '主題', url: '#/topics'}, {title: topic}]);
      main.innerHTML = `<div class="page"><div class="section-topline"><h1>${esc(topic)}</h1><span class="count">${ready.filter(lesson => lesson.topic === topic).length} 篇可閱讀</span></div>${listLessons(lessons.filter(lesson => lesson.topic === topic))}</div>`;
    } else {
      setBreadcrumbs([{title: '主題'}]);
      main.innerHTML = `<div class="page"><h1>主題</h1>${topics.map(name => `<section><h2><a href="${href('topic', name)}">${esc(name)}</a></h2>${listLessons(lessons.filter(lesson => lesson.topic === name))}</section>`).join('') || '<p class="empty-state">講義正在整理。</p>'}</div>`;
    }
  }
  function renderRoutePage(id) {
    const route = routeDefs.find(item => item.id === id);
    if (!route) { renderHome(); return; }
    renderNavigation('topics');
    setBreadcrumbs([{title: '首頁', url: '#/'}, {title: route.title}]);
    main.innerHTML = `<div class="page"><h1>${esc(route.title)}</h1>${listLessons(routeLessons(id), id)}</div>`;
  }
  function sourceLinks(lesson) {
    const links = [];
    for (const source of lesson.sources || []) {
      if (source.url && source.kind === 'video') links.push({url: source.url, label: links.some(item => item.kind === 'video') ? source.title : '原始影片', kind: 'video'});
      else if (source.url && source.kind === 'slides') links.push({url: source.url, label: source.label || (source.year ? `${source.year} 投影片` : '投影片'), kind: 'slides'});
      if (source.pdf && source.kind !== 'paper' && source.kind !== 'assignment' && !(lesson.sources || []).some(item => item.kind === 'slides' && item.url)) links.push({url: source.pdf, label: '投影片', kind: 'pdf'});
    }
    if (!links.length && lesson.sources?.length) links.push({url: lesson.sources[0].url, label: '原始來源', kind: 'source'});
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
    setBreadcrumbs(readingRoute ? [{title: '首頁', url: '#/'}, {title: readingRoute.title, url: href('route', readingRoute.id)}] : [{title: '主題', url: '#/topics'}, {title: lesson.topic || '講義', url: href('topic', lesson.topic || '')}]);
    document.title = `${lesson.title}｜李宏毅・學習講義`;
    const prerequisites = (lesson.prerequisites || []).map(item => byId.get(item)).filter(Boolean);
    const related = (lesson.related || []).map(item => byId.get(item)).filter(Boolean);
    const readingList = readingRoute ? routeLessons(readingRoute.id) : ready.filter(item => item.topic === lesson.topic);
    const index = readingList.findIndex(item => item.id === id);
    const previous = readingList[index - 1];
    const next = readingList[index + 1];
    const sections = lesson.sections || [];
    const completeButton = () => `<button data-complete="${esc(id)}" aria-pressed="${Boolean(state.completed[id])}" class="${state.completed[id] ? '' : 'button-primary'}">${state.completed[id] ? '已讀完' : '標記讀完'}</button>`;
    main.innerHTML = `<div class="reader-layout"><article class="reader"><header class="reader-header"><h1>${esc(lesson.title)}</h1><div class="source-links">${sourceLinks(lesson)}</div><div class="reading-meta">${lesson.minutes ? `約 ${esc(lesson.minutes)} 分鐘` : ''}${lesson.status === 'draft' ? '<span class="status-draft">待補</span>' : ''}</div></header>${prerequisites.length ? `<div class="lesson-prereqs"><span>先備知識</span>${prerequisites.map(item => `<a href="${lessonHref(item.id, currentRouteId)}">${esc(item.title)}</a>`).join('')}</div>` : ''}${sections.map(section => `<section id="section-${esc(section.id)}" data-section="${esc(section.id)}"><h2>${esc(section.title)}</h2>${section.html || ''}</section>`).join('')}${lesson.exercises?.length ? `<section id="section-exercises" data-section="exercises"><h2>練習</h2>${lesson.exercises.map((exercise, index) => `<div class="quiz" data-quiz="${index}"><h3>${index + 1}. ${esc(exercise.question)}</h3><div class="quiz-options">${exercise.options.map((option, optionIndex) => `<label><input type="radio" name="quiz-${index}" value="${optionIndex}"><span>${esc(option)}</span></label>`).join('')}</div><button data-check-quiz="${index}">查看解析</button><div class="quiz-answer" aria-live="polite"></div></div>`).join('')}</section>` : ''}${related.length ? `<section id="section-related"><h2>接著讀</h2><ul>${related.map(item => `<li><a href="${lessonHref(item.id, currentRouteId)}">${esc(item.title)}</a></li>`).join('')}</ul></section>` : ''}<details class="source-notes" id="lesson-sources"><summary>來源與閱讀範圍</summary><ol>${(lesson.sources || []).map(source => `<li>${external(source.url || source.pdf || '#', source.title || source.url)}${source.year ? `（${esc(source.year)}）` : ''}${source.read ? `<span class="source-read">${esc(source.read)}</span>` : ''}${source.pdf ? `<div><a href="${esc(source.pdf)}" target="_blank" rel="noopener">${source.kind === 'paper' ? '論文 PDF' : source.kind === 'assignment' ? '作業 PDF' : '投影片'}</a></div>` : ''}</li>`).join('')}</ol></details><div class="lesson-notes"><label for="lesson-note">我的筆記</label><textarea id="lesson-note" placeholder="寫下自己的理解、問題或實驗結果…" aria-describedby="note-status">${esc(state.notes[id] || '')}</textarea><span class="note-status" id="note-status" role="status"></span></div><div class="reader-end">${completeButton()}<a href="${href(readingRoute ? 'route' : 'topic', readingRoute?.id || lesson.topic || '')}">${readingRoute ? '回到路線' : '回到主題'}</a></div><nav class="lesson-pager" aria-label="上一篇與下一篇">${previous ? `<a href="${lessonHref(previous.id, currentRouteId)}"><small>上一篇</small>${esc(previous.title)}</a>` : '<span></span>'}${next ? `<a class="next" href="${lessonHref(next.id, currentRouteId)}"><small>下一篇</small>${esc(next.title)}</a>` : '<span></span>'}</nav></article><aside class="toc" aria-label="本文內容"><p>本文內容</p><ol>${sections.map(section => `<li><a href="${lessonHref(id, currentRouteId, section.id)}" data-scroll="${esc(section.id)}">${esc(section.title)}</a></li>`).join('')}${lesson.exercises?.length ? `<li><a href="${lessonHref(id, currentRouteId, 'exercises')}" data-scroll="exercises">練習</a></li>` : ''}</ol><div class="toc-progress"><span id="reading-bar"></span></div><small id="reading-progress"></small><div class="toc-actions">${completeButton()}<button data-scroll-notes>寫筆記</button></div></aside></div>`;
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
  function renderSearch(query = '') {
    renderNavigation('topics'); setBreadcrumbs([{title: '搜尋'}]);
    if (document.activeElement !== searchInput) searchInput.value = query;
    const terms = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
    const scored = lessons.map(lesson => {
      const text = (lesson.searchText || [lesson.title, lesson.summary, ...(lesson.sections || []).map(section => stripHtml(section.html))].join(' ')).toLocaleLowerCase();
      const title = lesson.title.toLocaleLowerCase();
      return {lesson, match: terms.every(term => text.includes(term)), score: terms.reduce((score, term) => score + (title.includes(term) ? 4 : text.includes(term) ? 1 : 0), 0)};
    }).filter(result => result.match).sort((a, b) => b.score - a.score);
    main.innerHTML = `<div class="page"><h1>搜尋講義</h1>${terms.length ? `<p class="result-count">「${esc(query)}」找到 ${scored.length} 篇</p>${scored.length ? listLessons(scored.map(result => result.lesson)) : '<p class="empty-state">沒有相符講義。可以換成中文主題或英文名詞。</p>'}` : '<p class="empty-state">輸入課名、概念或正文中的關鍵字。</p>'}</div>`;
  }
  let sourceView = {type: 'videos', year: '', course: '', query: '', limit: 80};
  function renderSources() {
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
    const counts = {total: rows.length, complete: 0, started: 0, unstarted: 0, remaining: 0};
    for (const row of rows) {
      if (row.status === 'complete') counts.complete++;
      else if (['partial', 'in_progress'].includes(row.status)) counts.started++;
      else counts.unstarted++;
    }
    counts.remaining = counts.total - counts.complete;
    return counts;
  }
  function progressStats(counts, interactive = false) {
    const metrics = [
      ['', counts.total || 0, progressView.mode === 'items' && interactive ? '項課程內容' : '支影片'],
      ['complete', counts.complete || 0, '圖文完成'],
      ['started', counts.started || 0, '部分整理'],
      ['unstarted', counts.unstarted || 0, '未製作'],
    ];
    return '<div class="production-stats">' + metrics.map(([status, value, label]) => {
      const body = '<strong>' + format(value) + '</strong><span>' + label + '</span>';
      return interactive ? '<a href="' + esc(progressUrl({status})) + '" class="' + (progressView.status === status ? 'selected' : '') + '">' + body + '</a>' : '<div>' + body + '</div>';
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
      const text = [row.title, row.id, row.note, row.section, ...(row.courses || []).map(id => courseById.get(id)?.title || id), ...(row.categories || []).map(kind => kindLabels[kind]), ...(row.links || []).map(link => [link.title, link.kind].join(' '))].join(' ').toLocaleLowerCase();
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
      details = (row.note ? '<p>' + esc(row.note) + '</p>' : '') +
        (row.availability === 'no-public-link' ? '<p>官方頁面尚未提供公開連結。</p>' : '') +
        (resourceLinks.length ? '<ul class="production-resources">' + resourceLinks.map(link => '<li>' + link + '</li>').join('') + '</ul>' : '');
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
  function route() {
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
    if (kind === 'lesson') renderLesson(id, parameters.get('section') || '', parameters.get('route') || '');
    else {
      if (kind === 'topics') renderTopics();
      else if (kind === 'topic') renderTopics(id);
      else if (kind === 'route') renderRoutePage(id);
      else if (kind === 'sources') renderSources();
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
  document.getElementById('sidebar-backdrop').addEventListener('click', () => document.body.classList.remove('sidebar-open'));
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
    if (event.key === 'Escape') document.body.classList.remove('sidebar-open');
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
      container.querySelector('.quiz-answer').innerHTML = `<div class="quiz-feedback ${correct ? 'correct' : 'incorrect'}"><p><strong>${correct ? '答對了。' : `正確答案：${esc(question.options[question.answer].replace(/。$/, ''))}。`}</strong> ${esc(question.explanation)}</p></div>`;
      if (window.renderMathInElement) {
        window.renderMathInElement(container.querySelector('.quiz-answer'), {
          delimiters: [{left: '$', right: '$', display: true}, {left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
          throwOnError: false,
          strict: 'ignore',
        });
      }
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
          || /\.mp4(?:\/index\.html)?$/i.test(url.pathname);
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
