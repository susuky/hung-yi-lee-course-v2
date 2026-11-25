"""SpeechBERT 教學算例：重建、詞向量對齊、答案邊界與音訊區間評分。
執行：python speechbert_examples.py
以下小型輸入用來走讀論文公式；論文實驗數字另外保留在講義表格。
"""
from pathlib import Path
import json
import math


def softmax(values):
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = sum(weights)
    return [weight / total for weight in weights]


def interval_scores(gold, predicted):
    overlap = max(0.0, min(gold[1], predicted[1]) - max(gold[0], predicted[0]))
    gold_length = gold[1] - gold[0]
    predicted_length = predicted[1] - predicted[0]
    union = gold_length + predicted_length - overlap
    precision = overlap / predicted_length
    recall = overlap / gold_length
    f1 = 2 * overlap / (gold_length + predicted_length)
    return dict(overlap=overlap, union=union, precision=precision, recall=recall,
                frame_f1=f1, aos=overlap / union)


def main():
    x = [[1.0, 2.0], [0.0, 3.0]]
    reconstructed = [[0.8, 1.9], [0.2, 2.5]]
    squares = [(a - b) ** 2 for row_a, row_b in zip(x, reconstructed)
               for a, b in zip(row_a, row_b)]
    z = [0.1, 0.4, -0.3]
    text_embedding = [0.2, 0.2, -0.1]
    l1_terms = [abs(a - b) for a, b in zip(z, text_embedding)]
    start_logits = [0.0, 1.0, 0.0, 3.0, 0.0]
    end_logits = [0.0, 0.0, 1.0, 2.0, 0.5]
    starts, ends = softmax(start_logits), softmax(end_logits)
    candidates = [(starts[i] * ends[j], i, j)
                  for i in range(len(starts)) for j in range(i, len(ends))]
    score, i, j = max(candidates)
    result = {
        'reconstruction': {'x': x, 'y': reconstructed, 'squared_terms': squares,
                           'sum': sum(squares)},
        'alignment': {'audio_vector': z, 'text_vector': text_embedding,
                      'absolute_terms': l1_terms, 'sum': sum(l1_terms)},
        'mask_selection': {'input_words': 200, 'selected_words': 30,
                           'mask_vector': 24, 'random_audio_word': 3,
                           'unchanged_but_predicted': 3},
        'answer_head': {'words': ['British', 'rock', 'group', 'Coldplay', 'with'],
                        'start_logits': start_logits, 'end_logits': end_logits,
                        'start_probabilities': starts, 'end_probabilities': ends,
                        'selected_inclusive_indices': [i, j], 'joint_score': score,
                        'nll_correct_span': -math.log(starts[3]) - math.log(ends[3])},
        'interval': {'gold_seconds': [1.2, 1.9], 'predicted_seconds': [1.1, 1.8],
                     **interval_scores([1.2, 1.9], [1.1, 1.8])},
        'paper_differences_percentage_points': {
            'lost_frame_f1': 37.31 - 30.78,
            'lost_aos': 33.57 - 27.58,
            'total_frame_f1': 50.12 - 48.74,
            'total_aos': 46.72 - 45.84,
            'speechbert_mlm_token_f1': 64.08 - 59.62,
            'better_boundaries_token_f1': 66.27 - 64.08,
            'heterogeneous_ensemble_token_f1': 71.75 - 68.22,
            'two_bert_ensemble_token_f1': 69.29 - 68.22,
        }
    }
    output = Path(__file__).with_name('speechbert-example-results.json')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n',
                      encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
