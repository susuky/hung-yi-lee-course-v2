"""重跑 2017 TV 對話詞向量基準。
詞向量、字典與推論規則來自 yao-jason/ML2017FALL/final。
此檔把已保存的 Gensim 權重改用 NumPy 載入；保留 seed=777、清理順序、
未知詞向量 Uniform(-9,9)、同詞重用、平均與 cosine、平手選前面選項。
需求：numpy、jieba==0.39。於專案或離線包根目錄執行：
python assets/labs/ml2017-final-tv/baseline.py
"""
from pathlib import Path
import argparse, csv, json
import numpy as np
import jieba

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "assets/labs/ml2017-final-tv"
SOURCE = ROOT / "sources/code/ml2017-fall-final-tv"

def clean(text):
    for marker in ["\t", "\n", " ", "Ａ:", "A:", "B:", "C:", "D:", "E:"]:
        text = text.replace(marker, "")
    return text

class Baseline:
    def __init__(self):
        self.vectors = np.load(LAB / "vectors.npy")
        words = json.loads((LAB / "vocabulary.json").read_text(encoding="utf-8"))
        self.index = {word: i for i, word in enumerate(words)}
        self.rng = np.random.RandomState(777)
        self.oov = {}
        jieba.set_dictionary(str(SOURCE / "yao/final/src/jieba_dict/dict.txt+dict.txt.big.TW"))

    def word_vector(self, token):
        if token in self.index:
            return self.vectors[self.index[token]]
        if token not in self.oov:
            self.oov[token] = self.rng.uniform(-9, 9, size=64)
        return self.oov[token]

    def encode(self, text):
        tokens = list(jieba.cut(clean(text)))
        return np.array([self.word_vector(t) for t in tokens]).mean(axis=0)

    def rank(self, dialogue, options):
        query = self.encode(dialogue)
        values = []
        for option in options:
            answer = self.encode(option)
            values.append(float(np.dot(query, answer) / np.linalg.norm(query) / np.linalg.norm(answer)))
        return int(np.argmax(values)), values

def run(test_path, output_path):
    model = Baseline()
    with Path(test_path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    predictions, scores = [], []
    for row in rows:
        answer, six_scores = model.rank(row["dialogue"], row["options"].split("\t"))
        predictions.append((int(row["id"]), answer))
        scores.append(six_scores)
    with Path(output_path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f); writer.writerow(["id", "ans"]); writer.writerows(predictions)
    return predictions, np.array(scores), model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, default=SOURCE/"kevin/data/testing_data.csv")
    parser.add_argument("--output", type=Path, default=LAB/"predictions.csv")
    args = parser.parse_args()
    predictions, scores, model = run(args.test, args.output)
    print(f"{len(predictions)} 題已寫入 {args.output}")
    print(f"詞向量：{model.vectors.shape}；推論新遇到的詞：{len(model.oov)}")
