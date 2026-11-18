"""重算 Generative Agents 三項記憶分數的手算例。只需 Python 標準函式庫。"""
import json

memories = [
    {'id': 'desk', 'hours': 0, 'importance': 1, 'relevance': 0.05},
    {'id': 'music', 'hours': 24, 'importance': 7, 'relevance': 0.95},
    {'id': 'groceries', 'hours': 2, 'importance': 2, 'relevance': 0.15},
]
recency = [0.99 ** m['hours'] for m in memories]
importance = [m['importance'] for m in memories]
relevance = [m['relevance'] for m in memories]

def minmax(values):
    low, high = min(values), max(values)
    return [(value - low) / (high - low) for value in values]

columns = [minmax(values) for values in [recency, importance, relevance]]
rows = []
for i, memory in enumerate(memories):
    components = [column[i] for column in columns]
    rows.append({
        'id': memory['id'],
        'raw_recency': recency[i],
        'normalized': dict(zip(['recency', 'importance', 'relevance'], components)),
        'score': sum(components),
    })

print(json.dumps({
    'example': 'three invented memories for a question about Eddy music',
    'rows': rows,
    'ranking': [row['id'] for row in sorted(rows, key=lambda row: row['score'], reverse=True)],
}, ensure_ascii=False, indent=2))
