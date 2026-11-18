"""2020 HW1 PM2.5: data layout, AdaGrad, chronological validation and saved inference."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'sources/datasets/ml2020-hw1'
OUT = ROOT / 'experiments/output/regression-air-quality-2020'

def read_training(path=DATA / 'train.csv'):
    with Path(path).open(encoding='big5', newline='') as f:
        rows = list(csv.reader(f))
    names = [row[2] for row in rows[1:19]]
    raw = np.array([[0 if value == 'NR' else float(value) for value in row[3:]] for row in rows[1:]], dtype=float)
    months = raw.reshape(12, 20, 18, 24).transpose(0, 2, 1, 3).reshape(12, 18, 480)
    windows = np.stack([months[:, :, start:start + 9] for start in range(471)], axis=1)
    x = windows.reshape(12 * 471, 162)
    y = months[:, 9, 9:].reshape(-1)
    return names, raw, months, x, y

def read_test(path=DATA / 'test.csv'):
    with Path(path).open(encoding='big5', newline='') as f:
        rows = list(csv.reader(f))
    values = np.array([[0 if value == 'NR' else float(value) for value in row[2:]] for row in rows])
    ids = [rows[start][0] for start in range(0, len(rows), 18)]
    return ids, values.reshape(-1, 162)

def standardize(train, other):
    mean, std = train.mean(axis=0), train.std(axis=0)
    scale = np.where(std == 0, 1.0, std)
    return (train - mean) / scale, (other - mean) / scale, mean, scale

def add_bias(x):
    return np.column_stack([np.ones(len(x)), x])

def rmse(y, pred):
    return float(np.sqrt(np.mean((pred - y) ** 2)))

def adagrad(x, y, learning_rate=100.0, steps=1000):
    w, acc = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    history = []
    for step in range(steps):
        residual = x @ w - y
        history.append(rmse(y, x @ w))
        grad = 2 * x.T @ residual
        acc += grad ** 2
        w -= learning_rate * grad / np.sqrt(acc + 1e-10)
    history.append(rmse(y, x @ w))
    return w, np.array(history)

def fit_predict(train, target, other, learning_rate=100.0, steps=1000):
    a, b, mean, scale = standardize(train, other)
    w, history = adagrad(add_bias(a), target, learning_rate, steps)
    return add_bias(b) @ w, dict(w=w, mean=mean, scale=scale), history

def save_model(model, path):
    np.savez(path, **model)

def predict_file(model_path, input_path, output_path):
    ids, x = read_test(input_path)
    with np.load(model_path) as m:
        pred = add_bias((x - m['mean']) / m['scale']) @ m['w']
    with Path(output_path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'value'])
        writer.writerows(zip(ids, pred))
    return pred

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names, raw, months, x, y = read_training()
    ids, tx = read_test()
    a, _, mean, scale = standardize(x, x)
    rates = [0.1, 1.0, 10.0, 100.0]
    histories, lr_results = {}, []
    for rate in rates:
        w, history = adagrad(add_bias(a), y, rate, 1000)
        histories[str(rate)] = history.tolist()
        lr_results.append(dict(learning_rate=rate, rmse_0=history[0], rmse_100=history[100], rmse_1000=history[-1]))
    split = 9 * 471
    columns = {
        'all_9h': np.arange(162),
        'all_5h': np.array([9 * feature + hour for feature in range(18) for hour in range(4, 9)]),
        'pm25_9h': np.arange(81, 90),
    }
    comparisons = []
    for name, cols in columns.items():
        pred, model, history = fit_predict(x[:split, cols], y[:split], x[split:, cols])
        train_pred = add_bias((x[:split, cols] - model['mean']) / model['scale']) @ model['w']
        comparisons.append(dict(model=name, features=len(cols), training_rows=split, validation_rows=len(y)-split, train_rmse=rmse(y[:split], train_pred), validation_rmse=rmse(y[split:], pred)))
    persistence = rmse(y[split:], x[split:, 89])
    pred, model, history = fit_predict(x, y, tx)
    save_model(model, OUT / 'model.npz')
    reloaded = predict_file(OUT / 'model.npz', DATA / 'test.csv', OUT / 'submission.csv')
    reload_difference = float(np.max(np.abs(pred - reloaded)))
    sample_split = int(len(x) * 0.8)
    sample_metadata = dict(training_rows=sample_split, validation_rows=len(x)-sample_split,
        last_train_month_zero_based=(sample_split-1)//471,
        last_train_start_hour=(sample_split-1)%471,
        first_validation_month_zero_based=sample_split//471,
        first_validation_start_hour=sample_split%471,
        shared_observation_hours=8)
    results = dict(shapes=dict(raw=list(raw.shape),months=list(months.shape),x=list(x.shape),y=list(y.shape),test=list(tx.shape)), feature_names=names,
        first_pm25_window=x[0,81:90].tolist(), first_target=float(y[0]), last_target=float(y[-1]), first_test_id=ids[0],
        first_test_pm25_window=tx[0,81:90].tolist(), learning_rates=lr_results, learning_rate_histories=histories,
        validation=dict(split='January–September training; October–December validation', comparisons=comparisons, persistence_rmse=persistence),
        original_80_20_split=sample_metadata, full_fit_training_rmse=float(history[-1]), first_predictions=pred[:5].tolist(),
        submission_rows=len(pred), reloaded_prediction_max_difference=reload_difference)
    (OUT / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in results.items() if k!='learning_rate_histories'},ensure_ascii=False,indent=2))
    return results

if __name__ == '__main__':
    main()
