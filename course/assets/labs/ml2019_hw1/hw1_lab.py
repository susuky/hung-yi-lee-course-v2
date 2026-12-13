"""2019 HW1 的切窗、AdaGrad、報告比較與獨立推論。"""
from pathlib import Path
import argparse, csv, json
import numpy as np

def number(value):
    return 0.0 if value == 'NR' else float(value)

def read_months(path, encoding='big5'):
    with open(path, encoding=encoding, newline='') as handle:
        rows = list(csv.reader(handle))[1:]
    # 檔案中的測項名稱會沿用到測試資料；歷史檔把 NMHC 拼成 NMHC。
    sensors = [row[2] for row in rows[:18]]
    months = []
    for month in range(12):
        days = []
        for day in range(20):
            block = rows[(month*20+day)*18:(month*20+day+1)*18]
            days.append(np.array([[number(v) for v in row[3:]] for row in block]))
        months.append(np.concatenate(days, axis=1))
    return np.stack(months), sensors

def windows(months, hours=9, pm_only=False):
    # 所有比較都保留同一批第十小時目標；五小時取最近五小時。
    sensor_idx = [9] if pm_only else list(range(18))
    samples, targets, month_ids = [], [], []
    for m, month in enumerate(months):
        for start in range(471):
            samples.append(month[sensor_idx, start+9-hours:start+9].reshape(-1))
            targets.append(month[9, start+9])
            month_ids.append(m)
    return np.array(samples), np.array(targets), np.array(month_ids), sensor_idx

def design(x, mean=None, scale=None, normalize=False):
    if mean is None:
        mean = x.mean(axis=0) if normalize else np.zeros(x.shape[1])
        scale = x.std(axis=0) if normalize else np.ones(x.shape[1])
        scale = np.where(scale == 0, 1.0, scale)
    return np.column_stack([np.ones(len(x)), (x-mean)/scale]), mean, scale

def adagrad(x, y, iterations=5000, lr=0.1, lam=0.0, epsilon=0.0005):
    # X^T X、X^T y 固定不變，先算好可減少每一步的重複矩陣乘法。
    gram, rhs = x.T@x, x.T@y
    w = np.zeros(x.shape[1])
    squared_gradient = np.zeros_like(w)
    history = []
    for step in range(iterations):
        gradient = 2*(gram@w-rhs) + 2*lam*w
        squared_gradient += gradient**2
        w -= lr*gradient/(np.sqrt(squared_gradient)+epsilon)
        if step == 0 or (step+1) % 100 == 0 or step+1 == iterations:
            history.append([step+1, float(np.sqrt(np.mean((x@w-y)**2)))])
    return w, history

def rmse(pred, target):
    return float(np.sqrt(np.mean((pred-target)**2)))

def save_model(path, w, mean, scale, sensors, sensor_idx, hours):
    np.savez(path, weight=w, mean=mean, scale=scale, sensors=np.array(sensors),
             sensor_idx=np.array(sensor_idx), hours=np.array(hours))

def read_test(path, sensors, sensor_idx, hours, encoding='big5'):
    grouped = {}
    with open(path, encoding=encoding, newline='') as handle:
        for row in csv.reader(handle):
            grouped.setdefault(row[0], {})[row[1]] = [number(v) for v in row[2:]]
    ids, samples = [], []
    for sample_id, records in grouped.items():
        ids.append(sample_id)
        block = np.array([records[name] for name in sensors])
        samples.append(block[sensor_idx, 9-hours:9].reshape(-1))
    return ids, np.array(samples)

def predict(model_path, input_path, output_path):
    with np.load(model_path) as model:
        ids, raw = read_test(input_path, model['sensors'].tolist(),
                             model['sensor_idx'].tolist(), int(model['hours']))
        x, _, _ = design(raw, model['mean'], model['scale'])
        answer = x@model['weight']
    with open(output_path, 'w', encoding='utf-8', newline='') as handle:
        writer=csv.writer(handle); writer.writerow(['id','value'])
        writer.writerows(zip(ids, answer))
    return ids, answer

def manual_step():
    x=np.array([[1.,1.],[1.,2.]])
    y=np.array([2.,3.])
    gradient=2*x.T@(x@np.zeros(2)-y)
    accumulator=gradient**2
    updated=-0.1*gradient/(np.sqrt(accumulator)+0.0005)
    return {'x':x.tolist(),'y':y.tolist(),'gradient':gradient.tolist(),
            'squared_gradient':accumulator.tolist(),'updated':updated.tolist(),
            'prediction':(x@updated).tolist(),'rmse':rmse(x@updated,y)}

def experiment(data_path, out_dir, test_path=None):
    out=Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    months,sensors=read_months(data_path)
    comparisons=[]; curves={}
    for pm_only in [False, True]:
        for hours in [9,5]:
            raw,y,mids,idx=windows(months,hours,pm_only)
            train,valid=mids<9,mids>=9
            x,mean,scale=design(raw[train])
            vx,_,_=design(raw[valid],mean,scale)
            for lam in [0,0.1,0.01,0.001,0.0001]:
                w,history=adagrad(x,y[train],lam=lam)
                row={'features':'PM2.5' if pm_only else 'all18','hours':hours,
                     'lambda':lam,'train_rmse':rmse(x@w,y[train]),
                     'validation_rmse':rmse(vx@w,y[valid]),
                     'weight_l2':float(np.linalg.norm(w))}
                comparisons.append(row)
                if lam==0:curves[f"{row['features']}-{hours}h"]=history
    raw,y,mids,idx=windows(months)
    # 另以 TA sample 的正規化流程跑一個可獨立載入的示範模型。
    x,mean,scale=design(raw,normalize=True)
    weight,history=adagrad(x,y,iterations=10000,lr=200)
    model_path=out/'reference-2017-demo-model.npz'
    save_model(model_path,weight,mean,scale,sensors,idx,9)
    output={'data_file':str(data_path),'data_year_label':2017,
            'purpose':'同格式公開封存資料的講義實驗；2019 原作業規格由官方來源對讀。',
            'months_shape':list(months.shape),'sample_shape':list(raw.shape),
            'training_months':'January–September','validation_months':'October–December',
            'training_samples':int((mids<9).sum()),'validation_samples':int((mids>=9).sum()),
            'comparison_settings':{'normalize':False,'iterations':5000,'lr':0.1,
                                   'objective':'sum squared error + lambda * sum(w**2)',
                                   'regularize_bias':True,'epsilon':0.0005},
            'first_pm25_history':months[0,9,:9].tolist(),'first_target':float(y[0]),
            'comparisons':comparisons,'curves':curves,'manual_step':manual_step(),
            'demonstration_model':{'normalize':True,'iterations':10000,'lr':200,
                                   'train_rmse':rmse(x@weight,y),'file':model_path.name,
                                   'final_history':history[-5:]}}
    if test_path:
        ids,ans=predict(model_path,test_path,out/'reference-2017-predictions.csv')
        output['prediction']={'input_file':str(test_path),'rows':len(ids),
                              'first_five':list(zip(ids[:5],ans[:5].tolist()))}
    (out/'experiment.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('experiment');run.add_argument('--data',required=True)
    run.add_argument('--out',required=True);run.add_argument('--test')
    pred=sub.add_parser('predict');pred.add_argument('--model',required=True)
    pred.add_argument('--input',required=True);pred.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.command=='experiment':
        result=experiment(args.data,args.out,args.test)
        print(json.dumps({k:result[k] for k in ['months_shape','sample_shape','comparisons','manual_step','demonstration_model']},ensure_ascii=False))
    else:
        ids,_=predict(args.model,args.input,args.output)
        print(json.dumps({'rows':len(ids),'output':args.output}))
if __name__=='__main__':main()
