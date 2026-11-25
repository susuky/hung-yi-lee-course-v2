"""Run the official Windows SVM^multiclass tool on the same six teaching examples.
Python 3 lab: python svmstruct_lab.py
Official tool: python run_official_windows.py --download
The download comes directly from the official Cornell distribution.
"""
from pathlib import Path
import argparse,json,subprocess,urllib.request,zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
URL='https://osmot.cs.cornell.edu/svm_multiclass/current/svm_multiclass_windows.zip'
def run(tools_directory=None,download=False):
    repo=HERE.parents[2]
    tool=Path(tools_directory) if tools_directory else repo/'sources/tools/svm-multiclass-official-windows'
    if download and not (tool/'svm_multiclass_learn.exe').exists():
        tool.mkdir(parents=True,exist_ok=True)
        archive=tool/'official-download.zip'
        archive.write_bytes(urllib.request.urlopen(URL,timeout=60).read())
        with zipfile.ZipFile(archive) as package:package.extractall(tool)
    out=HERE/'official';out.mkdir(exist_ok=True)
    r=json.loads((HERE/'results.json').read_text(encoding='utf-8'))
    C=r['official_conversion']['C_for_matching_loss1_run']
    eps=r['official_conversion']['epsilon_for_matching_loss1_run']
    runs=[]
    for k in [1,6]:
        model=f'official/model-k{k}.txt';prediction=f'official/predictions-k{k}.txt'
        train=[str((tool/'svm_multiclass_learn.exe').resolve()),'-w','0','-p','1','-o','2','-t','0',
               '-c',str(C),'-e',str(eps),'-k',str(k),'-v','2','official-train.txt',model]
        classify=[str((tool/'svm_multiclass_classify.exe').resolve()),'official-test.txt',model,prediction]
        a=subprocess.run(train,cwd=HERE,capture_output=True,text=True,encoding='utf-8',errors='replace',
                         input='\n',timeout=60)
        (out/f'train-k{k}.log').write_text(a.stdout+a.stderr,encoding='utf-8')
        if a.returncode:raise RuntimeError(f'Official learner exited {a.returncode}: {a.stdout} {a.stderr}')
        b=subprocess.run(classify,cwd=HERE,capture_output=True,text=True,encoding='utf-8',errors='replace',
                         input='\n',timeout=60)
        (out/f'classify-k{k}.log').write_text(b.stdout+b.stderr,encoding='utf-8')
        if b.returncode:raise RuntimeError(f'Official classifier exited {b.returncode}: {b.stdout} {b.stderr}')
        values=np.loadtxt(HERE/prediction);scores=values[:,1:]/100
        expected=np.asarray([p['scores'] for p in r['test_predictions']])
        run={'algorithm':'n-slack (-w 0)','C':C,'loss_scale':100,'epsilon':eps,'new_constraints':k,
             'training_command':train[1:],'classify_command':classify[1:],
             'train_exit_code':a.returncode,'classify_exit_code':b.returncode,
             'predictions':values[:,0].astype(int).tolist(),'scores_raw':values[:,1:].tolist(),
             'scores_divided_by_100':scores.tolist(),'max_score_error_vs_python_loss1':float(np.max(abs(scores-expected))),
             'accuracy':float(np.mean(values[:,0]==[p['gold'] for p in r['test_predictions']])),
             'model_file':model,'prediction_file':prediction,
             'training_log':f'official/train-k{k}.log','classification_log':f'official/classify-k{k}.log'}
        runs.append(run)
    report={'official_distribution':URL,'official_home':'https://www.cs.cornell.edu/people/tj/svm_light/svm_multiclass.html',
      'program':'SVM^multiclass V2.20 / SVM^struct V3.10 / SVM-light V6.20 (14.08.08)',
      'index_conversion':'Every zero-based Python feature index j becomes C input feature number j+1, including bias.',
      'objective_conversion':'Loss 100: set w100=100*w1, xi100=100*xi1, C100=100*C1; the whole objective scales by 100^2.',
      'runs':runs}
    (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tools');parser.add_argument('--download',action='store_true')
    args=parser.parse_args();run(args.tools,args.download)
