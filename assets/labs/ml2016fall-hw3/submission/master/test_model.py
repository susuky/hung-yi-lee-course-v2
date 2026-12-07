"""Original test.sh DATA_DIRECTORY MODEL_PATH OUTPUT_CSV interface."""
from pathlib import Path
import argparse,json,time
import torch
import numpy as np
from image_model import read_test,Classifier,predict,write_submission
def run_test(data_directory,model_path,output_csv):
    start=time.perf_counter()
    saved=torch.load(model_path,map_location='cpu',weights_only=True)
    torch.set_num_threads(saved.get('config',{}).get('threads',4))
    model=Classifier();model.load_state_dict(saved['state_dict']);data=read_test(data_directory)
    logits=predict(model,data['test']);predictions=logits.argmax(axis=1)
    write_submission(output_csv,data['test_ids'],predictions)
    record={'rows':len(predictions),'method':saved['method'],'test_entry_seconds':time.perf_counter()-start,
            'timing_scope':'Model/data loading, forward passes and CSV write; excludes Python import/startup.',
            'predicted_counts':np.bincount(predictions,minlength=10).tolist()}
    Path(str(output_csv)+'.timing.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    return record
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data_directory');p.add_argument('model_path');p.add_argument('output_csv')
    a=p.parse_args();print(json.dumps(run_test(a.data_directory,a.model_path,a.output_csv),ensure_ascii=False))
