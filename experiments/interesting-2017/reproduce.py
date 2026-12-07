"""Reload all 24 measured runs; repeat predictions, input searches and calculations."""
from pathlib import Path
import json
import numpy as np
import torch
from train import make_model, evaluate, estimated_csr, write_json
from mechanics import run_all

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def run():
    data=np.load(ROOT/'data/digits-split.npz')
    x=data['x'];y=data['y'];split={k:data[k] for k in ['train','dev','test']}
    tr=np.load(ROOT/'data/transformations.npz');noise=np.load(ROOT/'data/noise-labels.npz')
    features={'clean':x,'shared_pixel_permutation':x[:,tr['shared_permutation']],
      'per_image_pixel_permutation':np.take_along_axis(x,tr['per_image_permutation'],axis=1),
      'gaussian_inputs':tr['gaussian'],'random_labels':x}
    records=[];prediction_count=0;max_ce_difference=0.;max_teacher_logit_difference=0.
    for folder in sorted(OUT.iterdir()):
        if not folder.is_dir() or not (folder/'result.json').exists():continue
        stored=read(folder/'result.json');name=stored['name']
        xx=torch.from_numpy(np.asarray(features.get(name,x),dtype=np.float32))
        yy=tr['random_y'] if name=='random_labels' else (noise[name] if name.startswith('noise-') else y)
        yy=torch.from_numpy(np.asarray(yy,dtype=np.int64))
        model=make_model(stored['width'],stored['depth'])
        row={'name':name,'selected_epoch':stored['selected_epoch'],'parameters':stored['parameter_count']}
        for phase,filename in [('final','final.pt'),('selected','best-dev.pt')]:
            model.load_state_dict(torch.load(folder/filename,map_location='cpu',weights_only=True))
            measured={part:evaluate(model,xx,yy,torch.from_numpy(split[part])) for part in split}
            for part,value in measured.items():
                previous=stored[phase][part]
                assert value['predictions']==previous['predictions'],(name,phase,part,'prediction')
                assert value['correct']==previous['correct'],(name,phase,part,'correct')
                diff=abs(value['cross_entropy']-previous['cross_entropy'])
                assert diff<1e-6,(name,phase,part,'CE',diff)
                max_ce_difference=max(max_ce_difference,diff);prediction_count+=value['count']
            row[phase]={part:{k:v for k,v in value.items() if k!='predictions'} for part,value in measured.items()}
            if name.startswith('noise-'):
                true_train=evaluate(model,xx,torch.from_numpy(y),torch.from_numpy(split['train']))
                assert true_train['predictions']==stored['true_training_labels'][phase]['predictions']
                assert true_train['correct']==stored['true_training_labels'][phase]['correct']
            if phase=='selected' and name.startswith('teacher-'):
                model.eval()
                with torch.no_grad():logits=model(torch.from_numpy(x)).numpy()
                diff=float(np.max(np.abs(logits-np.load(folder/'teacher-logits.npy'))))
                assert diff<1e-6,(name,'teacher logits',diff)
                max_teacher_logit_difference=max(max_teacher_logit_difference,diff)
        records.append(row)

    manifest=read(OUT/'manifest-all.json')
    dev_indices=split['dev'][:128];small=torch.from_numpy(x[dev_indices])
    sweeps=[];saved_searches=[]
    for rate,item in manifest['noise'].items():
        name=item['run'];model=make_model()
        model.load_state_dict(torch.load(OUT/name/'final.pt',map_location='cpu',weights_only=True))
        for radius in [.01,.03,.1]:
            record,witness,found,base=estimated_csr(model,small,radius=radius,step_size=radius/5)
            with torch.no_grad():changed=model(torch.from_numpy(witness)).argmax(1).numpy()!=base
            assert np.array_equal(changed,found),(name,radius,'witness changes')
            assert np.max(np.abs(witness-small.numpy()))<=radius+1e-6
            assert witness.min()>=0 and witness.max()<=1
            record.update(run=name,replacement_rate=float(rate))
            sweeps.append(record)
            np.savez_compressed(OUT/name/('csr-radius-'+str(radius)+'.npz'),
              x=small.numpy(),witness=witness,found=found,base_prediction=base,dev_indices=dev_indices)
            if radius==.1:
                old=np.load(OUT/name/'csr-final.npz');old_record=read(OUT/name/'result.json')['csr'][-1]
                assert record['found']==old_record['found']
                assert np.array_equal(found,old['found'])
                assert np.allclose(witness,old['witness'],atol=1e-7,rtol=0)
                saved_searches.append({'run':name,'found':record['found'],'total':128,'saved_witnesses_repeated':True})
    mechanics=run_all();write_json(OUT/'mechanics.json',mechanics)
    result={'status':'passed','runs':len(records),'updates_in_saved_training_runs':sum(read(OUT/r['name']/'result.json')['updates'] for r in records),
      'predictions_recomputed':prediction_count,'max_cross_entropy_difference':max_ce_difference,
      'max_teacher_logit_difference':max_teacher_logit_difference,
      'split':{k:len(v) for k,v in split.items()},'records':records,'saved_csr':saved_searches,
      'csr_radius_sweep':sweeps,'mechanics_groups':list(mechanics),
      'evaluation':'Reload final and dev-selected weights; evaluate each stored split without checkpoint reselection.'}
    assert len(records)==24
    write_json(OUT/'reproduced.json',result);write_json(OUT/'csr-radius-sweep.json',sweeps)
    return result

def plot_radius():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    rows=read(OUT/'csr-radius-sweep.json');fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
    for color,rate in zip(['#176f68','#377eb8','#9c6b20','#9860a8','#bc5147'],[0.,.2,.4,.6,.8]):
        selected=[r for r in rows if r['replacement_rate']==rate]
        ax.plot([r['radius'] for r in selected],[r['ratio'] for r in selected],'o-',color=color,label='replace '+str(rate))
    ax.set(xlabel='Input radius in [0,1] pixel scale',ylabel='Estimated CSR',
      title='The same 128 dev inputs, final weights and 2 x 15 search steps',ylim=(0,1.05))
    ax.set_xticks([.01,.03,.1]);ax.grid(alpha=.2);ax.legend(title='Training-label replacement',fontsize=9)
    fig.savefig(ROOT/'figures/csr-radius-sweep.png',dpi=155,bbox_inches='tight');plt.close(fig)
    assets=ROOT.parent.parent/'assets/experiments/interesting-2017'
    if assets.parent.exists():
        import shutil
        assets.mkdir(exist_ok=True);shutil.copy2(ROOT/'figures/csr-radius-sweep.png',assets/'csr-radius-sweep.png')

if __name__=='__main__':
    result=run();plot_radius()
    print(json.dumps({k:result[k] for k in ['status','runs','updates_in_saved_training_runs','predictions_recomputed','max_cross_entropy_difference','max_teacher_logit_difference','saved_csr','csr_radius_sweep']},ensure_ascii=False),flush=True)
