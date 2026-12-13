"""Extract original tutorial audio features; existing feature files are reused.
The first real extraction and its runtime are preserved in dataset.json.
"""
from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.io import wavfile
from statistical_voice_conversion2019_dsp import extract_world,highpass
PROJECT=Path(__file__).resolve().parents[1]
BASE=PROJECT/'experiments/output/statistical-voice-conversion-2019'
BASE.mkdir(parents=True,exist_ok=True)
FEAT=BASE/'features';FEAT.mkdir(exist_ok=True)
ROOT=PROJECT/'sources/data/interspeech2019-vcc2018-subset/wav'
records=[]
start=time.perf_counter()
for speaker,lo,hi in [('VCC2SM1',50,190),('VCC2TF1',140,320)]:
 for path in sorted((ROOT/speaker).glob('*.wav')):
  dest=FEAT/(speaker+'-'+path.stem+'.npz')
  fs,pcm=wavfile.read(path)
  if not dest.exists():
   x=highpass(pcm,fs); features=extract_world(x,fs,lo,hi)
   np.savez_compressed(dest,**features,filtered_waveform=x,pcm=pcm)
  else:
   with np.load(dest) as z:features={k:z[k] for k in ['f0','mcep']}
  rec={'speaker':speaker,'id':path.stem,'split':'train' if path.stem.startswith('1') else 'eval',
       'source':path.relative_to(PROJECT).as_posix(),'sample_rate':fs,'samples':len(pcm),'seconds':len(pcm)/fs,
       'frames':len(features['f0']),'voiced_frames':int((features['f0']>0).sum()),'mcep_dim':features['mcep'].shape[1],
       'features':dest.relative_to(PROJECT).as_posix()}
  records.append(rec);print(json.dumps(rec),flush=True)
meta={'rows':records,'config':{'fs':22050,'hop_samples':110,'frame_period_ms':110/22050*1000,'fftlen':1024,'mcep_order':34,'alpha':.455,'power_threshold_db':-15,'source_f0_range':[50,190],'target_f0_range':[140,320],'highpass_hz':70,'highpass_taps':255,'feature_implementation':'WORLD pyworld0.3.5; portable recurrence port of pysptk sp2mc/freqt','training_ids':[str(10000+i) for i in range(1,21)],'evaluation_ids':[str(30000+i) for i in range(1,6)]},'seconds_elapsed':time.perf_counter()-start}
if not (BASE/'dataset.json').exists():
 (BASE/'dataset.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
(BASE/'feature-extraction-latest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
print('DONE',meta['seconds_elapsed'],flush=True)
