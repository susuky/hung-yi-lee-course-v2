from pathlib import Path
import sys,subprocess,json,importlib.metadata
root=Path('.').resolve()
sys.path.insert(0,str(root/'.qa/morning-coursetools2026-gdown'))
import gdown
out=root/'experiments/output/morning-coursetools2026/downloaded-colab-tutorial.ipynb'
argv=['gdown','14CEwML9XSpxSvZoHfvZTB1h8ZWC8CYyT','-O',str(out),'--no-cookies']
code="import sys,runpy;sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_module('gdown',run_name='__main__')"
r=subprocess.run([sys.executable,'-c',code,str(root/'.qa/morning-coursetools2026-gdown'),*argv],capture_output=True,text=True,encoding='utf-8')
record={'package_version':importlib.metadata.version('gdown'),'arguments':argv,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
if r.returncode==0:
 d=json.loads(out.read_text(encoding='utf-8'));record.update({'nbformat':d['nbformat'],'cells':len(d['cells']),'first_cell':''.join(d['cells'][0]['source'])})
(root/'experiments/output/morning-coursetools2026/gdown-result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False,indent=2))
