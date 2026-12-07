"""Execute the portable notebook and retain its actual outputs."""
from pathlib import Path
import base64,contextlib,io,json,os,platform,time,traceback
BASE=Path(__file__).resolve().parent
def run():
    os.chdir(BASE)
    path=BASE/'follow-along.ipynb'
    notebook=json.loads(path.read_text(encoding='utf-8'))
    namespace={'__name__':'__notebook__'}
    records=[];number=0;image_count=0;error_count=0
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        number+=1;images=[]
        namespace['_collect_image']=lambda p:images.append(Path(p))
        output=io.StringIO();start=time.perf_counter();error=None
        print(f'Running cell {number}',flush=True)
        try:
            with contextlib.redirect_stdout(output):
                exec(compile(''.join(cell['source']),f'<a3-cell-{number}>','exec'),namespace)
        except Exception as exc:
            error=exc
            traceback.print_exc(file=output)
        cell['execution_count']=number
        cell['outputs']=[]
        if output.getvalue():
            cell['outputs'].append({'output_type':'stream','name':'stdout','text':output.getvalue().splitlines(True)})
        for p in images:
            cell['outputs'].append({'output_type':'display_data','metadata':{},
                                   'data':{'image/png':base64.b64encode(p.read_bytes()).decode('ascii'),
                                           'text/plain':[p.name]}})
        image_count+=len(images)
        if error is not None:
            error_count+=1
            cell['outputs'].append({'output_type':'error','ename':type(error).__name__,
                                    'evalue':str(error),'traceback':output.getvalue().splitlines()})
        records.append({'cell':number,'seconds':round(time.perf_counter()-start,4),
                        'images':len(images),'error':None if error is None else str(error)})
        notebook['metadata']['language_info']['version']=platform.python_version()
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        print('Completed',records[-1],flush=True)
        if error is not None:raise error
    result={'code_cells':number,'errors':error_count,'embedded_images':image_count,
            'cells':records,'total_seconds':round(sum(r['seconds'] for r in records),4)}
    (BASE/'outputs/notebook-execution.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result
if __name__=='__main__':run()
