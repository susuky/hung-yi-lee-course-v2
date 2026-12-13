"""Two local Teaching Monster examples: real speech, MP4, SRT, PDF and HTTP.
Windows project .venv Python:
  python experiments/morning-bonus2026-local-pipeline.py demo
  python experiments/morning-bonus2026-local-pipeline.py serve --port 8765
"""
from pathlib import Path
import argparse,json,math,subprocess,threading,time,wave
from http.server import BaseHTTPRequestHandler,HTTPServer
from urllib.request import Request,urlopen
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent.parent
ASSET_ROOT=ROOT/'assets/examples/morning-bonus2026'
RESULT_ROOT=ROOT/'experiments/output/morning-bonus2026'
FFMPEG=Path(r'D:\TOBI-Windows-Downloader\tools\ffmpeg.exe')
FFPROBE=FFMPEG.with_name('ffprobe.exe')
SAMPLE_RATE=24000;FPS=24
BLUE='#1956a5';ORANGE='#c75b12';INK='#17304d'
REQUESTS=[
 {'request_id':'linear-beginner','course_requirement':'Explain slope and intercept in y = 2x + 3, including a worked example and a transfer question.','student_persona':'I am a 13-year-old beginner. I know arithmetic, but I have not learned coordinates or equations of a line.'},
 {'request_id':'linear-algebra','course_requirement':'Explain slope and intercept in y = 2x + 3, including a worked example and a transfer question.','student_persona':'I already know algebra, coordinates, and how to solve a linear equation. I want to infer a rule from two observations.'}]
def make_plan(request):
    beginner='beginner' in request['student_persona'].lower()
    if beginner:
        specs=[
          ('Two parts of the price','price','A bike rental costs three dollars to start, plus two dollars for every hour. The starting fee is paid once. Four hours therefore cost eight dollars for time, plus three dollars to start: eleven dollars.',['Start: $3','Each hour: $2','4 hours: $11']),
          ('What changes each hour?','table','Read down the table. At zero hours the cost is three dollars. At one hour it is five. At two hours it is seven. Each extra hour adds two dollars. That constant change is the slope.',['Hours x: 0, 1, 2, 3, 4','Cost y:  3, 5, 7, 9, 11','Every +1 hour gives +$2']),
          ('Turn the pattern into a rule','formula','Let x mean the number of hours, and y mean the total cost. Two times x pays for the hours. Adding three pays the starting fee. We write y equals two x plus three. For four hours, two times four plus three is eleven.',['y = 2x + 3','x = 4:  2 x 4 + 3 = 11','Multiply the hours, then add the fee.']),
          ('The graph keeps both parts','graph','Now place hours along the horizontal axis and dollars along the vertical axis. The line starts at zero hours and three dollars. This height is the intercept. Moving one hour to the right moves two dollars up, so the slope is two.',['Intercept: (0, 3)','Slope: +$2 / +1 hour','The line passes through (4, 11).']),
          ('Change the starting fee','transfer','Try a new starting fee of five dollars, while each hour still costs two dollars. Four hours now cost thirteen dollars. The new rule is y equals two x plus five. The line moves up by two dollars, and its slope stays the same.',['New rule: y = 2x + 5','4 hours: 2 x 4 + 5 = 13','Same slope; every price rises by $2.'])]
    else:
        specs=[
          ('Recover a rule from two points','slope','Suppose a rental costs five dollars after one hour and eleven dollars after four hours. The slope is the change in cost divided by the change in time: eleven minus five, over four minus one. Six divided by three gives two dollars per hour.',['Points: (1, 5) and (4, 11)','m = (11 - 5) / (4 - 1) = 2','Units: dollars per hour']),
          ('Use one point to find the intercept','intercept','Substitute the point one, five into y equals two x plus b. Five equals two plus b, so b equals three. The rule is y equals two x plus three. The intercept represents the cost at zero hours, even when neither observation was taken there.',['5 = 2 x 1 + b','b = 3','y = 2x + 3']),
          ('Read the two parameters','graph','On the graph, b equals three gives the vertical intercept. The slope of two tells us the rate of change. From one hour to four hours, time increases by three and cost increases by six. The ratio remains two.',['m = change in y / change in x','b = y when x = 0','From (1, 5) to (4, 11): 6 / 3 = 2']),
          ('Work backward from a price','inverse','If the total cost is seventeen dollars, solve seventeen equals two x plus three. Subtract the starting fee to get fourteen equals two x, then divide by two. The rental lasted seven hours. Dividing seventeen by two first would mix the fixed fee with the hourly cost.',['17 = 2x + 3','14 = 2x','x = 7 hours']),
          ('Change one parameter at a time','transfer','Raise the starting fee from three dollars to five while holding the hourly rate at two. The graph shifts up by two. At four hours, the cost rises from eleven to thirteen. The two lines are parallel because their slopes are equal.',['y = 2x + 3  ->  y = 2x + 5','At x = 4:  11 -> 13','Parallel lines: both slopes are 2'])]
    return {'request':request,'route':'arithmetic-first' if beginner else 'algebra-first','learning_objectives':['Explain slope as a rate of change','Interpret the intercept at x=0','Compute a cost and predict a changed starting fee'],'slides':[{'id':f'slide{i}','title':t,'visual':v,'narration':n,'points':p} for i,(t,v,n,p) in enumerate(specs,1)]}
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf',size)
def wrap(draw,text,x,y,width,size=32,color=INK,bold=False,spacing=12):
    f=font(size,bold);line='';yy=y
    for word in text.split():
        proposed=(line+' '+word).strip()
        if draw.textlength(proposed,font=f)>width and line:
            draw.text((x,yy),line,font=f,fill=color);yy+=size+spacing;line=word
        else:line=proposed
    if line:draw.text((x,yy),line,font=f,fill=color);yy+=size+spacing
    return yy
def graph(draw,second=False):
    x0,y0=735,565;w,h=440,330
    def pos(x,y):return (x0+x*w/6,y0-y*h/18)
    for x in range(7):
        a,b=pos(x,0),pos(x,18);draw.line([a,b],fill='#dbe4ef',width=1);draw.text((a[0]-6,a[1]+10),str(x),font=font(19),fill=INK)
    for y in range(0,19,3):
        a,b=pos(0,y),pos(6,y);draw.line([a,b],fill='#dbe4ef',width=1);draw.text((a[0]-35,a[1]-10),str(y),font=font(19),fill=INK)
    draw.line([pos(0,18),pos(0,0),pos(6,0)],fill=INK,width=3)
    draw.text((x0+330,y0+43),'hours x',font=font(21),fill=INK);draw.text((x0-24,y0-h-40),'cost y ($)',font=font(21),fill=INK)
    draw.line([pos(0,3),pos(6,15)],fill=BLUE,width=5)
    for x in range(5):
        a=pos(x,2*x+3);draw.ellipse((a[0]-6,a[1]-6,a[0]+6,a[1]+6),fill=BLUE)
    if second:draw.line([pos(0,5),pos(6,17)],fill=ORANGE,width=5)
    else:
        draw.line([pos(1,5),pos(2,5),pos(2,7)],fill=ORANGE,width=4)
        a=pos(1.4,5);draw.text((a[0]-5,a[1]+7),'+1',font=font(22,True),fill=ORANGE)
        a=pos(2,6);draw.text((a[0]+10,a[1]-10),'+2',font=font(22,True),fill=ORANGE)
def draw_slide(slide,index,total,path):
    im=Image.new('RGB',(1280,720),'#f5f8fc');d=ImageDraw.Draw(im)
    d.rectangle((0,0,1280,12),fill=BLUE);d.text((65,46),'LINEAR FUNCTIONS',font=font(21,True),fill=BLUE)
    wrap(d,slide['title'],65,94,1150,46,bold=True);d.rounded_rectangle((60,196,650,625),radius=20,fill='white')
    yy=235
    for point in slide['points']:yy=wrap(d,point,90,yy,535,34,spacing=13)+30
    visual=slide['visual']
    if visual in ['graph','transfer']:graph(d,visual=='transfer')
    elif visual=='table':
        for j,(x,y) in enumerate([(0,3),(1,5),(2,7),(3,9),(4,11)]):
            yy=250+j*62
            if j%2==0:d.rectangle((728,yy-7,1195,yy+51),fill='#e8eff8')
            d.text((770,yy),f'{x} h',font=font(33),fill=INK);d.text((1000,yy),'$'+str(y),font=font(33,True),fill=BLUE)
    elif visual=='price':
        for j,(label,value) in enumerate([('STARTING FEE','$3'),('FOUR HOURS','4 x $2'),('TOTAL','$11')]):
            yy=248+j*110;d.text((755,yy),label,font=font(22,True),fill=INK);d.text((1005,yy-10),value,font=font(43,True),fill=BLUE if j<2 else ORANGE)
    else:
        eqs={'formula':['y = 2x + 3','2 x 4 + 3','= 11'],'slope':['(11 - 5) / (4 - 1)','6 / 3','= 2'],'intercept':['5 = 2 x 1 + b','b = 5 - 2','= 3'],'inverse':['17 - 3 = 2x','14 / 2','= 7']}[visual]
        for j,eq in enumerate(eqs):d.text((755,275+j*105),eq,font=font(33 if len(eq)>17 else 46,True),fill=ORANGE if j==2 else BLUE)
    d.text((65,664),'A local generated lesson',font=font(19),fill='#586b81');d.text((1140,664),f'{index} / {total}',font=font(21),fill='#586b81')
    im.save(path);return im
def speak_slides(plan,out):
    ps=out/'speech.ps1'
    ps.write_text(r'''
param([string]$PlanPath)
Add-Type -AssemblyName System.Speech
$bonusPlan = Get-Content -Raw -Encoding UTF8 $PlanPath | ConvertFrom-Json
$bonusSpeaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$bonusSpeaker.SelectVoice("Microsoft Zira Desktop")
$bonusSpeaker.Rate = 0
$bonusFormat = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($bonusSlide in $bonusPlan.slides) {
    $bonusPath = Join-Path (Split-Path $PlanPath) ($bonusSlide.id + ".wav")
    $bonusSpeaker.SetOutputToWaveFile($bonusPath, $bonusFormat)
    $bonusSpeaker.Speak($bonusSlide.narration)
    $bonusSpeaker.SetOutputToNull()
}
$bonusSpeaker.Dispose()
'''.lstrip(),encoding='utf-8-sig')
    p=subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ps),str(out/'plan.json')],capture_output=True,text=True)
    if p.returncode:raise RuntimeError(p.stderr)
    chunks=[];timings=[]
    for slide in plan['slides']:
        with wave.open(str(out/(slide['id']+'.wav')),'rb') as w:
            rate=w.getframerate();channels=w.getnchannels();width=w.getsampwidth()
            if (rate,channels,width)!=(SAMPLE_RATE,1,2):raise ValueError((rate,channels,width))
            data=w.readframes(w.getnframes())
        original=len(data)//2
        target=math.ceil((original+round(.35*SAMPLE_RATE))/(SAMPLE_RATE//FPS))*(SAMPLE_RATE//FPS)
        data+=b'\0'*(2*(target-original));chunks.append(data)
        timings.append({'slide_id':slide['id'],'speech_seconds':original/SAMPLE_RATE,'clip_seconds':target/SAMPLE_RATE})
    with wave.open(str(out/'narration.wav'),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(SAMPLE_RATE);w.writeframes(b''.join(chunks))
    return timings
def srt_time(seconds):
    ms=round(seconds*1000);h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'
def write_subtitles(plan,timings,out):
    start=0.;cues=[]
    for i,(slide,timing) in enumerate(zip(plan['slides'],timings,strict=True),1):
        end=start+timing['speech_seconds'];cues.append(f"{i}\n{srt_time(start)} --> {srt_time(end)}\n{slide['narration']}\n")
        timing['start_seconds']=start;timing['speech_end_seconds']=end;start+=timing['clip_seconds']
    (out/'lesson.srt').write_text('\n'.join(cues),encoding='utf-8');return start
def probe(path):
    p=subprocess.run([str(FFPROBE),'-v','error','-show_format','-show_streams','-of','json',str(path)],capture_output=True,text=True,check=True)
    return json.loads(p.stdout)
def generate(request):
    begin=time.perf_counter();stage={};out=ASSET_ROOT/request['request_id'];out.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter();plan=make_plan(request);stage['planning']=time.perf_counter()-t
    (out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    t=time.perf_counter();images=[draw_slide(s,i,len(plan['slides']),out/(s['id']+'.png')) for i,s in enumerate(plan['slides'],1)];stage['slides']=time.perf_counter()-t
    t=time.perf_counter();timings=speak_slides(plan,out);stage['speech']=time.perf_counter()-t
    t=time.perf_counter();duration=write_subtitles(plan,timings,out);images[0].save(out/'handout.pdf',save_all=True,append_images=images[1:],resolution=144.0);stage['subtitles_and_pdf']=time.perf_counter()-t
    t=time.perf_counter();args=[str(FFMPEG),'-hide_banner','-loglevel','error','-y']
    for slide,timing in zip(plan['slides'],timings,strict=True):args+=['-loop','1','-framerate',str(FPS),'-t',str(timing['clip_seconds']),'-i',str(out/(slide['id']+'.png'))]
    n=len(plan['slides'])
    args+=['-i',str(out/'narration.wav'),'-filter_complex_threads','2','-filter_complex',''.join(f'[{i}:v]' for i in range(n))+f'concat=n={n}:v=1:a=0[v]','-map','[v]','-map',f'{n}:a','-t',str(duration),'-r',str(FPS),'-c:v','libx264','-preset','veryfast','-crf','24','-pix_fmt','yuv420p','-c:a','aac','-ar',str(SAMPLE_RATE),'-b:a','64k','-threads','2','-movflags','+faststart',str(out/'lesson.mp4')]
    subprocess.run(args,check=True);stage['video_encoding']=time.perf_counter()-t
    metadata=probe(out/'lesson.mp4');(out/'ffprobe.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    result={'request':request,'route':plan['route'],'slide_count':n,'narration_words':sum(len(s['narration'].split()) for s in plan['slides']),'planned_duration_seconds':duration,'stage_seconds':stage,'elapsed_seconds':time.perf_counter()-begin,'timings':timings,'output_dir':out.relative_to(ROOT).as_posix(),'files':{name:(out/name).stat().st_size for name in ['lesson.mp4','lesson.srt','handout.pdf']},'media':{'duration_seconds':float(metadata['format']['duration']),'video':[{k:s.get(k) for k in ['codec_name','width','height','avg_frame_rate']} for s in metadata['streams'] if s['codec_type']=='video'],'audio':[{k:s.get(k) for k in ['codec_name','sample_rate','channels']} for s in metadata['streams'] if s['codec_type']=='audio']}}
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');return result
RESULTS=[]
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        if self.path!='/v1/video/generate':self.send_error(404);return
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])));result=generate(request);RESULTS.append(result)
        base=f'http://127.0.0.1:{self.server.server_port}/files/{request["request_id"]}'
        response={'video_url':base+'/lesson.mp4','subtitle_url':base+'/lesson.srt','supplementary_url':[base+'/handout.pdf']};data=json.dumps(response).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        parts=self.path.strip('/').split('/')
        if len(parts)!=3 or parts[0]!='files' or parts[2] not in ['lesson.mp4','lesson.srt','handout.pdf']:self.send_error(404);return
        path=ASSET_ROOT/parts[1]/parts[2]
        if not path.exists():self.send_error(404);return
        kind={'lesson.mp4':'video/mp4','lesson.srt':'application/x-subrip','handout.pdf':'application/pdf'}[parts[2]]
        data=path.read_bytes();self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
def demo():
    ASSET_ROOT.mkdir(parents=True,exist_ok=True);RESULT_ROOT.mkdir(parents=True,exist_ok=True)
    (RESULT_ROOT/'requests.json').write_text(json.dumps(REQUESTS,ensure_ascii=False,indent=2),encoding='utf-8')
    server=HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();observations=[]
    try:
        for payload in REQUESTS:
            start=time.perf_counter();req=Request(f'http://127.0.0.1:{server.server_port}/v1/video/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
            with urlopen(req,timeout=1800) as r:response=json.load(r);status=r.status
            elapsed=time.perf_counter()-start;downloads=[]
            for field,url in [('video_url',response['video_url']),('subtitle_url',response['subtitle_url']),('supplementary_url',response['supplementary_url'][0])]:
                with urlopen(url,timeout=30) as r:downloads.append({'field':field,'status':r.status,'content_type':r.headers.get('Content-Type'),'bytes_read':len(r.read())})
            observations.append({'request_id':payload['request_id'],'post_status':status,'post_elapsed_seconds':elapsed,'response':response,'downloads':downloads})
            print(json.dumps({'request_id':payload['request_id'],'post_elapsed_seconds':round(elapsed,3),'media':RESULTS[-1]['media'],'downloads':downloads}),flush=True)
    finally:server.shutdown();server.server_close();thread.join()
    report={'runtime':'Windows, local Microsoft Zira Desktop, Python/Pillow/FFmpeg','speech_sample_rate':SAMPLE_RATE,'network_scope':'two HTTP POST requests and six GET requests on loopback only','request_count':len(REQUESTS),'results':RESULTS,'http':observations}
    (RESULT_ROOT/'pipeline-results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('COMPLETE',RESULT_ROOT/'pipeline-results.json',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['demo','serve']);ap.add_argument('--port',type=int,default=8765);a=ap.parse_args()
    if a.mode=='demo':demo()
    else:
        ASSET_ROOT.mkdir(parents=True,exist_ok=True);server=HTTPServer(('127.0.0.1',a.port),Handler);print(f'POST http://127.0.0.1:{a.port}/v1/video/generate',flush=True)
        try:server.serve_forever()
        finally:server.server_close()
