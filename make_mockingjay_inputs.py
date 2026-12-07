from pathlib import Path
import json,math
R=Path(__file__).resolve().parent
L=R/'assets/labs/conference_asr_separation_2020'
D=L/'mockingjay'
D.mkdir(parents=True,exist_ok=True)
source=json.loads((R/'sources/notes/20261123-conference-asr-separation-full-mockingjay-original-tables.json').read_text(encoding='utf-8'))
base={
'J01':{'X':[[i/10,(-1)**i*(i+1)/20] for i in range(11)],'R':3,'selected_stacked':[1],'replacement_stacked':[0],'population_frames':20,'selected_count':3,'policy':[.8,.1,.1],'legacy_N':40,'legacy_C':3,'legacy_proportion':.15,'legacy_starts':[1,2],'legacy_donors':[10,20]},
'J02':{'X':[[1,.2],[.4,-.6],[-.3,.8],[.7,.5]],'selected':[1,2],'E':[[.7,-.2],[.3,.8]],'Q':[[.5,.1],[-.2,.6]],'K':[[-.4,.7],[.8,.2]],'V':[[.9,-.3],[.2,.5]],'R':[[.6,.2],[-.1,.8]],'b':[.05,-.1],'eta':.05,'positional_encoding':[[math.sin(i),math.cos(i)] for i in range(4)]},
'J03':{'layers':[[[.2,.8],[.7,-.3]],[[.6,-.1],[-.4,.9]],[[.3,.5],[.8,.2]]],'weights':[.5,.2,.3],'w':[.6,-.3],'b':.1,'labels':[1,0],'eta':.2},
'J04':{'X':[[.8,.2],[-.3,.7],[.4,-.6],[-.5,-.2]],'target':[[.6,.3],[-.2,.9],[.5,-.4],[-.3,-.1]],'selected':[0,2],'encoder_W':[[.4,-.2],[.3,.5]],'encoder_b':[.1,-.05],'decoder_W':[[.5,.2],[-.1,.4]],'decoder_b':[.05,-.1],'pretrain_eta':.08,'pretrain_steps':4,'labels':[0,1,1,0],'head_w':[.3,-.4],'head_b':.05,'downstream_eta':.2,'downstream_steps':6},
'J05':{'sequence_frames':900,'input_dim':160,'hidden_dim':768,'ff_dim':3072,'heads':12,'variants':[{'name':'Base','layers':3,'R':1},{'name':'Large','layers':12,'R':3}],'total_steps':500000,'warmup_fraction':.07,'peak_lr':.0004,'probe_steps':[0,1,17500,35000,250000,500000]},
'J06':{'original':source,'baseline':'Mel'}
}
custom=json.loads(json.dumps(base))
custom['J01'].update({'X':[[i/8,(-1)**i*(i+2)/10] for i in range(15)],'R':2,'selected_stacked':[1,4],'replacement_stacked':[3,0],'population_frames':40,'selected_count':6,'legacy_N':30,'legacy_C':2,'legacy_proportion':.2,'legacy_starts':[1,2,9],'legacy_donors':[10,13,16]})
custom['J02'].update({'X':[[.2,-.4],[.8,.1],[-.6,.3],[.5,.9]],'selected':[0,2],'E':[[.5,.3],[-.4,.6]],'Q':[[.3,-.2],[.4,.7]],'K':[[.6,.2],[-.1,.5]],'V':[[.7,.1],[-.3,.8]],'R':[[.4,-.2],[.3,.6]],'b':[-.05,.08],'eta':.03})
custom['J03'].update({'layers':[[[.4,-.2],[.1,.9]],[[.7,.5],[-.6,.2]],[[-.1,.8],[.3,.6]]],'weights':[.2,.5,.3],'w':[-.4,.7],'b':-.05,'labels':[0,1],'eta':.15})
custom['J04'].update({'X':[[.6,-.4],[.2,.8],[-.7,.3],[-.3,-.5]],'target':[[.5,-.2],[.1,.6],[-.4,.4],[-.2,-.3]],'selected':[1,3],'encoder_W':[[.3,.2],[-.4,.6]],'encoder_b':[-.1,.08],'decoder_W':[[.4,-.3],[.2,.5]],'decoder_b':[-.05,.1],'pretrain_eta':.05,'pretrain_steps':5,'labels':[1,0,0,1],'head_w':[.5,-.2],'head_b':-.1,'downstream_eta':.15,'downstream_steps':7})
custom['J05'].update({'sequence_frames':10,'input_dim':4,'hidden_dim':12,'ff_dim':48,'heads':3,'variants':[{'name':'Small','layers':2,'R':1},{'name':'Stacked','layers':4,'R':3}],'total_steps':1000,'warmup_fraction':.1,'peak_lr':.01,'probe_steps':[0,1,50,100,550,1000]})
custom['J06']['baseline']='APC'
for name,v in [('default',base),('custom',custom)]:
 (D/f'inputs-{name}.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Saved two complete input dictionaries')
