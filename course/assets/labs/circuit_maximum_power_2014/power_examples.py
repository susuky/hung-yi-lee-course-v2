"""Lecture 9: four exact calculations. Inputs use SI units; strings preserve fractions.
M04 evaluates a prescribed diode voltage against the linear source network.
The original diode characteristic is read from slide 33, not synthesized here.
"""
from pathlib import Path
import argparse
import json
import sympy as s

def Q(x):
    return s.Rational(str(x))
def parallel(a,b):
    return a*b/(a+b)
def pack(x):
    if isinstance(x,dict):
        return {k:pack(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [pack(v) for v in x]
    if isinstance(x,s.Basic):
        z=s.simplify(x)
        return {'exact':str(z),'value':float(z)}
    return x

def basic_power(p):
    V,R=Q(p['voltage_V']),Q(p['source_ohm'])
    rows=[]
    for raw in p['loads_ohm']:
        L=Q(raw);i=V/(R+L);v=i*L
        pl=i*i*L;pr=i*i*R;pin=V*i
        rows.append({'load_ohm':L,'ratio':L/R,'voltage_V':v,'current_A':i,
                     'load_W':pl,'internal_W':pr,'input_W':pin,'efficiency':pl/pin,
                     'power_balance_W':pl+pr-pin})
    return {'voltage_V':V,'source_ohm':R,'best_load_ohm':R,'maximum_W':V*V/(4*R),
            'short_circuit_power_scale_W':V*V/R,'matched_efficiency':s.Rational(1,2),
            'norton_A':V/R,'rows':rows}

def ladder(p):
    r1,r2,a,b,r3=[Q(p[k]) for k in ['r1_ohm','r2_ohm','link1_ohm','link2_ohm','r3_ohm']]
    v1,v2,v3,J=[Q(p[k]) for k in ['v1_V','v2_V','v3_V','current_up_A']]
    rp=parallel(r1,r2);v_first=(v1/r1+v2/r2)/(1/r1+1/r2);r_first=rp+a
    v_second=v_first+J*r_first;r_second=r_first+b
    rt=parallel(r_second,r3)
    voc=(v_second/r_second+v3/r3)/(1/r_second+1/r3)
    isc=v_second/r_second+v3/r3
    rows=[]
    for label,L in [('open',None),('short',s.S.Zero),('half_match',rt/2),('matched',rt),('double_match',2*rt)]:
        if L==0:
            A=s.Matrix([[1/r1+1/r2+1/a,-1/a],[-1/a,1/a+1/b]])
            z=A.inv()*s.Matrix([v1/r1+v2/r2,J])
            va,vb,vc=z[0],z[1],s.S.Zero
            il=vb/b+v3/r3
        else:
            g=s.S.Zero if L is None else 1/L
            A=s.Matrix([[1/r1+1/r2+1/a,-1/a,0],
                        [-1/a,1/a+1/b,-1/b],
                        [0,-1/b,1/b+1/r3+g]])
            va,vb,vc=A.inv()*s.Matrix([v1/r1+v2/r2,J,v3/r3])
            il=s.S.Zero if L is None else vc/L
        i1,i2,iab,ibc,i3=(va-v1)/r1,(va-v2)/r2,(va-vb)/a,(vb-vc)/b,(vc-v3)/r3
        powers={'R1':r1*i1*i1,'R2':r2*i2*i2,'link1':a*iab*iab,'link2':b*ibc*ibc,
                'R3':r3*i3*i3,'load':vc*il,'V1':v1*i1,'V2':v2*i2,'V3':v3*i3,'current_source':-vb*J}
        kcl=[i1+i2+iab,-iab+ibc-J,-ibc+i3+il]
        eqv=voc-rt*il
        total=s.simplify(sum(powers.values()))
        assert total==0 and all(s.simplify(x)==0 for x in kcl)
        assert s.simplify(eqv-vc)==0
        rows.append({'case':label,'load_ohm':L,'VA_V':va,'VB_V':vb,'VC_V':vc,'load_A':il,
                     'branch_A':{'R1_down':i1,'R2_down':i2,'A_to_B':iab,'B_to_C':ibc,'R3_down':i3},
                     'absorbed_W':powers,'all_power_sum_W':total,'kcl_A':kcl,
                     'equivalent_voltage_V':eqv,'equivalent_internal_W':rt*il*il,
                     'actual_internal_resistor_W':sum(powers[k] for k in ['R1','R2','link1','link2','R3'])})
    return {'stage1':{'voltage_V':v_first,'resistance_ohm':r_first},
            'stage2':{'voltage_V':v_second,'resistance_ohm':r_second},
            'voc_V':voc,'rt_ohm':rt,'isc_A':isc,'maximum_W':voc*voc/(4*rt),'rows':rows}

def shunt_original(p):
    V,a,b=[Q(p[k]) for k in ['voltage_V','series_ohm','shunt_ohm']]
    voc=V*b/(a+b);rt=parallel(a,b);r_eta=s.sqrt(rt*b)
    rows=[]
    for label,L in [('half_match',rt/2),('matched',rt),('double_match',2*rt),('best_original_efficiency',r_eta),('nine_match',9*rt)]:
        v=s.simplify((V/a)/(1/a+1/b+1/L))
        isrc=(V-v)/a;ish=v/b;il=v/L
        pl=v*il;pa=a*isrc*isrc;pb=b*ish*ish;pin=V*isrc;peq=rt*il*il
        assert s.simplify(pa+pb+pl-pin)==0
        assert s.simplify(v-(voc-rt*il))==0
        rows.append({'case':label,'load_ohm':L,'load_V':v,'load_A':il,'source_A':isrc,'shunt_A':ish,
                     'load_W':pl,'series_W':pa,'shunt_W':pb,'source_supplied_W':pin,
                     'original_efficiency':s.simplify(pl/pin),'equivalent_internal_W':peq,
                     'equivalent_source_supplied_W':voc*il,'equivalent_efficiency':s.simplify(pl/(voc*il)),
                     'power_balance_W':s.simplify(pa+pb+pl-pin)})
    return {'voc_V':voc,'rt_ohm':rt,'best_load_power_ohm':rt,'best_original_efficiency_load_ohm':r_eta,
            'maximum_load_W':voc*voc/(4*rt),'rows':rows}

def diode_source(p):
    V1,V2,R1,R2,R3=[Q(p[k]) for k in ['v1_V','v2_V','r1_ohm','r2_ohm','r3_ohm']]
    voc=(V1/R1+V2/R2)/(1/R1+1/R2);rt=R3+parallel(R1,R2)
    rows=[]
    for raw in p['prescribed_diode_V']:
        vd=Q(raw);v2=(V1/R1+V2/R2+vd/R3)/(1/R1+1/R2+1/R3)
        i1=(v2-V1)/R1;i2=(v2-V2)/R2;id=(v2-vd)/R3
        powers={'R1':R1*i1*i1,'R2':R2*i2*i2,'R3':R3*id*id,'diode':vd*id,'V1':V1*i1,'V2':V2*i2}
        assert s.simplify(i1+i2+id)==0 and s.simplify(sum(powers.values()))==0
        assert s.simplify(id-(voc-vd)/rt)==0
        rows.append({'prescribed_diode_V':vd,'node2_V':v2,'diode_A':id,'diode_mA':1000*id,
                     'load_line_A':(voc-vd)/rt,'absorbed_W':powers,'power_balance_W':s.simplify(sum(powers.values()))})
    return {'voc_V':voc,'rt_ohm':rt,'isc_A':voc/rt,'isc_mA':1000*voc/rt,'rows':rows,
            'original_slide33_graph_reading':p.get('original_slide33_graph_reading')}

def compute(data):
    return pack({'M01':basic_power(data['M01']),'M02':ladder(data['M02']),
                 'M03':shunt_original(data['M03']),'M04':diode_source(data['M04'])})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    args=ap.parse_args();data=json.loads(Path(args.input).read_text('utf-8'))
    result=compute(data);Path(args.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps({'output':args.output,'groups':list(result),'maximum_W':{k:result[k].get('maximum_W',result[k].get('maximum_load_W')) for k in ['M01','M02','M03']},'diode':result['M04']['rows'][0]['diode_mA']},ensure_ascii=False))
if __name__=='__main__':
    main()
