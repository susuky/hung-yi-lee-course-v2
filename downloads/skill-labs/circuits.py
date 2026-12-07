"""Run: python circuits.py.
12 V -- R1 -- A -- R3 -- B; R2 connects A to ground, RL connects B to ground.
All resistance values are ohms; voltage in V and power in W.
"""
import json
VS=12.0;R1=1000.0;R2=2000.0;R3=500.0
LOADS=[250.0,500.0,1000.0,R3+R1*R2/(R1+R2),2000.0,4000.0]
def solve(load):
    aa=1/R1+1/R2+1/R3;ab=-1/R3;bb=1/R3+1/load
    determinant=aa*bb-ab*ab
    va=(VS/R1)*bb/determinant;vb=-(VS/R1)*ab/determinant
    source_current=(VS-va)/R1
    powers=[(VS-va)**2/R1,va**2/R2,(va-vb)**2/R3,vb**2/load]
    vth=VS*R2/(R1+R2);rth=R3+R1*R2/(R1+R2)
    return {"load_ohm":load,"va_volt":va,"vb_volt":vb,"load_power_watt":powers[-1],
            "kcl_max_amp":max(abs((va-VS)/R1+va/R2+(va-vb)/R3),abs((vb-va)/R3+vb/load)),
            "power_balance_watt":VS*source_current-sum(powers),
            "thevenin_voltage_error":vb-vth*load/(rth+load)}
def run():
    vth=VS*R2/(R1+R2);rth=R3+R1*R2/(R1+R2)
    return {"vth":vth,"rth":rth,"maximum_load_power":vth*vth/(4*rth),"runs":[solve(load) for load in LOADS]}
if __name__=="__main__":print(json.dumps(run(),indent=2))
