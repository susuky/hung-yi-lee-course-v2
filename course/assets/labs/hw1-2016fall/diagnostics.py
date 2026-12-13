"""Rebuild diagnostics from the current saved training output."""
import json,numpy as np
import air_quality as a

def main():
    r=a.OUTPUT;d=np.load(r/"data.npz");s=json.loads((r/"summary.json").read_text(encoding="utf-8"))
    all9="all9-lambda0";w=np.load(r/"models"/all9/"weights.npz");z,_,_=a.design(a.features(d["windows"],"all9"),w["mu"],w["scale"]);p=z@w["best"]
    ix=d["heldout"];last=d["windows"][:,9,-1];err=p-d["y"];le=last-d["y"]
    picked={"largest_abs_error":int(ix[np.argmax(abs(err[ix]))]),"largest_gain_over_last":int(ix[np.argmax(le[ix]**2-err[ix]**2)]),"largest_loss_to_last":int(ix[np.argmax(err[ix]**2-le[ix]**2)]),"highest_target":int(ix[np.argmax(d["y"][ix])])}
    cases=[]
    for reason,row in picked.items():
        c=z[row,1:]*w["best"][1:];parts=c.reshape(18,9)
        cases.append({"reason":reason,"row":row,"month":int(d["month"][row]),"target_day":int(d["target_hour"][row]//24+1),"target_hour":int(d["target_hour"][row]%24),"y":float(d["y"][row]),"prediction":float(p[row]),"last_pm25":float(last[row]),"residual":float(err[row]),"bias":float(w["best"][0]),"contribution_by_sensor":parts.sum(1),"contribution_by_feature":c,"raw_window":d["windows"][row],"standardized_features":z[row,1:]})
    monthly=[]
    for m in range(1,13):
        jj=np.flatnonzero(d["month"]==m)
        monthly.append({"month":m,"y_mean":float(d["y"][jj].mean()),"y_std":float(d["y"][jj].std()),"linear":a.evaluate(d["y"][jj],p[jj]),"last":a.evaluate(d["y"][jj],last[jj]),"negative_targets":int((d["y"][jj]<0).sum())})
    raw_w=w["best"][1:]/w["scale"];raw_b=float(w["best"][0]-w["mu"]@raw_w)
    rec={"checkpoint":"models/all9-lambda0/weights.npz best","cases":cases,"monthly":monthly,"raw_coefficients":raw_w,"raw_bias":raw_b,"feature_names":a.feature_names("all9"),"raw_conversion_max_abs_diff":float(np.max(abs(raw_b+a.features(d["windows"],"all9")@raw_w-p))),"selected_validation_gap":float(next(m for m in s["models"] if m["id"]=="all9-lambda0")["metrics"]["best_validation"]["rmse"]-next(m for m in s["models"] if m["id"]==s["selection"]["kaggle_best"])["metrics"]["best_validation"]["rmse"])}
    a.json_save(r/"diagnostics.json",rec)
    np.savez_compressed(r/"diagnostic-predictions.npz",linear_all=p,last_all=last)
    return rec

if __name__=="__main__":
    r=main();print("Saved",len(r["cases"]),"cases")
