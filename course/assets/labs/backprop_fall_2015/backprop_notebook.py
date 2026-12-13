"""Readable notebook tables for all eighteen backpropagation examples."""
from html import escape
import numpy as np
from backprop_render import table, matrix, forward_tables, backward_tables, leaf_rows, number
from backprop_core import vector
LOSS={"l2":"L2 距離","sse":"平方誤差","half_sse":"半平方誤差"}
def fold(title,body):
    return "<details><summary>"+escape(title)+"</summary>"+body+"</details>"
def layer_inputs(layers):
    return "".join(matrix(l["W"],f"W{i+1}：接收單元 × 來源單元","接收","來源 ")+matrix(l["b"],f"b{i+1}") for i,l in enumerate(layers))
def fd_html(value,caption):
    rows=value["rows"]
    return table(["參數","解析梯度","五點差分","絕對差"],
        [[r["parameter"],r["analytic"],r["finite_difference"],r["absolute_error"]] for r in rows],caption)
def input_fd_html(value,caption):
    return table(["資料","輸入座標","解析梯度","五點差分","絕對差"],
      [[r["sample"],r["feature"],r["analytic"],r["finite_difference"],r["absolute_error"]] for r in value["rows"]],caption)
def render_group(g):
    name=g["id"];inp=g["inputs"];o=g["outputs"];html=""
    if name=="chain-one-path":
        labels={"y":"y=x²","z":"z=3y+1","dy_dx":"dy/dx","dz_dy":"dz/dy","dz_dx":"沿 chain rule 的 dz/dx","direct_derivative":"直接微分的 dz/dx"}
        html=table(["輸入 x"],[[inp["x"]]])+table(["計算項目","值"],[[labels[k],v] for k,v in o.items()])
    elif name=="chain-two-paths":
        labels={"x":"x=s²","y":"y=3s","z":"z=xy","dx_ds":"dx/ds","dy_ds":"dy/ds","dz_dx":"∂z/∂x","dz_dy":"∂z/∂y","via_x":"經 x 的貢獻","via_y":"經 y 的貢獻","total":"兩路總和","direct_derivative":"直接微分"}
        html=table(["輸入 s"],[[inp["s"]]])+table(["計算項目","值"],[[labels[k],v] for k,v in o.items()])
    elif name=="loss-seeds":
        html=matrix(inp["residual"],"誤差 e")
        for k,v in o["variants"].items():
            html+=table(["loss","數值"],[[LOSS[k],v["loss"]]])+matrix(v["seed"],"對輸出的梯度")
        html+=matrix(o["zero_l2"]["chosen_subgradient"],"e=0 的 L2 norm：本例選用的次梯度")
        html+=table(["單一誤差位置","L2 距離"],zip(o["zero_l2"]["scalar_probe"],o["zero_l2"]["losses"]))
        html+=table(["零點左側斜率","零點右側斜率"],[[o["zero_l2"]["left_derivative"],o["zero_l2"]["right_derivative"]]])
    elif name=="network-inputs":
        html=layer_inputs(inp["layers"])+matrix(inp["x"],"輸入 x")+matrix(inp["target"],"目標")
        html+=table(["參數座標","初始值"],zip(o["coordinate_order"],o["parameter_vector"]),f"全部 {o['parameter_count']} 個參數")
    elif name=="all-forward":
        html=forward_tables(o)
    elif name=="output-delta":
        html=matrix(inp["same_output"],"同一組前向輸出")+matrix(inp["target"],"目標")
        for k,v in o.items():
            html+=table(["輸出單元","∂C/∂y","局部斜率","δ"],
                [[j+1,v["seed"][j],v["output_slope"][j],v["delta"][j]] for j in range(len(v["seed"]))],
                LOSS[k]+"；loss="+number(v["loss"]))
    elif name=="hidden-branches":
        html=backward_tables(o)
    elif name=="all-gradients":
        labels=inp["coordinate_order"]
        html=table(["參數",*[LOSS[k] for k in LOSS]],[[c,*[o[k]["gradient_vector"][i] for k in LOSS]] for i,c in enumerate(labels)])
        for k in LOSS:
            html+=matrix(o[k]["input_gradient"],LOSS[k]+"：對輸入的梯度")
            html+=fd_html(o[k]["finite_difference"],LOSS[k]+"：每個參數的五點差分")
    elif name=="bias-and-zero-feature":
        html=forward_tables(o["forward"])+backward_tables(o["backward"])
    elif name=="elementwise-and-transpose":
        html=matrix(inp["W"],"前向 W")+matrix(inp["downstream_delta"],"下一層 δ")+matrix(inp["slopes"],"目前層局部斜率")
        html+=matrix(o["contributions"],"每條支路的貢獻","目前單元","下一層路徑 ")
        html+=table(["目前單元","加權總和","局部斜率","δ"],
            [[j+1,o["sum_before_slope"][j],inp["slopes"][j],o["delta_previous"][j]] for j in range(len(o["delta_previous"]))])
        html+=table(["把總和與斜率改做內積時，會縮成的純量"],[[o["inner_product"]]])
    elif name=="fixed-forward-linearity":
        html=matrix(inp["seed_a"],"seed A")+matrix(inp["seed_b"],"seed B")
        for key,label in [("backward_a","seed A"),("backward_b","seed B"),("backward_sum","seed A+B")]:
            html+=fold(label+"：完整反傳",backward_tables(o[key]))
        html+=matrix(o["parameter_difference"],"seed A+B 的參數梯度，減去 A 與 B 各自梯度的差")
        html+=matrix(o["input_difference"],"輸入梯度的加法差")
    elif name=="one-update":
        labels=inp["coordinate_order"]
        for k,v in o.items():
            html+=table(["參數","更新前","梯度","更新後"],
                [[c,inp["theta_before"][i],v["gradient"][i],v["theta_after"][i]] for i,c in enumerate(labels)],LOSS[k]+f"；η={inp['eta']}")
            html+=table(["更新前 loss","更新後 loss"],[[v["loss_before"],v["forward_after"]["loss"]]])
            html+=fold(LOSS[k]+"：更新後完整前傳",forward_tables(v["forward_after"]))
    elif name=="premature-update":
        html=table(["層","單元","固定原參數的 δ","中途先更新的 δ"],
            [[li+1,j+1,d,o["premature"]["deltas"][li][j]] for li,l in enumerate(o["correct_deltas"]) for j,d in enumerate(l)])
        html+=table(["參數順序","完整反傳後更新","中途先更新"],
            [[i+1,a,o["premature_theta_after"][i]] for i,a in enumerate(o["correct_theta_after"])])
        html+=fold("中途更新流程的最後完整前傳",forward_tables(o["premature_forward_after"]))
    elif name=="batch-mean":
        html=matrix(inp["X_rows"],"每列一筆輸入")+matrix(inp["target_rows"],"每列一筆目標")
        for k,b in o.items():
            body=table(["平均 cost"],[[b["loss"]]],LOSS[k])
            for i,(f,bw) in enumerate(zip(b["forwards"],b["backwards"]),1):
                body+=fold(f"第 {i} 筆：全部前向與反向",forward_tables(f)+backward_tables(bw))
            for i,m in enumerate(b["matrix_gradients"],1):
                body+=matrix(m["A_columns"],f"第{i}層 A：每欄一筆")
                body+=matrix(m["D_columns_already_divided_by_R"],f"第{i}層 D：δ 已除以資料筆數")
                body+=matrix(m["W"],f"第{i}層平均權重梯度 D Aᵀ")
                body+=matrix(m["b"],f"第{i}層平均 bias 梯度")
            body+=matrix(b["mean_input_gradients"],"平均 cost 對各筆輸入的梯度")
            html+=fold(LOSS[k]+"：全部資料與梯度",body)
    elif name=="mean-distance-vs-frobenius":
        html=matrix(inp["residual_rows"],"誤差矩陣")+table(["目標","cost"],
            [["每筆距離平均",o["mean_sample_distance"]],["矩陣距離除以 R",o["matrix_distance_divided_by_R"]]])
        for key,label in [("mean_distance_output_seeds","每筆距離平均的輸出梯度"),("matrix_distance_output_seeds","矩陣距離的輸出梯度")]:
            html+=matrix(o[key],label)
        for key,label in [("mean_distance_gradients","每筆距離平均"),("matrix_distance_gradients","矩陣距離除以 R")]:
            for i,grad in enumerate(o[key],1):
                html+=matrix(grad["W"],label+f"：第{i}層權重梯度")+matrix(grad["b"],label+f"：第{i}層 bias 梯度")
    elif name=="finite-difference-batch":
        for k,value in o.items():
            html+=fd_html(value["parameters"],LOSS[k]+"：參數座標")
            html+=input_fd_html(value["inputs"],LOSS[k]+"：輸入座標")
    elif name=="sigmoid-slope":
        html=table(["z","sigmoid(z)","局部斜率"],zip(inp["z"],o["activation"],o["slope"]))
    elif name=="training-run":
        html=table(["設定","值"],[[k,v] for k,v in inp["config"].items()])
        html+=table(["更新次數","參數數量","初始 loss","最後 loss"],[[o["updates"],o["parameters"],o["initial_loss"],o["final_loss"]]])
        html+=matrix(o["initial_outputs"],"最初每筆資料的預測")+matrix(o["final_outputs"],"最後每筆資料的預測")
        html+=table(["更新序號","更新前 loss","梯度長度","更新後 loss"],
            [[r["step"],r["loss_before"],r["gradient_norm"],r["loss_after"]] for r in o["history"]],"全部更新紀錄")
    else:
        raise ValueError(name)
    html+=fold("完整輸入與輸出欄位",table(["欄位","值"],list(leaf_rows({"inputs":inp,"outputs":o}))))
    return html
def inspect_step(output,step):
    """Return all values from one actual saved update (zero-based step)."""
    from pathlib import Path
    import json
    output=Path(output)
    summary=json.loads((output/"training/results.json").read_text("utf-8"))
    html=""
    with np.load(output/"training/all-steps.npz") as trace:
        labels=summary["coordinate_order"]
        html+=table(["參數","更新前","梯度","更新後"],
            [[name,trace["theta_before"][step,j],trace["gradient"][step,j],trace["theta_after"][step,j]] for j,name in enumerate(labels)],
            f"第 {step+1} 次更新")
        html+=matrix(trace["outputs_before"][step],"更新前各筆預測")+matrix(trace["outputs_after"][step],"更新後各筆預測")
        for key in trace.files:
            if key.startswith("layer"):
                html+=matrix(trace[key][step],key+"；第一個維度是資料編號")
    return html
