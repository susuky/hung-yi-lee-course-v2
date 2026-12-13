"""One-page HW2 report, rebuilt from the current experiment results."""
from pathlib import Path
from html import escape
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,KeepTogether

HERE=Path(__file__).resolve().parent

def make_report(training_dir=None,output=None,student="",discussion=""):
    folder=Path(training_dir or HERE/"training")
    output=Path(output or HERE/"Report.pdf");output.parent.mkdir(parents=True,exist_ok=True)
    R=json.loads((folder/"results.json").read_text(encoding="utf-8"))
    split=R["split"];lr=R["selected"]["logistic"];nb=R["selected"]["gnb"]
    lm=lr["validation"];nm=nb["validation"]
    cfg=lr["selected_configuration"];ncfg=nb["selected_configuration"]
    models={r["id"]:r for r in R["models"]}
    best_ce=min([r for r in R['models'] if r['config']['method']=='logistic'],key=lambda r:r['validation']['mean_bce'])
    transform_text='log(1+x)' if cfg['transform']=='log1p' else 'x'
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodySmall",fontName="Helvetica",fontSize=9.5,leading=13,spaceAfter=5,textColor=colors.HexColor("#182c44")))
    styles.add(ParagraphStyle(name="HeadingSmall",fontName="Helvetica-Bold",fontSize=10.2,leading=13,spaceBefore=7,spaceAfter=3,textColor=colors.HexColor("#164f70")))
    styles.add(ParagraphStyle(name="TitleSmall",fontName="Helvetica-Bold",fontSize=17,leading=20,spaceAfter=5))
    styles.add(ParagraphStyle(name="Foot",fontName="Helvetica",fontSize=8,leading=10,spaceAfter=3))
    blocks=[]
    def para(s,sty="BodySmall"):blocks.append(Paragraph(s,styles[sty]))
    def head(s):para(s,"HeadingSmall")
    para("Spam Classification | ML 2016 Fall HW2","TitleSmall")
    para("Student / ID: "+escape(student or "________________________")+" &nbsp;&nbsp; Discussion partners: "+escape(discussion or "________________________"),"Foot")
    head("1. Logistic function and fitting")
    para("For the selected model, x'<sub>j</sub> = [T(x<sub>j</sub>) - mean<sub>j</sub>]/scale<sub>j</sub>, "
         f"T(x) = {transform_text}, z = w<sup>T</sup>x' + b, and P(spam|x) = 1/[1+exp(-z)]. The 57 means and population standard deviations are fitted on the training split; a constant feature uses scale 1. "
         "The objective is mean[log(1+exp(z)) - yz] + (lambda/2)||w||<sup>2</sup>. "
         "Its gradients are X'<sup>T</sup>(p-y)/N + lambda w and mean(p-y); the bias is unpenalized.")
    para(f"Manual NumPy full-batch gradient descent starts from zero and performs {R['steps']:,} updates at learning rate {cfg['learning_rate']:g}. "
         f"Validation accuracy selects lambda = {cfg['lam']:g}; ties use lower validation cross-entropy. The 0.5 decision threshold includes equality in the spam class.")
    head("2. Second method: Gaussian Naive Bayes")
    para("Log1p and training-fitted standardization precede independent per-feature class models: "
         "S<sub>c</sub>(x') = log(prior<sub>c</sub>) - (1/2) sum<sub>j</sub>[log(2 pi v<sub>cj</sub>) + (x'<sub>j</sub>-mu<sub>cj</sub>)<sup>2</sup>/v<sub>cj</sub>]. "
         f"Class frequencies, means and maximum-likelihood variances are fitted directly; v<sub>cj</sub> = max(variance<sub>cj</sub>, {ncfg['variance_floor']:g}). "
         "The spam probability is sigmoid(S<sub>1</sub>-S<sub>0</sub>). All model fitting and prediction formulas are implemented in NumPy.")
    head("3. Data split and validation results")
    para(f"The original CSV supplies 4,001 labeled rows and 600 test inputs. Identical 57-feature rows form groups, giving 3,646 groups. "
         f"Seed {split['seed']} reserves roughly {100*split['validation_fraction_by_group']:g}% of groups: {split['train_rows']:,} fitting rows / {split['train_groups']:,} groups and "
         f"{split['validation_rows']:,} validation rows / {split['validation_groups']:,} groups. "
         "The three contradictory-label pairs are retained (IDs 2353/3178, 988/1326, 2295/2838).")
    data=[["Method","Accuracy","Mean BCE","False positive","False negative"],
          ["Logistic",f"{100*lm['accuracy']:.2f}%",f"{lm['mean_bce']:.5f}",str(lm["fp"]),str(lm["fn"])],
          ["Gaussian NB",f"{100*nm['accuracy']:.2f}%",f"{nm['mean_bce']:.5f}",str(nm["fp"]),str(nm["fn"])]]
    table=Table(data,colWidths=[115,67,70,110,110],hAlign="LEFT")
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e6f1f6")),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                              ("FONTNAME",(0,1),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),8.5),("LEADING",(0,0),(-1,-1),11),
                              ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
                              ("LINEBELOW",(0,-1),(-1,-1),.6,colors.HexColor("#94aaba"))]))
    blocks.append(table)
    head("4. Comparison and discussion")
    standard=models["logistic-standard-0.001"]["validation"]
    logged=models["logistic-log1p-0.001"]["validation"]
    para(f"Logistic regression classified {lm['tp']+lm['tn']} of {lm['n']} validation rows correctly, versus {nm['tp']+nm['tn']} for Naive Bayes. "
         f"With lambda fixed at 0.001, raw features gave {100*standard['accuracy']:.2f}% accuracy and log1p features gave {100*logged['accuracy']:.2f}%. Log1p compresses the long feature tails before scaling. "
         "Naive Bayes fits very quickly. Its variance floor strongly changes confidence: floor 0.01 yielded BCE "
         f"{models['gnb-log1p-0.01']['validation']['mean_bce']:.3f}, while floor 1 yielded {models['gnb-log1p-1']['validation']['mean_bce']:.3f}. "
         "The conditional Gaussian and feature-independence assumptions are useful points to examine when reading its errors.")
    para(f"The selected logistic setting uses {cfg['transform']}, lambda {cfg['lam']:g}. The lowest logistic validation BCE is {best_ce['validation']['mean_bce']:.5f}, from {best_ce['id']}. "
         "The assignment ranks accuracy, so accuracy determines the submission setting. Repeated feature rows are kept together to avoid placing an identical input in both splits.")
    head("5. Refit, submission and measured runtime")
    para("Each selected method is refitted on all 4,001 labeled rows and writes the 600 test IDs in their original order with header <b>id,label</b>. "
         "The master folder contains logistic regression and this report; method2 contains Naive Bayes. Both implement train.sh(data, model) and test.sh(model, test, prediction).")
    para("Saved CLI run on Windows 11 / Bash, Python 3.12.14 / NumPy 2.5.4, one BLAS thread: "
         "logistic train/test 0.551/0.248 s; Naive Bayes 0.279/0.280 s. These wall times include Bash and Python startup and satisfy the original 600 s / 10 s limits.","Foot")
    para("Sources: ML2016 HW2 original PDF (13 pp.); original assignment CSVs and spambase.names preserved in the provided lab; UCI Spambase feature documentation, DOI 10.24432/C53G6X. "
         "Detailed settings, all seven validation configurations, splits and parameter trajectories are in the accompanying lesson and training/results.json.","Foot")
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=36,rightMargin=36,topMargin=28,bottomMargin=28)
    doc.build(list(blocks))
    html=output.with_suffix(".html")
    body=[]
    for block in blocks:
        if isinstance(block,Paragraph):body.append(("<h1>" if block.style.name=="TitleSmall" else "<h2>" if block.style.name=="HeadingSmall" else "<p>")+block.text+("</h1>" if block.style.name=="TitleSmall" else "</h2>" if block.style.name=="HeadingSmall" else "</p>"))
        elif isinstance(block,Table):
            body.append("<div class=\"table-scroll\"><table>"+"".join("<tr>"+"".join("<td>"+escape(str(x))+"</td>" for x in row)+"</tr>" for row in data)+"</table></div>")
    html.write_text("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>HW2 report</title><style>body{max-width:820px;margin:2rem auto;padding:0 16px;font:16px/1.5 system-ui;color:#182c44;overflow-wrap:anywhere}h1{font-size:25px;line-height:1.25}h2{font-size:19px;margin-top:24px}.table-scroll{overflow-x:auto}table{border-collapse:collapse}td{padding:8px;border:1px solid #b8ccd8}tr:first-child{background:#e6f1f6;font-weight:700}@media print{body{font-size:10px}}</style></head><body>"+"".join(body)+"</body></html>",encoding="utf-8")
    return str(output)

if __name__=="__main__":print(make_report())
