"""Two-page report for the four original HW3 questions, using the current run."""
from pathlib import Path
from html import escape
import json,argparse
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,PageBreak,Spacer
HERE=Path(__file__).resolve().parent

def make_report(run_directory=None,output=None,student="",discussion="",run_label="Original assignment data",config=None):
    folder=Path(run_directory) if run_directory is not None else None
    completed=folder is not None and (folder/'results.json').exists()
    R=json.loads((folder/'results.json').read_text(encoding='utf-8')) if completed else None
    C=json.loads((folder/'config.json' if completed else HERE/'experiment-config.json').read_text(encoding='utf-8'))
    if not completed and config:C={**C,**config}
    D=json.loads((folder/'data-summary.json').read_text(encoding='utf-8')) if completed else None
    output=Path(output or HERE/('Report.pdf' if completed else 'Report-template.pdf'))
    output.parent.mkdir(parents=True,exist_ok=True)
    styles=getSampleStyleSheet()
    for name,size,lead,bold in [('TitleHW',18,22,True),('HeadHW',12,15,True),('BodyHW',10,14,False),('FootHW',8.5,11,False)]:
        styles.add(ParagraphStyle(name=name,fontName='Helvetica-Bold' if bold else 'Helvetica',
            fontSize=size,leading=lead,spaceAfter=7,spaceBefore=5 if bold else 0,textColor=colors.HexColor('#18364b')))
    blocks=[];html=[]
    def para(text,style='BodyHW'):
        blocks.append(Paragraph(text,styles[style]))
        tag='h1' if style=='TitleHW' else 'h2' if style=='HeadHW' else 'p'
        html.append(f'<{tag}>{text}</{tag}>')
    def table(rows,widths):
        wrapped=[[Paragraph(escape(str(x)),styles['FootHW']) for x in row] for row in rows]
        t=Table(wrapped,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f2f7')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),
            ('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#94aabd')),
            ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#94aabd'))]))
        blocks.append(t);html.append('<div class="table-scroll"><table>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>')
    para('Semi-supervised CIFAR-10 | ML2016 HW3','TitleHW')
    para('Student / ID: '+escape(student or '_____________________')+' &nbsp; Discussion partners: '+escape(discussion or '_____________________'),'FootHW')
    status=(run_label+'; current-run metrics are listed below.') if completed else 'REPORT TEMPLATE: original all_label.p, all_unlabel.p and test.p are not present in this package. Original-data training and accuracy entries are unfilled.'
    para(status,'FootHW')
    para('1. Supervised learning with the labelled subset','HeadHW')
    planned_validation=10*int(round(500*C['validation_fraction']))
    counts=f"{D['fitting_count']:,} fitting and {D['validation_count']:,} validation images" if D else f"{5000-planned_validation:,} fitting and {planned_validation:,} validation images in the planned split"
    para(f"The original task supplies 5,000 labelled images (500 per class), 45,000 unlabelled images and 10,000 test inputs. "
         f"A stratified split with seed {C['seed']} and fraction {C['validation_fraction']:g} reserves a common validation set; this run uses {counts}. "
         "Pixels are reshaped from three contiguous 1,024-value RGB planes and divided by 255. The test file retains its original ID order.")
    para("The classifier uses three 3x3 padded convolutions (3-12, 12-24, 24-16), each followed by ReLU and 2x2 max pooling. "
         "The resulting 16x4x4 tensor is flattened to a 256-dimensional code, followed by 256-64-10 dense layers with a hidden ReLU. "
         "It has 23,522 parameters: 6,424 encoder and 17,098 classifier-head parameters.")
    para(f"The supervised objective is mean multiclass cross-entropy. Adam uses learning rate {C['learning_rate']:g}, "
         f"batch size {C['batch_size']}, and weight decay {C['weight_decay']:g} on all parameters, including biases. "
         f"The maximum is {C['supervised_epochs']} epochs. Every epoch is evaluated on the same held-out images; "
         "higher accuracy wins, with lower cross-entropy breaking ties. Epoch 0 is a selectable checkpoint.")
    para('2. Semi-supervised method A: self-training','HeadHW')
    para("A fixed copy of the selected supervised model predicts the 45,000 unlabelled inputs. "
         f"Only examples with maximum softmax probability at least {C['confidence_threshold']:g} enter the next fitting pool. "
         "Argmax gives the pseudo label. Teacher probabilities and selected original row indices are saved before the student is trained.")
    para(f"The student starts from the teacher weights. Labelled images receive weight 1; each selected unlabelled image receives "
         f"{C['pseudo_weight']:g} times its teacher confidence. Each minibatch minimizes sum(weight*CE)/sum(weight), "
         f"for at most {C['self_training_epochs']} epochs. Pseudo labels stay fixed during these updates. "
         "Validation labels are used for selection, not as additional training targets.")
    if completed:
        p=R['pseudo'];para(f"This run selected {p['selected_count']:,} of {p['all_unlabelled_count']:,} unlabelled inputs, "
            f"forming a {p['mixed_count']:,}-example pool. Selected counts by class are {p['selected_per_class']}.")
    else:para("Selected count, class distribution and measured validation result: to be filled from the original-data run.")
    para("The benefit sought is additional decision-boundary evidence. A confidently wrong teacher also pushes its own wrong class upward, "
         "so the report compares held-out accuracy, class recall and selection counts. Accuracy on the pseudo-labelled pool measures agreement with those targets.",'FootHW')
    blocks.append(PageBreak());html.append('<hr class="page-break">')
    para('3. Semi-supervised method B: autoencoder pretraining','HeadHW')
    para("The same encoder reconstructs images from the fitting labelled subset and all unlabelled inputs. "
         "A decoder upsamples 4-8-16-32 with nearest-neighbour interpolation and three padded convolutions "
         "(16-24, 24-12, 12-3); ReLU is used in the first two stages and sigmoid in the RGB output. "
         "The complete autoencoder has 12,835 parameters.")
    para(f"Its objective is half the mean squared pixel error, averaged over images, channels, rows and columns. "
         f"Adam uses the same batch size, learning rate and weight decay, for at most {C['autoencoder_epochs']} epochs. "
         "The validation images are held out from reconstruction fitting. The checkpoint with the lowest held-out reconstruction objective is retained.")
    para(f"All 6,424 encoder parameters are then copied into a fresh classifier whose head matches the supervised initial head. "
         f"The classifier is fine-tuned on labelled fitting images for at most {C['finetune_epochs']} epochs. "
         "All parameters are updated during fine-tuning. This route uses unlabelled pixels to learn a representation before applying class labels.")
    para('4. Comparison, refit and submission','HeadHW')
    rows=[['Method','Selected epoch','Validation accuracy','Validation CE','Classifier stage (s)']]
    for key,label in [('supervised','Supervised CNN'),('self-training','Self-training'),('ae-classifier','AE + fine-tune')]:
        if completed:
            m=R[key];v=m['validation'];rows.append([label,m['best_epoch'],f"{v['correct']}/{v['examples']} ({v['accuracy']:.4%})",f"{v['cross_entropy']:.6f}",f"{m['total_method_seconds']:.3f}"])
        else:rows.append([label,'not run','not run','not run','not measured'])
    table(rows,[104,62,133,88,88])
    para("The three time entries cover supervised fitting, student fitting and classifier fine-tuning, respectively. Teacher training and autoencoder pretraining are separate stages.",'FootHW')
    if completed:
        best=R['selected_method'];base=R['supervised']['validation']['accuracy']
        delta=[f"{name}: {100*(R[name]['validation']['accuracy']-base):+.3f} percentage points" for name in ['self-training','ae-classifier']]
        para(f"The selected method is <b>{escape(best)}</b>. Relative to supervised fitting, "+'; '.join(delta)+'.')
        para(f"Autoencoder selected reconstruction objective: {R['autoencoder']['selected_half_mse']:.8f}; selected epoch {R['autoencoder']['best_epoch']}. "
             f"Autoencoder pretraining stage: {R['autoencoder']['total_method_seconds']:.3f} s. "
             f"Complete comparison workflow: {R['workflow_seconds']:.3f} s. Classifier-stage times include saved diagnostics and evaluation; the workflow also includes loading and optional refits. Python startup is outside these timers.")
    else:
        para("The result table is filled by make_report.py after the original-data run. Compare the two changes in validation accuracy against the supervised baseline, "
             "then examine cross-entropy, class recall and the self-training class distribution. Record the autoencoder reconstruction error separately.")
    para("For final output, the chosen epoch counts are used to refit on all 5,000 labelled images; the two semi-supervised methods also use the 45,000 unlabelled images. "
         "Each model writes test IDs with header <b>ID,class</b>. The test set is used for prediction after validation-based choices are fixed.")
    para("The master submission example uses self-training; method2 uses autoencoder pretraining. Both provide "
         "train.sh DATA_DIRECTORY MODEL_PATH and test.sh DATA_DIRECTORY MODEL_PATH OUTPUT_CSV. "
         "The original budgets are 24 hours for training and 5 minutes for testing. Test-entry timers include model/data loading and CSV writing; shell wall time includes process startup.")
    para("Execution status: "+("current-run results and saved checkpoints accompany this report." if completed else
         "the original-data run, trained submission models and original test CSV are pending the three original pickle files. The separate ten-group mathematical notebook has executed default and custom examples."),'FootHW')
    para("Sources: original ML2016 HW3 PDF, pp.3-21; linked Keras autoencoder article (saved 2017-03-14 revision). "
         "This two-page report addresses the four original questions; the lesson supplies complete derivations, editable worked examples and the original-page index.",'FootHW')
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=35,rightMargin=35,topMargin=25,bottomMargin=25)
    doc.build(list(blocks))
    output.with_suffix('.html').write_text("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>HW3 report</title><style>body{max-width:850px;margin:2rem auto;padding:0 16px;font:16px/1.55 system-ui;color:#18364b;overflow-wrap:anywhere}h1{font-size:26px}h2{font-size:21px;margin-top:26px}.table-scroll{overflow-x:auto}table{border-collapse:collapse;min-width:600px}td{border:1px solid #b8cbd7;padding:7px}tr:first-child{background:#e7f2f7}.page-break{margin:3rem 0}@media print{.page-break{break-before:page}}</style></head><body>"+''.join(html)+"</body></html>",encoding='utf-8')
    return {'pdf':str(output),'html':str(output.with_suffix('.html')),'run_results_loaded':completed,'run_label':run_label}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--output');p.add_argument('--student',default='');p.add_argument('--discussion',default='')
    a=p.parse_args();print(json.dumps(make_report(a.run,a.output,a.student,a.discussion),ensure_ascii=False))
