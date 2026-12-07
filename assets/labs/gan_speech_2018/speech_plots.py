import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.dpi':150,'axes.titleweight':'semibold'})
C=['#007c86','#d05b32','#6857a3','#71843b']
def fig2(title):
 f,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained');f.suptitle(title);return f,ax
def lines(ax,series,xlabel='Index',ylabel='Value'):
 for i,(label,y)in enumerate(series):ax.plot(np.arange(len(y)),y,'o-',ms=4,label=label,color=C[i%len(C)])
 ax.set(xlabel=xlabel,ylabel=ylabel);ax.legend(fontsize=9);ax.grid(alpha=.18)
def bars(ax,labels,series,ylabel='Value'):
 x=np.arange(len(labels));n=len(series);w=.8/n
 for i,(name,y)in enumerate(series):ax.bar(x+(i-(n-1)/2)*w,y,w,label=name,color=C[i%len(C)])
 ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend(fontsize=9);ax.axhline(0,color='#555',lw=.6);ax.grid(axis='y',alpha=.15)
def heat(ax,x,title):
 x=np.array(x,dtype=float);im=ax.imshow(x,cmap='RdBu_r'if x.min()<0 else'Blues',aspect='auto')
 ax.set_title(title)
 for i in range(x.shape[0]):
  for j in range(x.shape[1]):ax.text(j,i,f'{x[i,j]:.3g}',ha='center',va='center',fontsize=9,color='white'if abs(x[i,j])>max(abs(x.min()),abs(x.max()))*.6 else'black')
 return im
def draw(key,a,r):
 if key=='S01':
  f,ax=fig2('S01 | One discriminator step, then one generator step')
  bars(ax[0],[str(i)for i in range(len(r['fake_before']))],[('Before',r['fake_before']),('After',r['fake_after'])],'Generated value')
  bars(ax[1],['a','b','c'],[('Gradient',r['g_gradient']),('New parameter',r['g_after'])]);yield 'S01-lsgan-step',f
 elif key=='S02':
  f,ax=fig2('S02 | Perfect magnitude still retains the chosen phase')
  lines(ax[0],[('Clean',r['recovered_clean']),('Noisy',r['noisy']),('Clean magnitude + noisy phase',r['enhanced'])],'Sample')
  labels=['Noisy','Clean magnitude\nNoisy phase','Clean magnitude\nZero phase']
  vals=[r['mse_noisy'],r['mse_clean_magnitude_noisy_phase'],r['mse_clean_magnitude_zero_phase']]
  ax[1].bar(labels,vals,color=C[:3]);ax[1].set(yscale='log',ylabel='Waveform MSE (log scale)')
  for i,v in enumerate(vals):ax[1].text(i,v*1.08,f'{v:.6g}',ha='center')
  yield 'S02-phase-reconstruction',f
 elif key=='S03':
  f,ax=fig2('S03 | A mask splits the same mixture into speech and noise')
  bars(ax[0],[str(i)for i in range(len(r['mask']))],[('Before',r['mask']),('After',r['mask_after'])],'Mask');ax[0].set_ylim(0,1)
  bars(ax[1],[str(i)for i in range(len(r['mask']))],[('Speech',r['speech_estimate']),('Noise',r['noise_estimate'])]);yield 'S03-mask-split',f
 elif key=='S04':
  f,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained');f.suptitle('S04 | Covariance, distortionless response, and output noise')
  heat(axes[0],r['R_noise'],'Noise covariance');heat(axes[1],r['R_signal'],'Signal covariance')
  rows=r['feasible_weight_comparison'];axes[2].plot([x['offset']for x in rows],[x['noise_variance']for x in rows],'o-',color=C[0])
  axes[2].set(xlabel='Feasible perturbation',ylabel='Output noise variance');axes[2].scatter([0],[r['output_noise_variance']],marker='*',s=150,color=C[1])
  yield 'S04-mvdr-covariance',f
 elif key=='S05':
  f,ax=fig2('S05 | Both domains must survive a round trip')
  source=np.array(r['source_roundtrip'])-np.array(r['source_residual']);target=np.array(r['target_roundtrip'])-np.array(r['target_residual'])
  lines(ax[0],[('Original source',source),('Round trip before',r['source_roundtrip']),('Round trip after',r['source_roundtrip_after'])]);ax[0].set_title('Source')
  lines(ax[1],[('Original target',target),('Round trip before',r['target_roundtrip']),('Round trip after',r['target_roundtrip_after'])]);ax[1].set_title('Target');yield 'S05-cycle-roundtrip',f
 elif key=='S06':
  f,ax=fig2('S06 | The conditional mean removes temporal variation')
  rows=r['candidate_comparisons']
  lines(ax[0],[(f'Candidate {i}',x['sequence'])for i,x in enumerate(rows)],'Frame')
  bars(ax[1],[str(i)for i in range(len(rows))],[('Expected MSE',[x['expected_mse']for x in rows]),('Global variance',[x['global_variance']for x in rows])]);ax[1].set_xlabel('Candidate');yield 'S06-mean-and-variance',f
  f,ax=fig2('S06 | Modulation and weighted subband recombination')
  lines(ax[0],[(f'Candidate {i}',x['modulation_amplitude'])for i,x in enumerate(rows)],'Temporal-frequency bin','Amplitude')
  lines(ax[1],[('Weight sum',r['weight_denominator']),('Combined spectrum',r['combined_spectrum'])],'Acoustic-frequency bin');yield 'S06-modulation-subbands',f
 elif key=='S07':
  f,ax=fig2('S07 | Dynamic constraints couple the whole trajectory')
  original=np.array(r['generated_trajectory'])-np.array(r['trajectory_residual'])
  lines(ax[0],[('Target',original),('Before',r['generated_trajectory']),('After',r['trajectory_after'])],'Frame','Static coefficient')
  bars(ax[1],[str(i)for i in range(len(original))],[('MGE',r['gradient_mge_trajectory']),('ASV (unscaled)',r['gradient_adv_trajectory']),('Total',r['gradient_total_trajectory'])],'Gradient');yield 'S07-mge-asv',f
 elif key=='S08':
  f,ax=fig2('S08 | Real and generated phone labels drive opposite D updates')
  bars(ax[0],[str(i)for i in range(len(r['real_phone_probabilities']))],[('Real',r['real_phone_probabilities']),('Fake before',r['fake_phone_probabilities']),('Fake after D',r['fake_probabilities_after_d'])],'Probability')
  bars(ax[1],[str(i)for i in range(len(r['generator_total_gradient']))],[('MSE gradient',r['generator_gradient_mse']),('Phone gradient',r['generator_gradient_phone']),('Total',r['generator_total_gradient'])],'Gradient');yield 'S08-phone-adversary',f
 elif key=='S09':
  f,ax=fig2('S09 | Variational reconstruction and target-speaker conversion')
  for name,x,c in [('Latent',r['latent_samples'],C[0]),('Reconstructed',r['reconstructed'],C[1]),('Converted',r['converted_to_target'],C[2])]:
   x=np.array(x);ax[0].scatter(x[:,0],x[:,1],label=name,color=c,s=65)
  ax[0].set(xlabel='Dimension 0',ylabel='Dimension 1');ax[0].legend()
  bars(ax[1],[str(i)for i in range(len(r['kl_losses']))],[('Observation',r['observation_losses']),('KL',r['kl_losses'])],'Loss per example');yield 'S09-vae-wasserstein',f
 elif key=='S10':
  f,ax=fig2('S10 | Learned feature distance and a gated linear unit')
  bars(ax[0],[str(i)for i in range(len(r['feature_real']))],[('Real',r['feature_real']),('Converted',r['feature_converted']),('Unconditional',r['feature_unconditional'])],'Discriminator feature')
  bars(ax[1],[str(i)for i in range(len(r['glu_gate']))],[('Gate',r['glu_gate']),('Output',r['glu_output'])]);yield 'S10-feature-distance-glu',f
 elif key=='S11':
  f,ax=fig2('S11 | A residual refines the frozen first-stage conversion')
  bars(ax[0],[str(i)for i in range(len(r['stage1_output']))],[('Stage 1',r['stage1_output']),('Stage 2',r['stage2_output']),('After G step',r['stage2_after'])])
  bars(ax[1],[str(i)for i in range(len(r['speaker_probabilities']))],[('Before',r['speaker_probabilities']),('After',r['speaker_probabilities_after'])],'Speaker probability');yield 'S11-residual-conversion',f
 elif key=='S12':
  f,ax=fig2('S12 | Both heads learn while the encoder reverses the domain signal')
  timeline=r['training_timeline'];lines(ax[0],[('Task CE',[x['task_loss']for x in timeline]),('Domain CE',[x['domain_loss']for x in timeline]),('Encoder objective',[x['encoder_objective']for x in timeline])],'Step','Loss')
  initial=np.array(r['initial']['features']);final=np.array(r['final']['features'])
  for i,(x,y)in enumerate(zip(initial,final)):
   ax[1].plot([x[0],y[0]],[x[1],y[1]],'-',color=C[i%4]);ax[1].scatter(*x,marker='o',color=C[i%4]);ax[1].scatter(*y,marker='x',color=C[i%4]);ax[1].annotate(str(i),y)
  ax[1].set(xlabel='Representation 0',ylabel='Representation 1',title='Circle = initial; cross = final');yield 'S12-gradient-reversal',f
 elif key=='S13':
  f,ax=fig2('S13 | Normalized L1 sends gradients into both encoder branches')
  bars(ax[0],['z0','z1'],[('Clean',r['clean_state']),('Noisy',r['noisy_state']),('Clean after',r['clean_state_after']),('Noisy after',r['noisy_state_after'])])
  bars(ax[1],['z0','z1'],[('Clean branch',r['clean_state_gradient']),('Noisy branch',r['noisy_state_gradient'])],'Gradient');yield 'S13-encoder-distance',f
 elif key=='S14':
  f,ax=fig2('S14 | A class-conditioned prior and macro-average recall')
  for name,x,c in [('Prior',r['prior_samples'],C[0]),('Initial codes',r['initial_codes'],C[1]),('Final codes',r['codes_final'],C[2])]:
   x=np.array(x);ax[0].scatter(x[:,0],x[:,1],label=name,color=c,s=45)
  ax[0].set(xlabel='Code 0',ylabel='Code 1');ax[0].legend(fontsize=8)
  ax[1].bar(np.arange(len(r['class_recall'])),r['class_recall'],color=C);ax[1].axhline(r['uar'],color='black',label=f"UAR {r['uar']:.4f}");ax[1].axhline(r['accuracy'],ls='--',color=C[1],label=f"Accuracy {r['accuracy']:.4f}")
  ax[1].set(xlabel='Class',ylabel='Recall',ylim=(0,1));ax[1].legend();yield 'S14-aae-uar',f
 elif key=='S15':
  f,ax=fig2('S15 | Edit distance and a verification operating point')
  heat(ax[0],r['word_errors']['dp'],'Word edit-distance table');ax[0].set(xlabel='Hypothesis prefix',ylabel='Reference prefix')
  rows=r['threshold_sweep'];xx=[x['threshold']for x in rows]
  ax[1].step(xx,[x['miss_rate']for x in rows],where='mid',label='Miss',color=C[0]);ax[1].step(xx,[x['false_alarm_rate']for x in rows],where='mid',label='False alarm',color=C[1])
  ax[1].set(xlabel='Score threshold',ylabel='Rate',ylim=(-.05,1.05));ax[1].legend();yield 'S15-metrics',f
 elif key=='S16':
  f,ax=fig2('S16 | Changing a denominator changes the reported improvement')
  rows=r['accuracy_comparisons'];labs=[f'Case {i+1}'for i in range(len(rows))]
  bars(ax[0],labs,[('Accuracy rise (points)',[x['absolute_accuracy_rise_points']for x in rows]),('Relative accuracy (%)',[x['relative_accuracy_increase_percent']for x in rows]),('Relative error reduction (%)',[x['relative_error_reduction_percent']for x in rows])])
  rows=r['error_comparisons'];vals=[x['relative_error_reduction_percent']for x in rows]
  ax[1].barh(np.arange(len(vals)),vals,color=[C[0]if v>=0 else C[1]for v in vals]);ax[1].set_yticks(np.arange(len(vals)),[f'Comparison {i+1}'for i in range(len(vals))]);ax[1].set_xlabel('Relative error reduction (%)');ax[1].axvline(0,color='black',lw=.5);yield 'S16-reported-arithmetic',f
