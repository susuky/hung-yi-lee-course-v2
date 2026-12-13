"""本篇教學資料的可重算圖表。"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
BLUE='#24649c';ORANGE='#b95916';TEAL='#007c78';PURPLE='#73459f'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'savefig.facecolor':'white'})
def chart(cols=1,title=''):
    fig,axes=plt.subplots(1,cols,figsize=(9,4.4),layout='constrained')
    fig.suptitle(title,fontsize=14,fontweight='bold')
    return fig,np.atleast_1d(axes)
def abs2(z):return z['re']**2+z['im']**2 if isinstance(z,dict)else z*z
def matrix(v):return np.array([[complex(x['re'],x['im'])if isinstance(x,dict)else x for x in row]for row in v])
def draw(key,p,r):
    out=[]
    if key=='Q01':
        f,axs=chart(1,'Q01 | Relative phase and measurement bases');ax=axs[0]
        rows=r['measurement_rows'];labels=[x['axis']+' '+x['outcome']for x in rows];x=np.arange(6)
        ax.bar(x-.18,[v['probability']for v in rows],.36,color=BLUE,label='Original relative phase')
        ax.bar(x+.18,[v['zero_relative_phase_probability']for v in rows],.36,color=ORANGE,label='Relative phase = 0')
        ax.set(xticks=x,xticklabels=labels,ylabel='Probability',ylim=(0,1.06));ax.legend(loc='upper right',fontsize=9)
        out.append(('measurement-bases',f))
    elif key=='Q02':
        f,axs=chart(3,'Q02 | Joint measurements of the entangled state')
        for ax,axis in zip(axs,['Z','X','Y']):
            rows=[v for v in r['joint_measurements']if v['axis']==axis]
            ax.bar([v['outcomes']for v in rows],[v['probability']for v in rows],color=[BLUE,ORANGE,ORANGE,BLUE])
            ax.set(title=axis+' on both qubits',ylim=(0,1),ylabel='Probability')
        out.append(('bell-correlations',f))
    elif key=='Q03':
        f,axs=chart(1,'Q03 | Grover success and overrotation');ax=axs[0];rows=r['grover_rows'];ks=[v['iteration']for v in rows]
        ax.plot(ks,[v['formula']for v in rows],color=ORANGE,ls='--',lw=2,label='Analytic sine squared')
        ax.scatter(ks,[v['success_probability']for v in rows],color=BLUE,s=48,zorder=3,label='Full statevector')
        ax.set(xlabel='Grover iterations',ylabel='Marked-state probability',ylim=(-.03,1.07),xticks=ks);ax.legend()
        out.append(('grover-iterations',f))
    elif key=='Q04':
        f,axs=chart(1,f"Q04 | Period finding: N={p['N']}, base={p['base']}, Q={p['fourier_size']}");ax=axs[0];rows=r['fourier_rows']
        ax.vlines([v['c']for v in rows],0,[v['probability']for v in rows],color=BLUE,lw=1.2)
        ax.set(xlabel='Fourier outcome c',ylabel='P(c)',xlim=(-2,p['fourier_size']+1))
        ax.text(.98,.94,'Verified period r = '+str(r['period']),transform=ax.transAxes,ha='right',va='top')
        out.append(('period-fourier',f))
    elif key=='Q05':
        f,axs=chart(1,'Q05 | Repeated records: amplitude sums and data frequencies');ax=axs[0]
        keep=[i for i,x in enumerate(r['empirical_frequencies'])if x>0];x=np.arange(len(keep));width=.24
        vals=[[r['duplicate_normalized_state'][i]['probability']for i in keep],[r['qsample_state'][i]['probability']for i in keep],[r['indexed_data_marginal'][i]for i in keep]]
        for off,data,color,label in zip([-1,0,1],vals,[ORANGE,BLUE,TEAL],['Normalized ket sum','Qsample','Indexed records']):ax.bar(x+off*width,data,width,color=color,label=label)
        ax.set(xticks=x,xticklabels=[format(i,f"0{len(p['basis_strings'][0])}b")for i in keep],ylabel='Probability',ylim=(0,1.08));ax.legend(fontsize=9)
        out.append(('encoding-duplicates',f))
    elif key=='Q06':
        f,axs=chart(2,'Q06 | Centroid distances and the two readout probabilities');rows=r['clusters'];x=np.arange(len(rows))
        axs[0].bar(x-.18,[v['squared_distance']for v in rows],.36,color=BLUE,label='Direct distance squared')
        axs[0].bar(x+.18,[v['two_Z_times_probability']for v in rows],.36,color=TEAL,label='2 Z p')
        axs[0].set(xticks=x,xticklabels=[v['cluster']for v in rows],ylabel='Squared distance');axs[0].legend(fontsize=9)
        axs[1].bar(x-.18,[v['projection_probability']for v in rows],.36,color=BLUE,label='Projection p')
        axs[1].bar(x+.18,[v['swap_control_zero_q']for v in rows],.36,color=ORANGE,label='SWAP control-zero q')
        axs[1].set(xticks=x,xticklabels=[v['cluster']for v in rows],ylabel='Probability',ylim=(0,1.08));axs[1].legend(fontsize=9)
        out.append(('swap-and-centroids',f))
    elif key=='Q07':
        f,axs=chart(2,'Q07 | HHL eigenweights and normalized output');rows=r['eigen_rows'];x=np.arange(len(rows))
        initial=[abs2(v['beta'])for v in rows];final=np.array([abs2(v['inverse_coefficient'])for v in rows]);final/=sum(final)
        axs[0].bar(x-.18,initial,.36,color=BLUE,label='Input b')
        axs[0].bar(x+.18,final,.36,color=ORANGE,label='Normalized inverse')
        axs[0].set(xticks=x,xticklabels=['lambda = '+format(v['eigenvalue'],'.3g')for v in rows],ylabel='Weight in eigenbasis',ylim=(0,1.08));axs[0].legend(fontsize=9)
        axs[1].bar([v['basis']for v in r['normalized_solution']],[v['probability']for v in r['normalized_solution']],color=TEAL)
        axs[1].set(ylabel='Output measurement probability',ylim=(0,1.08))
        axs[1].text(.5,.94,'Ancilla success = '+format(r['success_probability'],'.6g'),transform=axs[1].transAxes,ha='center')
        out.append(('hhl-eigenweights',f))
    elif key=='Q08':
        f,axs=chart(2,'Q08 | Hard-margin and least-squares SVM');x=np.linspace(min(v[0]for v in p['points'])-1,max(v[0]for v in p['points'])+1,100)
        wh=np.array(r['hard_margin']['weight']);wl=np.array(r['least_squares_weight']);bh=r['hard_margin']['bias'];bl=r['solution_b_alpha'][0]
        axs[0].plot(x,wh[0]*x+bh,color=BLUE,label='Hard-margin')
        axs[0].plot(x,wl[0]*x+bl,color=ORANGE,ls='--',label='Least squares')
        axs[0].axhline(0,color='#7d878e',lw=.8);axs[0].scatter([v[0]for v in p['points']],p['labels'],color='#1b2932',marker='x',s=55,label='Targets')
        axs[0].set(xlabel='First input coordinate',ylabel='Decision score');axs[0].legend(fontsize=9)
        rows=r['classification_rows'];xx=np.arange(len(rows));axs[1].bar(xx,[v['minus_probability']for v in rows],color=TEAL);axs[1].axhline(.5,color=ORANGE,ls='--')
        axs[1].set(xticks=xx,xticklabels=[str(v['point'])for v in rows],ylabel='Interference P(-)',ylim=(0,1));axs[1].tick_params(axis='x',labelrotation=25,labelsize=8)
        out.append(('svm-comparison',f))
    elif key=='Q09':
        f,axs=chart(2,'Q09 | Two-qubit feature kernel and SVM coefficients');K=np.array(r['kernel_matrix'])
        im=axs[0].imshow(K,vmin=0,vmax=1,cmap='Blues');f.colorbar(im,ax=axs[0],shrink=.8,label='Kernel')
        axs[0].set(xlabel='Training index j',ylabel='Training index i',xticks=range(len(K)),yticks=range(len(K)))
        for i in range(len(K)):
            for j in range(len(K)):axs[0].text(j,i,f'{K[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white'if K[i,j]>.6 else'#172f43')
        a=r['hard_svm']['alpha_signed'];axs[1].bar(range(len(a)),a,color=[BLUE if x<0 else ORANGE for x in a]);axs[1].axhline(0,color='#7d878e',lw=.8)
        axs[1].set(xlabel='Training index',ylabel='Signed SVM coefficient',xticks=range(len(a)))
        out.append(('quantum-kernel',f))
    elif key=='Q10':
        f,axs=chart(2,'Q10 | Twenty parameter updates');rows=r['training_rows'];steps=[v['step']for v in rows]
        axs[0].plot(steps,[v['mean_loss']for v in rows],color=BLUE,marker='o',ms=3);axs[0].set(xlabel='Update',ylabel='Mean half squared error');axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
        for i,x in enumerate(p['x']):axs[1].plot(steps,[v['point_rows'][i]['probability_one']for v in rows],label=f'x={x}, y={p["y"][i]}',color=[BLUE,TEAL,ORANGE,PURPLE][i],ls=['-','--','-','--'][i])
        axs[1].set(xlabel='Update',ylabel='P(1)',ylim=(0,1));axs[1].legend(fontsize=8,loc='center right')
        out.append(('vqc-training',f))
        f,axs=chart(2,'Q10 | Finite difference: truncation error and shot variance')
        for j,color in [(0,BLUE),(1,ORANGE)]:
            rr=[v for v in r['finite_difference_rows']if v['parameter']==j];hs=[v['h']for v in rr]
            axs[0].loglog(hs,[v['absolute_error']for v in rr],marker='o',color=color,label=f'Parameter {j}')
            axs[1].loglog(hs,[v['shot_variance']for v in rr],marker='o',color=color,label=f'Finite difference {j}')
            sv=rows[0]['point_rows'][0]['parameter_shift'][j]['shot_gradient_variance']
            axs[1].axhline(sv,color=color,ls='--',label=f'Parameter shift {j}')
        axs[0].set(xlabel='Finite step h',ylabel='Absolute derivative error');axs[1].set(xlabel='Finite step h',ylabel='Estimator variance');axs[0].legend(fontsize=9);axs[1].legend(fontsize=8)
        out.append(('gradient-estimation',f))
    elif key=='Q11':
        f,axs=chart(2,'Q11 | One-layer QAOA landscape and final cuts');grid=r['grid_rows']
        vals=np.array([v['expected_cut']for v in grid]).reshape(p['beta_grid'],p['gamma_grid'])
        im=axs[0].imshow(vals,origin='lower',extent=[0,2*np.pi,0,np.pi/2],aspect='auto',cmap='viridis');f.colorbar(im,ax=axs[0],shrink=.8,label='Expected cut')
        axs[0].scatter([p['gamma']],[p['beta']],marker='x',c='white',s=55);axs[0].set(xlabel='gamma',ylabel='beta')
        rr=r['basis_rows'];axs[1].bar(range(len(rr)),[v['probability']for v in rr],color=[ORANGE if v['cut_size']==r['maximum_classical_cut']else BLUE for v in rr])
        axs[1].set(xticks=range(len(rr)),xticklabels=[v['bit_string']for v in rr],ylabel='Probability',xlabel='Bit string; orange = maximum cut');axs[1].tick_params(axis='x',labelrotation=45)
        out.append(('qaoa-landscape',f))
    elif key=='Q12':
        f,axs=chart(1,'Q12 | Entanglement and the visible-qubit response');ax=axs[0]
        for row,color in zip(r['entanglement_rows'],[BLUE,TEAL,ORANGE,PURPLE]):
            curve=row['measurement_curve'];ax.plot([v['theta']for v in curve],[v['probability_zero']for v in curve],label='a = '+format(row['schmidt_angle']/np.pi,'.4g')+' pi',color=color)
        ax.set(xlabel='Visible Ry angle',ylabel='P(visible = 0)',ylim=(-.03,1.03));ax.legend(fontsize=9)
        out.append(('entanglement-visible',f))
        f,axs=chart(2,'Q12 | Product-state global cost: gradient scale and shot budget');rr=r['scaling_rows'];n=[v['n']for v in rr]
        axs[0].semilogy(n,[v['global_gradient_variance']for v in rr],color=BLUE,marker='o',ms=3,label='Global all-zero cost')
        axs[0].semilogy(n,[v['local_gradient_variance']for v in rr],color=ORANGE,ls='--',label='First-qubit cost')
        axs[0].set(xlabel='Qubits n',ylabel='Gradient variance');axs[0].legend(fontsize=8)
        axs[1].semilogy(n,[v['shots_per_shift_for_SE_at_most_tenth_of_std']for v in rr],color=TEAL,marker='o',ms=3)
        axs[1].set(xlabel='Qubits n',ylabel='Shots per shifted circuit')
        for ax in axs:ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        out.append(('gradient-concentration',f))
    elif key=='Q13':
        f,axs=chart(2,'Q13 | Gibbs state in the computational basis');rr=r['measurement_rows']
        axs[0].bar([v['basis']for v in rr],[v['probability']for v in rr],color=BLUE);axs[0].set(ylabel='Measurement probability',xlabel='Bit string')
        rho=matrix(r['density_matrix']).real;lim=np.max(abs(rho));im=axs[1].imshow(rho,vmin=-lim,vmax=lim,cmap='RdBu_r')
        for i in range(4):
            for j in range(4):axs[1].text(j,i,f'{rho[i,j]:.3f}',ha='center',va='center',color='white'if abs(rho[i,j])>.6*lim else'#172f43',fontsize=9)
        axs[1].set(xticks=range(4),yticks=range(4),xticklabels=['00','01','10','11'],yticklabels=['00','01','10','11'],title='Real part of density matrix')
        f.colorbar(im,ax=axs[1],shrink=.8)
        out.append(('gibbs-state',f))
    return out
