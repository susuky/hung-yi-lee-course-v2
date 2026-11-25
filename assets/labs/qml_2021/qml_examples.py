"""可逐步重算的量子機器學習教學例。基底順序採最高位在左：00,01,10,11。
所有矩陣以 NumPy 在一般電腦計算；這是小型電路的完整振幅模擬。
"""
from __future__ import annotations
import json, math, itertools
from fractions import Fraction
from pathlib import Path
import numpy as np

I=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]],complex)
Z=np.diag([1,-1]).astype(complex)
H=np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
ZERO=np.array([1,0],complex)
PLUS=H@ZERO
MINUS=np.array([1,-1],complex)/np.sqrt(2)
CNOT=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],complex)
SWAP=np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]],complex)

def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,(np.complexfloating,complex)):return {'re':float(v.real),'im':float(v.imag)}
    if isinstance(v,(np.floating,)):return float(v)
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,dict):return {str(k):clean(x)for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x)for x in v]
    return v

def normed(v):
    a=np.asarray(v,complex);return a/np.linalg.norm(a)
def rotation(P,t):return math.cos(t/2)*I-1j*math.sin(t/2)*P
def rx(t):return rotation(X,t)
def ry(t):return rotation(Y,t)
def rz(t):return rotation(Z,t)
def phase(t):return np.diag([1,np.exp(1j*t)])
def density(v):return np.outer(v,np.conj(v))
def state_rows(v,labels=None):
    v=np.asarray(v).ravel();n=max(1,int(math.ceil(math.log2(len(v)))))
    return [{'basis':labels[i]if labels else format(i,f'0{n}b'),'re':float(a.real),'im':float(a.imag),'probability':float(abs(a)**2)}for i,a in enumerate(v)]
def tensor(*ops):
    out=np.array([1],complex)
    for a in ops:out=np.kron(out,a)
    return out
def partial_first(v):
    a=np.asarray(v).reshape(2,-1);return a@a.conj().T
def entropy(rho):
    vals=np.linalg.eigvalsh(rho);return float(-sum(x*math.log2(x)for x in vals if x>1e-14))
def measured(v,basis):
    return np.abs(basis.conj().T@v)**2
def binary_bases():
    return {'Z':I,'X':H,'Y':np.array([[1,1],[1j,-1j]],complex)/np.sqrt(2)}
def real_expect(v,op):return float(np.vdot(v,op@v).real)

def q01(p):
    t,f,g,R=p['theta'],p['phi'],p['global_phase'],p['shots']
    v=np.array([np.cos(t/2),np.exp(1j*f)*np.sin(t/2)])
    alt=np.array([np.cos(t/2),np.sin(t/2)],complex)
    rows=[]
    for name,B in binary_bases().items():
        pr=measured(v,B);prg=measured(np.exp(1j*g)*v,B);pra=measured(alt,B)
        for j in range(2):
            rows.append({'axis':name,'outcome':'+1'if j==0 else'-1','probability':pr[j],'global_phase_probability':prg[j],'zero_relative_phase_probability':pra[j],'expected_count':R*pr[j],'frequency_standard_error':np.sqrt(pr[j]*(1-pr[j])/R)})
    return clean({'state':state_rows(v),'bra':np.conj(v),'norm_squared':np.vdot(v,v).real,'density_matrix':density(v),'global_phase_state':state_rows(np.exp(1j*g)*v),'zero_relative_phase_state':state_rows(alt),'bloch_xyz':[real_expect(v,P)for P in [X,Y,Z]],'measurement_rows':rows,'plus_inner_product':np.vdot(PLUS,v),'minus_inner_product':np.vdot(MINUS,v)})

def q02(p):
    t,f=p['theta'],p['phase']
    tof=np.eye(8,dtype=complex);tof[[6,7]]=tof[[7,6]]
    gates={'X':X,'Y':Y,'Z':Z,'H':H,'Rx':rx(f),'Ry':ry(f),'Rz':rz(f),'P':phase(f),'S':phase(np.pi/2),'T':phase(np.pi/4),'CNOT':CNOT,'SWAP':SWAP,'Toffoli':tof,'CZ':np.diag([1,1,1,-1])}
    start=tensor(ZERO,ZERO);stage=tensor(ry(t),I)@start;bell=CNOT@stage
    truth=[]
    for name in ['CNOT','SWAP','Toffoli']:
        mat=gates[name];n=int(math.log2(len(mat)))
        for j in range(len(mat)):truth.append({'gate':name,'input':format(j,f'0{n}b'),'output':format(int(np.argmax(abs(mat[:,j]))),f'0{n}b')})
    correlations=[]
    for name,B in binary_bases().items():
        probs=measured(bell,tensor(B,B))
        for j,z in enumerate(probs):correlations.append({'axis':name,'outcomes':['++','+-','-+','--'][j],'probability':z})
    cp=np.diag([1,1,1,np.exp(1j*f)])
    cr=np.diag([1,1,np.exp(-1j*f/2),np.exp(1j*f/2)])
    ctl=tensor(PLUS,ZERO)
    cpout=tensor(H,I)@cp@ctl;crout=tensor(H,I)@cr@ctl
    U=phase(f);v=np.array([np.sqrt(3)/2,1j/2])
    realv=np.column_stack([v.real,v.imag]).ravel()
    realU=np.kron(U.real,np.eye(2))+np.kron(U.imag,np.array([[0,-1],[1,0]]))
    realout=realU@realv
    return clean({'gate_matrices':gates,'unitarity_residuals':{k:np.max(abs(a.conj().T@a-np.eye(len(a))))for k,a in gates.items()},'truth_table':truth,'initial':state_rows(start),'after_Ry_first':state_rows(stage),'after_CNOT':state_rows(bell),'reduced_first_qubit':partial_first(bell),'entanglement_entropy_bits':entropy(partial_first(bell)),'joint_measurements':correlations,'isolated_P_output':state_rows(phase(f)@PLUS),'isolated_Rz_output':state_rows(rz(f)@PLUS),'P_equals_global_times_Rz_residual':np.max(abs(phase(f)-np.exp(1j*f/2)*rz(f))),'controlled_phase':{'input':state_rows(ctl),'CP':cp,'CRz':cr,'after_CP_then_H':state_rows(cpout),'after_CRz_then_H':state_rows(crout),'control_zero_CP':sum(abs(cpout[:2])**2),'control_zero_CRz':sum(abs(crout[:2])**2),'control_zero_CRz_formula':(1+np.cos(f/2))/2},'real_encoding':{'original_state':state_rows(v),'complex_U':U,'encoded_state':realv,'real_U':realU,'encoded_output':realout,'decoded_output':realout.reshape(-1,2)[:,0]+1j*realout.reshape(-1,2)[:,1],'direct_output':U@v}})

def q03(p):
    n=p['n'];N=2**n;marked=p['marked'];s=np.ones(N,complex)/np.sqrt(N)
    oracle=np.eye(N,dtype=complex)
    for x in marked:oracle[x,x]=-1
    diff=2*np.outer(s,s.conj())-np.eye(N)
    Uf=np.zeros((2*N,2*N),complex);truth=[]
    for x in range(N):
        fx=int(x in marked)
        for y in [0,1]:
            Uf[2*x+(y^fx),2*x+y]=1
            truth.append({'x':format(x,f'0{n}b'),'y':y,'f_x':fx,'output_x':x,'output_y':y^fx})
    regular=Uf@tensor(s,ZERO);kick=Uf@tensor(s,MINUS)
    projected=kick.reshape(N,2)@MINUS.conj()
    v=s.copy();rows=[{'iteration':0,'state':state_rows(v),'success_probability':sum(abs(v[marked])**2),'formula':math.sin(math.asin(math.sqrt(len(marked)/N)))**2}]
    angle=math.asin(math.sqrt(len(marked)/N))
    for k in range(1,p['iterations']+1):
        mid=oracle@v;v=diff@mid
        rows.append({'iteration':k,'after_phase_oracle':state_rows(mid),'state':state_rows(v),'success_probability':sum(abs(v[marked])**2),'formula':math.sin((2*k+1)*angle)**2})
    return clean({'oracle_truth_table':truth,'oracle_Uf':Uf,'ordinary_output':state_rows(regular),'kickback_output':state_rows(kick),'kickback_projected_data':state_rows(projected),'phase_oracle':oracle,'diffusion_matrix':diff,'grover_rows':rows,'angle':angle})

def q04(p):
    N,a,Q=p['N'],p['base'],p['fourier_size']
    r=next(k for k in range(1,N+1)if pow(a,k,N)==1)
    residues=sorted({pow(a,j,N)for j in range(Q)})
    amp=np.zeros((Q,len(residues)),complex)
    modrows=[]
    for j in range(Q):modrows.append({'a':j,'base_power_mod_N':pow(a,j,N)})
    for k,residue in enumerate(residues):
        indicator=np.array([int(row['base_power_mod_N']==residue)for row in modrows])
        amp[:,k]=np.fft.ifft(indicator)
    pc=np.sum(abs(amp)**2,axis=1)
    fourier=[]
    for c in range(Q):
        fourier.append({'c':c,'c_over_Q':c/Q,'probability':pc[c],'joint_amplitudes':[{'residue':s,'re':amp[c,k].real,'im':amp[c,k].imag,'probability':abs(amp[c,k])**2}for k,s in enumerate(residues)]})
    peak=[]
    for c in sorted(range(Q),key=lambda j:(-pc[j],j))[:min(12,Q)]:
        rat=Fraction(c,Q).limit_denominator(N-1);d=rat.denominator
        candidate=next((d*k for k in range(1,N//d+1)if pow(a,d*k,N)==1),None) if d>1 else None
        peak.append({'c':c,'probability':pc[c],'fraction_numerator':rat.numerator,'fraction_denominator':d,'verified_multiple':candidate})
    half=pow(a,r//2,N)if r%2==0 else None
    product=27644437*16769023
    return clean({'N':N,'base':a,'Q':Q,'required_Q_range':[N*N,2*N*N],'period':r,'period_values':[pow(a,j,N)for j in range(r)],'modular_exponent_rows':modrows,'residue_values':residues,'fourier_rows':fourier,'probability_sum':sum(pc),'largest_peaks':peak,'half_power_mod_N':half,'gcd_minus':math.gcd(half-1,N)if half is not None else None,'gcd_plus':math.gcd(half+1,N)if half is not None else None,'lecture_integer':{'left_factor':27644437,'right_factor':16769023,'product':product,'bit_length':product.bit_length(),'log2':math.log2(product)}})

def q05(p):
    strings=p['basis_strings'];n=len(strings[0]);N=2**n
    distinct=np.zeros(N,complex)
    for s in strings:distinct[int(s,2)]+=1/np.sqrt(len(strings))
    dup=p['duplicate_strings'];naive=np.zeros(N,complex)
    for s in dup:naive[int(s,2)]+=1/np.sqrt(len(dup))
    counts=np.array([sum(int(s,2)==j for s in dup)for j in range(N)])
    qsample=np.sqrt(counts/len(dup))
    address_size=2**math.ceil(math.log2(len(dup)))
    indexed=np.zeros((address_size,N),complex)
    for i,s in enumerate(dup):indexed[i,int(s,2)]=1/np.sqrt(len(dup))
    amp_inputs=p['amplitude_vectors'];amps=[]
    size=2**math.ceil(math.log2(len(amp_inputs[0])))
    data=np.zeros((2**math.ceil(math.log2(len(amp_inputs))),size),complex)
    for j,raw in enumerate(amp_inputs):
        norm=float(np.linalg.norm(raw));v=np.zeros(size,complex);v[:len(raw)]=np.array(raw)/norm
        amps.append({'record':j,'raw_vector':raw,'norm':norm,'state':state_rows(v)})
        data[j]=v/np.sqrt(len(amp_inputs))
    qp=np.array(p['example_probabilities']);fv=p['example_function']
    example=np.zeros(2*len(qp),complex)
    for j,x in enumerate(qp):example[2*j+fv[j]]=np.sqrt(x)
    return clean({'basis_state':state_rows(distinct),'basis_norm_squared':np.vdot(distinct,distinct).real,'duplicate_naive_state':state_rows(naive),'duplicate_naive_norm_squared':np.vdot(naive,naive).real,'duplicate_normalized_state':state_rows(normed(naive)),'empirical_frequencies':counts/len(dup),'qsample_state':state_rows(qsample),'indexed_duplicate_state':state_rows(indexed.ravel()),'indexed_data_marginal':np.sum(abs(indexed)**2,axis=0),'amplitude_encodings':amps,'indexed_amplitude_dataset':state_rows(data.ravel()),'address_qubits':int(math.log2(len(data))),'feature_qubits':int(math.log2(size)),'quantum_example_state':state_rows(example),'example_label_one_probability':sum(qp[j]for j,x in enumerate(fv)if x==1)})

def q06(p):
    u=np.array(p['u'],float);v=np.array(p['v'],float)
    un=normed(u);vn=normed(v);over=np.vdot(un,vn)
    before=tensor(PLUS,un,vn)
    swap_control=np.eye(len(before),dtype=complex);d=len(un)
    for i in range(d):
        for j in range(d):
            source=d*d+i*d+j;dest=d*d+j*d+i
            swap_control[:,source]=0;swap_control[dest,source]=1
    after_swap=swap_control@before
    after_H=tensor(H,np.eye(d),np.eye(d))@after_swap
    cluster=[]
    cu=np.array(p['cluster_u'],float)
    for label,raw in p['clusters'].items():
        V=np.array(raw,float);M=len(V);normu=np.linalg.norm(cu);normv=np.linalg.norm(V,axis=1)
        psi=np.vstack([cu/normu,V/(normv[:,None]*np.sqrt(M))])/np.sqrt(2)
        z=normu**2+np.mean(normv**2)
        phi=np.concatenate([[normu],-normv/np.sqrt(M)])/np.sqrt(z)
        projected=phi@psi
        prob=float(projected@projected);dist=float(np.sum((cu-V.mean(axis=0))**2))
        address_dim=2**math.ceil(math.log2(M+1))
        psi_pad=np.zeros((address_dim,len(cu)),complex);psi_pad[:M+1]=psi
        phi_pad=np.zeros(address_dim,complex);phi_pad[:M+1]=phi
        mixed_swap_input=tensor(PLUS,phi_pad,psi_pad.ravel()).reshape(2,address_dim,address_dim,len(cu))
        mixed_swapped=mixed_swap_input.copy();mixed_swapped[1]=mixed_swapped[1].transpose(1,0,2)
        mixed_final=np.einsum('ab,bijk->aijk',H,mixed_swapped)
        swap_zero=float(np.sum(abs(mixed_final[0])**2))
        tiny=p['small_time'];prep=np.concatenate([[1],-np.ones(M)/np.sqrt(M)])/np.sqrt(2)
        norms=np.concatenate([[normu],normv]);one= -1j*prep*np.sin(norms*tiny)
        cluster.append({'cluster':label,'centroid':V.mean(axis=0),'u_norm':normu,'v_norms':normv,'psi_rows':psi,'psi_norm_squared':np.sum(psi**2),'phi':phi,'phi_norm_squared':phi@phi,'Z':z,'projected_feature_vector':projected,'projection_probability':prob,'ancilla_qubits':int(math.log2(address_dim)),'padded_psi_state':state_rows(psi_pad.ravel()),'padded_phi_state':state_rows(phi_pad),'swap_projection_final':state_rows(mixed_final.ravel()),'swap_control_zero_q':swap_zero,'projection_p_from_2q_minus_1':2*swap_zero-1,'squared_distance':dist,'two_Z_times_probability':2*z*prob,'Z_times_probability':z*prob,'small_time':tiny,'small_time_ancilla_one':one,'small_time_probability':np.sum(abs(one)**2),'small_time_leading_Z_t2_over_2':z*tiny**2/2})
    return clean({'u_norm':np.linalg.norm(u),'v_norm':np.linalg.norm(v),'normalized_u':state_rows(un),'normalized_v':state_rows(vn),'inner_product':over,'fidelity':abs(over)**2,'swap_test_before':state_rows(before),'after_controlled_SWAP':state_rows(after_swap),'swap_test_final':state_rows(after_H),'ancilla_zero_probability':sum(abs(after_H[:d*d])**2),'ancilla_zero_formula':(1+abs(over)**2)/2,'normalized_distance_squared':np.sum(abs(un-vn)**2),'raw_distance_squared':np.sum((u-v)**2),'interference_minus_probability':(1-over.real)/2,'clusters':cluster})

def q07(p):
    A=np.array(p['A'],float);b=normed(p['b']);lam,V=np.linalg.eigh(A)
    for j in range(V.shape[1]):
        if V[np.argmax(abs(V[:,j])),j]<0:V[:,j]*=-1
    beta=V.conj().T@b;C=p['C'];raw=np.linalg.solve(A,b)
    one=V@(beta*C/lam);zero=V@(beta*np.sqrt(np.maximum(0,1-(C/lam)**2)))
    success=float(np.vdot(one,one).real);v=one/np.sqrt(success)
    rows=[]
    for j in range(len(lam)):
        rows.append({'eigenvalue':lam[j],'eigenvector':V[:,j],'beta':beta[j],'inverse_coefficient':beta[j]/lam[j],'ancilla_zero_amplitude':np.sqrt(max(0,1-(C/lam[j])**2)),'ancilla_one_amplitude':C/lam[j],'success_contribution':abs(beta[j])**2*(C/lam[j])**2})
    return clean({'A':A,'b':state_rows(b),'eigen_rows':rows,'condition_number':max(abs(lam))/min(abs(lam)),'unnormalized_solution':raw,'solution_norm':np.linalg.norm(raw),'A_times_solution':A@raw,'after_exact_inverse_rotation_and_uncompute':state_rows(np.column_stack([zero,one]).ravel()),'ancilla_one_unnormalized':state_rows(one),'success_probability':success,'normalized_solution':state_rows(v),'Z_expectation':real_expect(v,Z),'raw_quadratic_Z':np.vdot(raw,Z@raw).real,'solution_norm_squared_times_expectation':np.linalg.norm(raw)**2*real_expect(v,Z)})

def hard_svm(K,y):
    K=np.asarray(K,float);y=np.asarray(y,float);m=len(y);Q=K*y[:,None]*y[None,:]
    solutions=[]
    for mask in range(1,2**m):
        S=[j for j in range(m)if mask>>j&1]
        if len(S)<2:continue
        matrix=np.block([[Q[np.ix_(S,S)],y[S,None]],[y[None,S],np.zeros((1,1))]])
        try:solution=np.linalg.solve(matrix,np.r_[np.ones(len(S)),0])
        except np.linalg.LinAlgError:continue
        alpha=np.zeros(m);alpha[S]=solution[:-1];bias=solution[-1]
        scores=K@(alpha*y)+bias;margins=y*scores
        if min(alpha)>=-1e-8 and min(margins)>=1-1e-8:
            objective=sum(alpha)-alpha@Q@alpha/2
            solutions.append((objective,alpha,bias,margins))
    if not solutions:raise ValueError('此組資料沒有找到 hard-margin 可行解')
    objective,alpha,bias,margins=max(solutions,key=lambda t:t[0])
    return {'alpha_unsigned':alpha,'alpha_signed':alpha*y,'bias':bias,'training_scores':K@(alpha*y)+bias,'training_margins':margins,'dual_objective':objective,'squared_weight_norm':alpha@Q@alpha,'support_indices':[j for j,a in enumerate(alpha)if a>1e-8]}

def q08(p):
    data=np.array(p['points'],float);y=np.array(p['labels'],float);m=len(y);K=data@data.T;gamma=p['gamma']
    hard=hard_svm(K,y);hard['weight']=data.T@hard['alpha_signed']
    F=np.block([[np.zeros((1,1)),np.ones((1,m))],[np.ones((m,1)),K+np.eye(m)/gamma]])
    target=np.r_[0,y];sol=np.linalg.solve(F,target);b,alpha=sol[0],sol[1:];w=data.T@alpha
    residual=y-(K@alpha+b)
    chi=data/np.sqrt(np.trace(K));rho=chi@chi.T
    queries=[]
    Nu=b*b+sum(alpha**2*np.sum(data**2,axis=1))
    utilde=np.zeros((m+1,data.shape[1]),float);utilde[0,0]=b;utilde[1:]=alpha[:,None]*data;utilde/=np.sqrt(Nu)
    for raw in p['queries']:
        x=np.array(raw);Nx=1+m*(x@x);xtilde=np.vstack([np.r_[1,np.zeros(data.shape[1]-1)],np.tile(x,(m,1))])/np.sqrt(Nx)
        dot=float(np.sum(utilde*xtilde));score=float(b+w@x);prob=(1-dot)/2
        queries.append({'point':x,'hard_score':hard['bias']+hard['weight']@x,'least_squares_score':score,'N_u':Nu,'N_x':Nx,'u_tilde':utilde,'x_tilde':xtilde,'interference_inner_product':dot,'score_over_sqrt_Nu_Nx':score/np.sqrt(Nu*Nx),'minus_probability':prob,'predicted_class':1 if score>0 else(-1 if score<0 else 0)})
    return clean({'K':K,'hard_margin':hard,'least_squares_F':F,'right_hand_side':target,'solution_b_alpha':sol,'F_times_solution':F@sol,'least_squares_weight':w,'training_scores':K@alpha+b,'training_residuals':residual,'primal_objective':(w@w+gamma*(residual@residual))/2,'chi_matrix':chi,'partial_trace_record_density':rho,'K_over_trace':K/np.trace(K),'density_eigenvalues':np.linalg.eigvalsh(rho),'classification_rows':queries})

def feature(x):
    x1,x2=x;z1=np.array([1,1,-1,-1]);z2=np.array([1,-1,1,-1]);phase_angles=x1*z1+x2*z2+(np.pi-x1)*(np.pi-x2)*z1*z2
    D=np.diag(np.exp(1j*phase_angles));HH=np.kron(H,H);v=np.array([1,0,0,0],complex)
    stages=[v.copy()]
    for op in [HH,D,HH,D]:v=op@v;stages.append(v.copy())
    return v,D@HH@D@HH,phase_angles,stages

def q09(p):
    points=p['points'];fs=[feature(x)for x in points];vectors=[r[0]for r in fs];m=len(points)
    K=np.array([[abs(np.vdot(a,b))**2 for b in vectors]for a in vectors])
    direct=np.array([[np.trace(density(a)@density(b)).real for b in vectors]for a in vectors])
    svm=hard_svm(K,p['labels']);pairrows=[]
    for i in range(m):
        for j in range(m):
            state=fs[i][1].conj().T@fs[j][1]@np.array([1,0,0,0])
            pairrows.append({'i':i,'j':j,'overlap':np.vdot(vectors[i],vectors[j]),'inverse_circuit_state':state_rows(state),'kernel':K[i,j],'density_trace':direct[i,j],'shots':p['shots'],'standard_error':np.sqrt(max(0,K[i,j]*(1-K[i,j]))/p['shots'])})
    preds=[]
    for x in p['queries']:
        v=feature(x)[0];k=np.array([abs(np.vdot(t,v))**2 for t in vectors]);terms=svm['alpha_signed']*k;score=sum(terms)+svm['bias']
        preds.append({'point':x,'state':state_rows(v),'kernel_with_training':k,'weighted_terms':terms,'bias':svm['bias'],'score':score,'predicted_class':1 if score>0 else -1})
    return clean({'training_feature_rows':[{'point':points[j],'phase_angles':fs[j][2],'stages':[state_rows(a)for a in fs[j][3]],'feature_unitary':fs[j][1]}for j in range(m)],'kernel_matrix':K,'density_trace_matrix':direct,'kernel_eigenvalues':np.linalg.eigvalsh(K),'pair_rows':pairrows,'hard_svm':svm,'prediction_rows':preds})

def vqc_point(x,theta):
    a,b=theta;v=ry(b)@rz(a)@ry(x)@ZERO;prob=float(abs(v[1])**2)
    analytic=(1-np.cos(b)*np.cos(x)+np.sin(b)*np.sin(x)*np.cos(a))/2
    derivatives=np.array([-np.sin(b)*np.sin(x)*np.sin(a)/2,(np.sin(b)*np.cos(x)+np.cos(b)*np.sin(x)*np.cos(a))/2])
    return v,prob,analytic,derivatives

def q10(p):
    theta=np.array(p['theta'],float);xs=p['x'];ys=p['y'];lr=p['learning_rate'];R=p['shots'];history=[]
    for step in range(p['steps']+1):
        rows=[];grad=np.zeros(2);loss=0
        for x,y in zip(xs,ys):
            v,prob,analytic,der=vqc_point(x,theta);shift=[]
            for j in range(2):
                up=theta.copy();down=theta.copy();up[j]+=np.pi/2;down[j]-=np.pi/2
                pp=vqc_point(x,up)[1];pm=vqc_point(x,down)[1]
                shift.append({'parameter':j,'plus_probability':pp,'minus_probability':pm,'derivative':(pp-pm)/2,'analytic_derivative':der[j],'shot_gradient_variance':(pp*(1-pp)+pm*(1-pm))/(4*R)})
            residual=prob-y;point_loss=residual**2/2;point_gradient=residual*np.array([s['derivative']for s in shift]);grad+=point_gradient/len(xs);loss+=point_loss/len(xs)
            rows.append({'x':x,'target':y,'state':state_rows(v),'probability_one':prob,'analytic_probability_one':analytic,'residual':residual,'half_squared_error':point_loss,'parameter_shift':shift,'loss_gradient':point_gradient})
        history.append({'step':step,'theta':theta.copy(),'point_rows':rows,'mean_loss':loss,'mean_gradient':grad.copy(),'next_theta':theta-lr*grad if step<p['steps']else theta.copy()})
        if step<p['steps']:theta-=lr*grad
    initial=np.array(p['theta'],float);x=xs[0];exact=vqc_point(x,initial)[3]
    finite=[]
    for h in p['finite_steps']:
        for j in range(2):
            up=initial.copy();down=initial.copy();up[j]+=h;down[j]-=h
            pp=vqc_point(x,up)[1];pm=vqc_point(x,down)[1]
            fd=(pp-pm)/(2*h)
            finite.append({'h':h,'parameter':j,'plus_probability':pp,'minus_probability':pm,'finite_difference':fd,'analytic_derivative':exact[j],'absolute_error':abs(fd-exact[j]),'shot_variance':(pp*(1-pp)+pm*(1-pm))/(4*h*h*R)})
    t=p['shared_theta']
    def shared(a,b):return real_expect(ry(b)@ry(a)@ZERO,Z)
    global_shift=(shared(t+np.pi/2,t+np.pi/2)-shared(t-np.pi/2,t-np.pi/2))/2
    gates=[(shared(t+np.pi/2,t)-shared(t-np.pi/2,t))/2,(shared(t,t+np.pi/2)-shared(t,t-np.pi/2))/2]
    return clean({'training_rows':history,'finite_difference_rows':finite,'shared_parameter':{'theta':t,'expectation':shared(t,t),'analytic_expectation':np.cos(2*t),'analytic_derivative':-2*np.sin(2*t),'shift_both_gates_at_once':global_shift,'individual_gate_contributions':gates,'sum_of_gate_contributions':sum(gates)}})

def cut_values(n,edges):
    return np.array([sum(((j>>(n-1-a))&1)!=((j>>(n-1-b))&1)for a,b in edges)for j in range(2**n)],float)
def qaoa_state(n,cost,beta,gamma):
    initial=np.ones(2**n,complex)/np.sqrt(2**n);phase_state=np.exp(-1j*gamma*cost)*initial
    mixer=np.array([1],complex)
    for _ in range(n):mixer=np.kron(mixer,rx(2*beta))
    return mixer@phase_state,phase_state

def q11(p):
    n=p['n'];cost=cut_values(n,p['edges']);v,mid=qaoa_state(n,cost,p['beta'],p['gamma'])
    rows=[]
    for j,a in enumerate(v):rows.append({'bit_string':format(j,f'0{n}b'),'cut_size':cost[j],'after_cost_re':mid[j].real,'after_cost_im':mid[j].imag,'final_re':a.real,'final_im':a.imag,'probability':abs(a)**2,'expected_cut_contribution':cost[j]*abs(a)**2})
    grid=[]
    for beta in np.linspace(0,np.pi/2,p['beta_grid']):
        for gamma in np.linspace(0,2*np.pi,p['gamma_grid']):
            out,_=qaoa_state(n,cost,beta,gamma);grid.append({'beta':beta,'gamma':gamma,'expected_cut':sum(cost*abs(out)**2),'probability_of_optimal_cut':sum(abs(out[cost==max(cost)])**2)})
    best=max(grid,key=lambda t:t['expected_cut'])
    return clean({'cost_diagonal':cost,'basis_rows':rows,'expected_cut':sum(cost*abs(v)**2),'maximum_classical_cut':max(cost),'uniform_expected_cut':np.mean(cost),'probability_of_optimal_cut':sum(abs(v[cost==max(cost)])**2),'grid_rows':grid,'best_grid_point':best,'parameter_count':2})

def q12(p):
    bloch=[]
    for a,b in p['rotation_pairs']:
        v=rx(b)@rz(a)@H@ZERO
        bloch.append({'alpha':a,'beta':b,'state':state_rows(v),'bloch_from_state':[real_expect(v,P)for P in [X,Y,Z]],'bloch_formula':[np.cos(a),np.cos(b)*np.sin(a),np.sin(b)*np.sin(a)]})
    ent=[]
    for a in p['schmidt_angles']:
        v=np.array([np.cos(a),0,0,np.sin(a)],complex);rho=partial_first(v);curve=[]
        for t in np.linspace(0,2*np.pi,p['curve_points']):
            rotated=tensor(ry(t),I)@v;prob=sum(abs(rotated[:2])**2)
            curve.append({'theta':t,'probability_zero':prob,'analytic_probability_zero':(1+np.cos(2*a)*np.cos(t))/2,'derivative':-np.cos(2*a)*np.sin(t)/2})
        ent.append({'schmidt_angle':a,'state':state_rows(v),'reduced_density':rho,'purity':np.trace(rho@rho).real,'entropy_bits':entropy(rho),'measurement_curve':curve})
    anglegrid=np.arange(p['enumeration_angles'])*2*np.pi/p['enumeration_angles']
    moment=[]
    for n in p['enumeration_qubits']:
        samples=[]
        for values in itertools.product(anglegrid,repeat=n):
            values=np.array(values);factors=np.cos(values/2)**2;grad=-np.sin(values[0])/2*np.prod(factors[1:])
            samples.append({'theta':values,'global_probability':np.prod(factors),'first_parameter_gradient':grad,'gradient_squared':grad**2})
        avg=np.mean([r['first_parameter_gradient']for r in samples]);var=np.mean([r['gradient_squared']for r in samples])-avg**2
        moment.append({'n':n,'sample_count':len(samples),'sample_rows':samples,'mean_gradient':avg,'gradient_variance':var,'analytic_variance':(1/8)*(3/8)**(n-1)})
    scaling=[]
    for n in range(1,p['maximum_qubits']+1):
        var=(1/8)*(3/8)**(n-1);scaling.append({'n':n,'global_gradient_variance':var,'global_gradient_standard_deviation':np.sqrt(var),'local_gradient_variance':1/8,'shots_per_shift_for_SE_at_most_tenth_of_std':math.ceil(12.5/var),'complex128_state_bytes':16*2**n,'SU_dimension':4**n-1})
    return clean({'bloch_rows':bloch,'entanglement_rows':ent,'exact_grid_moments':moment,'scaling_rows':scaling,'distribution_note':'各角度獨立均勻分布於 [0,2π)；8 點等距網格也精確積出本例所需的二階與四階三角矩。'})

def q13(p):
    terms=[tensor(Z,I),tensor(I,Z),tensor(Z,Z),tensor(X,I)]
    theta=np.array(p['theta'],float)
    def gibbs(t):
        h=sum(a*b for a,b in zip(t,terms));e,V=np.linalg.eigh(h);weights=np.exp(-e);partition=sum(weights);rho=(V*(weights/partition))@V.conj().T
        return h,e,V,weights,partition,rho
    h,e,V,weights,partition,rho=gibbs(theta)
    grad=[]
    for j,op in enumerate(terms):
        up=theta.copy();down=theta.copy();up[j]+=p['finite_h'];down[j]-=p['finite_h']
        fd=(np.log(gibbs(up)[4])-np.log(gibbs(down)[4]))/(2*p['finite_h'])
        grad.append({'parameter':j,'coefficient':theta[j],'term_matrix':op,'expectation':np.trace(rho@op).real,'log_Z_derivative':-np.trace(rho@op).real,'central_difference':fd})
    reduced=np.einsum('abcb->ac',rho.reshape(2,2,2,2))
    return clean({'Hamiltonian':h,'eigenvalues':e,'eigenvectors':V,'unnormalized_boltzmann_weights':weights,'partition_function':partition,'log_partition':np.log(partition),'density_matrix':rho,'trace':np.trace(rho).real,'measurement_rows':[{'basis':format(j,'02b'),'probability':rho[j,j].real}for j in range(4)],'visible_reduced_density':reduced,'energy_expectation':np.trace(rho@h).real,'purity':np.trace(rho@rho).real,'entropy_bits':entropy(rho),'coefficient_gradient_rows':grad})

FUNCS={f'Q{i:02d}':globals()[f'q{i:02d}']for i in range(1,14)}

def run_all(inputs):return {key:FUNCS[key](value)for key,value in inputs.items()}
def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();inputs=json.loads(args.inputs.read_text(encoding='utf-8'));results=run_all(inputs)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('完成 '+', '.join(results)+' -> '+str(args.output))
if __name__=='__main__':main()
