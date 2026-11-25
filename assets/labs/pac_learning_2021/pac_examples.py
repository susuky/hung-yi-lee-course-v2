"""PAC lecture examples. Inputs are explicit teaching cases except A03 source rows."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product,combinations
import json,math,argparse
def f(x): return F(str(x))
def number(x): return float(x) if isinstance(x,F) else x
def exact(x):
 x=f(x) if not isinstance(x,F) else x
 return {'exact':str(x),'value':float(x)}
def avg(v):return sum(v,F(0))/len(v)
def dot(a,b):return sum((f(x)*f(y)for x,y in zip(a,b)),F(0))
def a01(c):
 n=c['domain_size'];m=c['sample_size'];loss=[F(int(y!=1))for y in c['fixed_predictions']]
 rows=[]
 for s in product(range(n),repeat=m):
  fixed=avg([loss[i]for i in s]);seen=set(s);selected=[1 if i in seen else -1 for i in range(n)]
  tr=avg([F(int(selected[i]!=1))for i in s]);risk=F(n-len(seen),n)
  rows.append({'sample':list(s),'probability':exact(F(1,n**m)),'fixed_training_error':exact(fixed),'selected_predictions':selected,'selected_training_error':exact(tr),'selected_true_error':exact(risk)})
 rad=math.sqrt(math.log(2/c['test_delta'])/(2*c['test_n']))
 return {'rows':rows,'fixed_true_error':exact(avg(loss)),'mean_fixed_training_error':exact(avg([f(x['fixed_training_error']['exact'])for x in rows])),'mean_selected_training_error':exact(avg([f(x['selected_training_error']['exact'])for x in rows])),'mean_selected_true_error':exact(avg([f(x['selected_true_error']['exact'])for x in rows])),'independent_test':{'n':c['test_n'],'errors':c['test_errors'],'observed_error':c['test_errors']/c['test_n'],'delta':c['test_delta'],'two_sided_hoeffding_radius':rad,'lower':max(0,c['test_errors']/c['test_n']-rad),'upper':min(1,c['test_errors']/c['test_n']+rad)}}
def a02(c):
 target=[[f(x)for x in z]for z in c['target']]
 pts=[[f(x)for x in z]for z in c['positive']]
 box=[[min(x[k]for x in pts),max(x[k]for x in pts)]for k in range(2)]
 area=lambda b:(b[0][1]-b[0][0])*(b[1][1]-b[1][0])
 inside=lambda x,b:all(lo<=f(y)<=hi for y,(lo,hi)in zip(x,b))
 samples=[{'x':list(map(float,x)),'label':1,'prediction':1 if inside(x,box)else -1}for x in pts]+[{'x':x,'label':-1,'prediction':1 if inside(x,box)else-1}for x in c['negative']]
 eps=f(c['epsilon']);alpha=eps/4;tw=target[0][1]-target[0][0];th=target[1][1]-target[1][0]
 vx=alpha/th;hy=alpha/tw
 grid=[f(x)for x in c['atom_coordinates']];w=[[f(x)for x in z]for z in c['atom_weights']]
 marg=[[sum(row,F(0))for row in w],[sum((w[i][j]for i in range(len(grid))),F(0))for j in range(len(grid))]]
 atom=[];aa=f(c['atom_face_mass'])
 for axis,weights in zip(['x','y'],marg):
  left=[sum(weights[:i+1],F(0))for i in range(len(grid))]
  right=[sum(weights[i:],F(0))for i in range(len(grid))]
  si=next(i for i,v in enumerate(left)if v>=aa);ti=max(i for i,v in enumerate(right)if v>=aa)
  atom.append({'axis':axis,'marginal_masses':[exact(v)for v in weights],'left_closed_cumulative':[exact(v)for v in left],'right_closed_cumulative':[exact(v)for v in right],'s':exact(grid[si]),'t':exact(grid[ti]),'left_closed_mass':exact(left[si]),'left_open_mass':exact(left[si]-weights[si]),'right_closed_mass':exact(right[ti]),'right_open_mass':exact(right[ti]-weights[ti])})
 m=math.ceil(4/float(eps)*math.log(4/c['delta']))
 return {'samples':samples,'closure':[[exact(v)for v in z]for z in box],'training_error':exact(F(sum(z['label']!=z['prediction']for z in samples),len(samples))),'target_area':exact(area(target)),'learned_area':exact(area(box)),'true_error_under_unit_square_uniform':exact(area(target)-area(box)),'face_mass':exact(alpha),'vertical_strip_width':exact(vx),'horizontal_strip_height':exact(hy),'four_strip_union_area':exact(4*alpha-4*vx*hy),'sample_bound_real':4/float(eps)*math.log(4/c['delta']),'sample_bound_ceiling':m,'failure_bound_at_ceiling':4*math.exp(-m*float(eps)/4),'atoms':atom,'atom_epsilon_for_four_faces':exact(4*aa)}
def a03(c):
 rows=[];L=math.log(c['hypothesis_count'])+math.log(1/c['delta'])
 for a in c['checkpoints']:
  m=a['m']
  if 'wrong_floors'in a:k=c['target']-a['wrong_floors']
  else:k=max([x for x in c['sample_floors'][:m]if x<=c['target']]+[0])
  wrong=abs(c['target']-k);raw=L/m
  rows.append({'m':m,'threshold':k,'target':c['target'],'wrong_floors':wrong,'true_risk':exact(F(wrong,c['floor_count'])),'raw_consistent_bound':raw,'bound_with_known_unit_range':min(1,raw),'sample_law':f'D^{m}'})
 need=math.ceil(L/c['target_epsilon'])
 return {'log_hypotheses':math.log(c['hypothesis_count']),'log_inverse_delta':math.log(1/c['delta']),'log_sum':L,'rows':rows,'sample_size_for_requested_epsilon':need,'bound_at_requested_sample_size':L/need}
def a04(c):
 rows=[]
 for H in c['hypothesis_counts']:
  l1=math.log(H/c['delta']);l2=math.log(2*H/c['delta'])
  for m in c['sample_sizes']:
   eta=math.sqrt(l2/(2*m))
   rows.append({'H':H,'m':m,'delta':c['delta'],'epsilon':c['epsilon'],'log_H_over_delta':l1,'log_2H_over_delta':l2,'consistent_risk_bound':l1/m,'uniform_deviation_bound':eta,'erm_excess_bound':2*eta,'consistent_m':math.ceil(l1/c['epsilon']),'uniform_deviation_m':math.ceil(l2/(2*c['epsilon']**2)),'erm_excess_m':math.ceil(2*l2/c['epsilon']**2)})
 return {'rows':rows}
def a05(c):
 names=list(c['loss_vectors']);n=len(c['loss_vectors'][names[0]]);sample=c['sample_indices'];w=[f(x)for x in c['distribution']]
 rows=[]
 for name,v in c['loss_vectors'].items():
  pop=dot(w,v);train=avg([f(v[i])for i in sample])
  rows.append({'hypothesis':name,'per_point_losses':v,'sample_losses':[v[i]for i in sample],'population_risk':exact(pop),'empirical_risk':exact(train),'absolute_deviation':exact(abs(train-pop))})
 er=min(rows,key=lambda x:f(x['empirical_risk']['exact']));op=min(rows,key=lambda x:f(x['population_risk']['exact']))
 excess=f(er['population_risk']['exact'])-f(op['population_risk']['exact'])
 sup=max(f(x['absolute_deviation']['exact'])for x in rows)
 return {'points':[{'point':i,'probability':exact(w[i]),'sample_count':sample.count(i)}for i in range(n)],'hypotheses':rows,'erm':er['hypothesis'],'population_best':op['hypothesis'],'excess_risk':exact(excess),'sup_absolute_deviation':exact(sup),'twice_sup':exact(2*sup),'decomposition':{'erm_true_minus_empirical':exact(f(er['population_risk']['exact'])-f(er['empirical_risk']['exact'])),'empirical_erm_minus_empirical_best':exact(f(er['empirical_risk']['exact'])-f(op['empirical_risk']['exact'])),'best_empirical_minus_true':exact(f(op['empirical_risk']['exact'])-f(op['population_risk']['exact']))}}
def rad_table(vectors):
 m=len(vectors[0]);v=[[f(x)for x in row]for row in vectors];rows=[]
 for s in product([-1,1],repeat=m):
  ds=[dot(s,row)/m for row in v];ma=max(ds)
  rows.append({'signs':list(s),'inner_products':[exact(x)for x in ds],'supremum':exact(ma),'maximizing_vector_indices':[i for i,x in enumerate(ds)if x==ma]})
 r=avg([f(x['supremum']['exact'])for x in rows])
 out={'m':m,'vectors':vectors,'sign_rows':rows,'empirical_rademacher':exact(r)}
 if m==2:
  widths=[]
  for sign in [[1,1],[1,-1]]:
   raw=[dot(sign,row)for row in v];width=float(max(raw)-min(raw))/math.sqrt(2)
   widths.append({'unit_direction':[x/math.sqrt(2)for x in sign],'width':width,'paired_suprema_sum':float(max(raw)-min(raw))/2})
  out['projection_widths']=widths;out['rademacher_from_widths']=sum(x['width']for x in widths)/(4*math.sqrt(2))
 return out
def a06(c):
 fam={k:rad_table(v)for k,v in c['families'].items()}
 H=c['prediction_vectors'];labels=c['labels'];G=[[int(a!=b)for a,b in zip(h,labels)]for h in H]
 rh=rad_table(H);rg=rad_table(G)
 return {'families':fam,'prediction_class':rh,'loss_class':rg,'two_times_loss_rademacher':2*rg['empirical_rademacher']['value'],'prediction_rademacher':rh['empirical_rademacher']['value']}
def a07(c):
 rho=c['rho'];rows=[]
 for i,(s,y)in enumerate(zip(c['scores'],c['labels'])):
  rival=max(z for j,z in enumerate(s)if j!=y);margin=s[y]-rival;ramp=min(1,max(0,1-margin/rho));hinge=max(0,1-margin/rho)
  rows.append({'example':i,'scores':s,'true_label':y,'prediction':max(range(len(s)),key=lambda j:s[j]),'strongest_rival':rival,'margin':margin,'zero_one_loss':int(max(range(len(s)),key=lambda j:s[j])!=y),'ramp_margin_loss':ramp,'ordinary_hinge_loss':hinge})
 means={k:sum(r[k]for r in rows)/len(rows)for k in ['zero_one_loss','ramp_margin_loss','ordinary_hinge_loss']}
 confidence=math.sqrt(math.log(1/c['bound_delta'])/(2*c['bound_m']));complexity=2*c['class_count']**2/c['rho']*c['population_rademacher_bound']
 return {'examples':rows,'means':means,'bound_scenario':{'m':c['bound_m'],'delta':c['bound_delta'],'given_population_rademacher_upper_bound':c['population_rademacher_bound'],'given_empirical_margin_loss':means['ramp_margin_loss'],'coefficient_2k_squared_over_rho':2*c['class_count']**2/rho,'complexity_term':complexity,'confidence_term':confidence,'risk_upper_bound':means['ramp_margin_loss']+complexity+confidence}}
def a08(c):
 norms=[]
 for W in c['weights']:
  norms.append({'matrix':W,'frobenius_squared':sum(x*x for row in W for x in row),'frobenius':math.sqrt(sum(x*x for row in W for x in row)),'row_l1':[sum(abs(x)for x in row)for row in W],'transpose_mixed_1_infinity':max(sum(abs(x)for x in row)for row in W)})
 M2=math.prod(x['frobenius']for x in norms);M1=math.prod(x['transpose_mixed_1_infinity']for x in norms)
 base=c['base_inputs'];rep=c['repetitions'];m=len(base)*rep;d=len(norms);n=len(base[0]);B=max(math.sqrt(sum(x*x for x in row))for row in base)
 sumsq=sum(x*x for row in base for x in row)*rep;coord=[sum(row[j]**2 for row in base)*rep for j in range(n)];coef=math.sqrt(2*(d-1)*math.log(2))+1
 return {'layer_norms':norms,'M_2_2_product':M2,'M_1_infinity_product':M1,'m':m,'depth':d,'input_dimension':n,'B_sample':B,'sum_input_norm_squared':sumsq,'coordinate_square_sums':coord,'max_coordinate_square_sum':max(coord),'frobenius_depth_factor':coef,'frobenius_sample_bound':M2/m*coef*math.sqrt(sumsq),'frobenius_B_bound':B*M2*coef/math.sqrt(m),'mixed_sample_bound':M1/m*math.sqrt(2*(d*math.log(2)+math.log(n))*max(coord)),'mixed_B_bound':B*M1*math.sqrt(2*(d*math.log(2)+math.log(n)))/math.sqrt(m),'sample_size_curve':[{'m':mm,'frobenius_B_bound':B*M2*coef/math.sqrt(mm),'mixed_B_bound':B*M1*math.sqrt(2*(d*math.log(2)+math.log(n)))/math.sqrt(mm)}for mm in c['curve_m']],'fixed_norm_depth_curve':[{'d':dd,'M22_fixed':M2,'frobenius_B_bound':B*M2*(math.sqrt(2*(dd-1)*math.log(2))+1)/math.sqrt(m)}for dd in c['curve_depth']]}
def solve3(A,b):
 a=[[f(x)for x in row]+[f(v)]for row,v in zip(A,b)]
 for col in range(3):
  pivot=next((j for j in range(col,3)if a[j][col]),None)
  if pivot is None:return None
  a[col],a[pivot]=a[pivot],a[col];scale=a[col][col];a[col]=[x/scale for x in a[col]]
  for j in range(3):
   if j!=col:
    k=a[j][col];a[j]=[x-k*y for x,y in zip(a[j],a[col])]
 return [a[j][-1]for j in range(3)]
def labelings(points):
 rows=[]
 for labels in product([-1,1],repeat=len(points)):
  A=[[f(y)*f(x),f(y)*f(z),F(y)]for (x,z),y in zip(points,labels)];coef=None
  for subset in combinations(range(len(points)),3):
   v=solve3([A[i]for i in subset],[1]*3)
   if v is not None and all(dot(a,v)>=1 for a in A):coef=v;break
  rows.append({'labels':list(labels),'separable':coef is not None,'coefficients_w1_w2_b':None if coef is None else[exact(x)for x in coef],'scores':None if coef is None else[exact(dot([*point,1],coef))for point in points],'signed_margins':None if coef is None else[exact(dot(a,coef))for a in A]})
 return {'points':points,'labelings':rows,'realized_count':sum(x['separable']for x in rows),'all_labelings_count':2**len(points)}
def a09(c):return {'triangle':labelings(c['triangle']),'quadrilateral':labelings(c['quadrilateral'])}
def a10(c):
 d=c['vc_dimension'];rows=[]
 for m in c['sample_sizes']:
  sauer=sum(math.comb(m,i)for i in range(min(m,d)+1));coarse=(math.e*m/d)**d if m>=d>=1 else None
  plane=m*m-m+2;confidence=math.sqrt(math.log(1/c['delta'])/(2*m))
  rows.append({'m':m,'all_labelings':str(2**m),'threshold_growth':m+1,'interval_growth':m*(m+1)//2+1,'affine_plane_general_position_growth':plane,'vc_dimension':d,'sauer_sum':sauer,'coarse_sauer_bound':coarse,'growth_log_bound':math.log(sauer),'rademacher_from_sauer':math.sqrt(2*math.log(sauer)/m),'confidence_term':confidence,'gap_bound_from_sauer':math.sqrt(2*math.log(sauer)/m)+confidence,'plane_exact_growth_rademacher_bound':math.sqrt(2*math.log(plane)/m),'plane_exact_growth_gap_bound':math.sqrt(2*math.log(plane)/m)+confidence})
 return {'rows':rows}
FUNCS={f'A{i:02d}':fn for i,fn in enumerate([a01,a02,a03,a04,a05,a06,a07,a08,a09,a10],1)}
def compute(inputs):return {k:FUNCS[k](v)for k,v in inputs.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path(__file__).parent/'data/inputs-default.json');p.add_argument('--output',type=Path,default=Path(__file__).parent/'data/results-default.json');a=p.parse_args()
 inp=json.loads(a.inputs.read_text(encoding='utf-8'));out=compute(inp);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'output':str(a.output),'groups':list(out),'A03':out['A03'],'A06_Rad':{k:v['empirical_rademacher']for k,v in out['A06']['families'].items()},'A09_counts':[out['A09'][k]['realized_count']for k in ['triangle','quadrilateral']]}))
