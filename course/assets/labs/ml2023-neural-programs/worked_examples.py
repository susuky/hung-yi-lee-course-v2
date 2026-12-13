from pathlib import Path
import json, itertools, sqlite3, io, contextlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcdefaults()
plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'figure.facecolor':'white','axes.facecolor':'white'})
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
HERE.mkdir(parents=True,exist_ok=True)
R={}

# 1. Same identity target, distinct model structures.
torch.manual_seed(2023); np.random.seed(2023); torch.set_num_threads(1)
x=torch.linspace(-1,1,401).reshape(-1,1)
net=nn.Sequential(nn.Linear(1,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
opt=torch.optim.Adam(net.parameters(),lr=0.005)
history=[]
for step in range(2500):
 opt.zero_grad(); loss=((net(x)-x)**2).mean(); loss.backward(); opt.step()
 if step%250==0 or step==2499:history.append({'step':step+1,'mse_original_units':float(loss)*100})
c=np.linspace(-40,40,1601)
with torch.no_grad():pred=net(torch.tensor(c/10,dtype=torch.float32).reshape(-1,1)).numpy().ravel()*10
train=(c>=-10)&(c<=10); extra=~train
linear=np.polyfit(x.numpy().ravel()*10,x.numpy().ravel()*10,1)
R['identity']={'seed':2023,'steps':2500,'architecture':'1-32(Tanh)-32(Tanh)-1; input/output scaled by 10','train_interval':[-10,10],'evaluation_interval':[-40,40],'train_mse':float(np.mean((pred[train]-c[train])**2)),'outside_mse':float(np.mean((pred[extra]-c[extra])**2)),'linear_coefficients':linear.tolist(),'linear_mse':float(np.mean((np.polyval(linear,c)-c)**2)),'at_values':[{'input':float(c[i]),'mlp':float(pred[i]),'identity':float(c[i])}for i in [0,400,600,800,1000,1200,1600]],'history':history}
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
axes[0].plot(c,c,'--',label='Identity / fitted linear');axes[0].plot(c,pred,label='Trained tanh MLP')
axes[0].axvspan(-10,10,color='#8ecae6',alpha=.25,label='Training interval')
axes[0].set(xlabel='Input c',ylabel='Output',title='Learned function');axes[0].legend()
axes[1].plot(c,(pred-c)**2);axes[1].axvspan(-10,10,color='#8ecae6',alpha=.25)
axes[1].set(xlabel='Input c',ylabel='Squared error',title='Where the error appears')
fig.savefig(HERE/'01-identity.png',dpi=170,bbox_inches='tight');plt.close(fig)

# 2. Addition with a local state: current carry.
def add_digits(a,b):
 ar=list(map(int,str(a)[::-1]));br=list(map(int,str(b)[::-1]));carry=0;out=[];trace=[]
 for i in range(max(len(ar),len(br))):
  da=ar[i]if i<len(ar)else 0;db=br[i]if i<len(br)else 0
  total=da+db+carry;newcarry=total//10;digit=total%10
  trace.append({'place':10**i,'a':da,'b':db,'carry_in':carry,'total':total,'digit':digit,'carry_out':newcarry})
  out.append(str(digit));carry=newcarry
 if carry:out.append(str(carry))
 return {'a':str(a),'b':str(b),'sum':''.join(out[::-1]),'trace':trace}
R['addition']=[add_digits(a,b)for a,b in [(128,512),(128123,512789),(345,512),(96,125)]]

# 3. Small executable string language, 1-based inclusive substring.
def substring(s,start,end):return s[start-1:end]
def month_program(s):return substring(s,1,3).lower()
month_inputs=['January','February','March','April','May']
R['months']=[{'input':s,'after_SubStr_1_3':substring(s,1,3),'output':month_program(s),'role':'observed'if i<3 else 'assessment'}for i,s in enumerate(month_inputs)]
R['email']={'input':'Emily Jacobnette','parts':['Emily','.','J','@'],'output':'Emily.J@'}

# 4. Search order example using an explicitly supplied priority.
OPS={
 'MAP(+1)':lambda a:[z+1 for z in a],
 'FILTER(>0)':lambda a:[z for z in a if z>0],
 'MAP(*2)':lambda a:[z*2 for z in a],
 'FILTER(even)':lambda a:[z for z in a if z%2==0],
 'REVERSE':lambda a:list(reversed(a)),
 'SORT':lambda a:sorted(a),
 'MAP(-1)':lambda a:[-z for z in a],
 'MAP(*4)':lambda a:[z*4 for z in a],
 'FILTER(<0)':lambda a:[z for z in a if z<0],
}
a=[-17,-3,4,11,0,-5,-9,13,6,6,-8,11]
target=['FILTER(<0)','MAP(*4)','SORT','REVERSE']
def execute(prog,x):
 value=list(x)
 for op in prog:value=OPS[op](value)
 return value
v=a;steps=[{'step':'input','value':v}]
for op in target:
 v=OPS[op](v);steps.append({'step':op,'value':v})
observed=[(a,execute(target,a)),([2,-2,-7,0,-1,5],[-4,-8,-28])]
def search(order):
 examined=0
 for prog in itertools.product(order,repeat=4):
  examined+=1
  if all(execute(prog,x)==y for x,y in observed):
   held=[-3,2,-2,1,-3]
   return {'examined':examined,'program':list(prog),'heldout_input':held,'heldout_output':execute(prog,held)}
base=list(OPS);prior=target+[k for k in base if k not in target]
R['deepcoder']={'original_trace':steps,'observed':[{'input':x,'output':y}for x,y in observed],'neutral_order':base,'supplied_priority':prior,'neutral':search(base),'prioritized':search(prior),'priority_source':'Manually supplied teaching example; no learned predictor is fitted here.'}
fig,ax=plt.subplots(figsize=(7,3),layout='constrained')
counts=[R['deepcoder'][k]['examined']for k in ['neutral','prioritized']]
bars=ax.barh(['Fixed neutral order','Supplied priority'],counts,color=['#b6c3d2','#287b9b'])
for bar,n in zip(bars,counts):ax.text(n+20,bar.get_y()+bar.get_height()/2,str(n),va='center')
ax.set(xlabel='Length-4 candidates examined',title='Same DSL, different search order',xlim=(0,max(counts)*1.18))
fig.savefig(HERE/'02-search-order.png',dpi=170,bbox_inches='tight');plt.close(fig)

# 5. Karel-style execution: equal on one initial state, different on another.
def karel(mode,initial_markers=None):
 pos=(1,1);direction=0;deltas=[(0,1),(-1,0),(0,-1),(1,0)]
 marks=dict(initial_markers or {});trace=[{'event':'start','position':list(pos),'direction':direction,'markers':sorted([[*k,v]for k,v in marks.items()])}]
 n=0
 while (n<4 if mode=='repeat4' else marks.get(pos,0)==0):
  marks[pos]=marks.get(pos,0)+1
  dx,dy=deltas[direction];pos=(pos[0]+dx,pos[1]+dy);direction=(direction+1)%4;n+=1
  trace.append({'event':'put; move; turnLeft','iteration':n,'position':list(pos),'direction':direction,'markers':sorted([[*k,v]for k,v in marks.items()])})
 return {'iterations':n,'position':list(pos),'direction':direction,'markers':sorted([[*k,v]for k,v in marks.items()]),'trace':trace}
R['karel']={'empty_repeat':karel('repeat4'),'empty_while':karel('while'),'marked_repeat':karel('repeat4',{(1,1):1}),'marked_while':karel('while',{(1,1):1})}
fig,axs=plt.subplots(1,3,figsize=(10,3.5),layout='constrained')
for ax,key,title in zip(axs,['empty_repeat','marked_repeat','marked_while'],['Empty start\nBoth programs','Marked start\nRepeat 4','Marked start\nWhile no marker']):
 r=R['karel'][key]
 for xx,yy,n in r['markers']:
  ax.scatter(xx,yy,s=800,color='#90caf9');ax.text(xx,yy,str(n),ha='center',va='center')
 ax.plot(1,1,marker='^',color='#b12a3b',markersize=10)
 ax.set(xlim=(-.6,1.6),ylim=(.4,2.6),xticks=[0,1],yticks=[1,2],title=title)
 ax.grid();ax.set_aspect('equal')
fig.savefig(HERE/'03-karel-aliasing.png',dpi=170,bbox_inches='tight');plt.close(fig)

# 6. Two SQL serializations with the same conjunction.
db=sqlite3.connect(':memory:')
db.execute('CREATE TABLE people (name TEXT, age INTEGER, gender TEXT)')
db.executemany('INSERT INTO people VALUES (?,?,?)',[('Alex',22,'male'),('Ben',17,'male'),('Casey',29,'female'),('Dev',35,'male')])
q1="SELECT name FROM people WHERE age > 18 AND gender = 'male' ORDER BY name"
q2="SELECT name FROM people WHERE gender = 'male' AND age > 18 ORDER BY name"
R['sql']={'table':[{'name':r[0],'age':r[1],'gender':r[2]}for r in db.execute('SELECT * FROM people')],'query1':q1,'query2':q2,'result1':[r[0]for r in db.execute(q1)],'result2':[r[0]for r in db.execute(q2)]};db.close()

# 7. Backspace: compare from the right, consume a deletion pair on a mismatch.
def can_type(s,t):
 i=len(s)-1;j=len(t)-1;trace=[]
 while i>=0 and j>=0:
  if s[i]==t[j]:
   trace.append({'i':i,'j':j,'s':s[i],'t':t[j],'action':'keep match; i-=1, j-=1'});i-=1;j-=1
  else:
   trace.append({'i':i,'j':j,'s':s[i],'t':t[j],'action':'discard two source positions; i-=2'});i-=2
 return {'s':s,'t':t,'answer':'YES'if j<0 else 'NO','trace':trace,'remaining_target_index':j}
R['backspace']=[can_type(s,t)for s,t in [('ababa','ba'),('ababa','bb'),('aaa','aaaa'),('aababa','ababa')]]
# Enumerate every legal key choice for these four short examples to compare reachability.
def reachable(s):
 states={''}
 for ch in s:states={new for old in states for new in (old+ch,old[:-1])}
 return states
for item in R['backspace']:
 item['enumerated_reachability']='YES'if item['t']in reachable(item['s'])else 'NO'
 item['agreement']=item['answer']==item['enumerated_reachability']

# 8. AST operations in the original SAPS examples.
nums=[8,3,1,6,4,10,2,9]
first=nums[:len(nums)//2];second=nums[len(nums)//2:]
R['ast']={'array':nums,'first_half':first,'sorted_first_half':sorted(first),'upper_middle_index':len(first)//2,'original_dsl_upper_middle':sorted(first)[len(first)//2],'statistical_median_even':float(np.median(first)),'second_half':second,'second_half_sum':sum(second),'second_half_count':len(second),'second_half_mean':sum(second)/len(second),'note':'Original displayed deref(sort(slice(...)), floor(len/2)) chooses the upper middle for even count; the lecture calls it median.'}

# 9. Execute the exact triangular sphere loops shown on guest slide 87.
spheres=[{'i':i,'j':j,'position':[1+i,1+j,0],'color_id':6-j}for i in range(3)for j in range(3-i)]
cylinders=[{'position':[3,3,i],'color_id':7}for i in range(4)]+[{'position':[4,2,0],'color_id':3}]
R['scene']={'sphere_count':len(spheres),'sphere_objects':spheres,'cylinder_count':len(cylinders),'cylinder_objects':cylinders}
fig,ax=plt.subplots(figsize=(5,4),layout='constrained')
colors={4:'#b8b8b8',5:'#4d9b49',6:'#8848a3'}
for obj in spheres:
 xx,yy,_=obj['position'];ax.scatter(xx,yy,s=650,color=colors[obj['color_id']],edgecolor='black')
 ax.text(xx,yy,str(obj['color_id']),ha='center',va='center',color='white' if obj['color_id']!=4 else 'black')
ax.set(xlim=(.4,3.6),ylim=(.4,3.6),xticks=[1,2,3],yticks=[1,2,3],xlabel='x = 1+i',ylabel='y = 1+j',title='Slide 87: 3 + 2 + 1 spheres')
ax.set_aspect('equal');ax.grid()
fig.savefig(HERE/'04-scene-loops.png',dpi=170,bbox_inches='tight');plt.close(fig)

(HERE/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2),encoding='utf-8')
with (HERE/'identity-mlp.pt').open('wb') as f:torch.save(net.state_dict(),f)
np.savez(HERE/'identity-predictions.npz',input=c,prediction=pred,training_interval=np.array([-10,10]))
print(json.dumps({'identity':{k:v for k,v in R['identity'].items()if k not in ('history','at_values')},'deepcoder':{k:R['deepcoder'][k]for k in ('neutral','prioritized')},'backspace':[{'input':[r['s'],r['t']],'answer':r['answer'],'agreement':r['agreement']}for r in R['backspace']],'sql':R['sql'],'ast':R['ast']},ensure_ascii=False,indent=2))
