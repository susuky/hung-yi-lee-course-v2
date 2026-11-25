"""Small complete numerical examples for the 2015 cuDNN lesson.
All examples use float64 and explicitly state cross-correlation/filter orientation.
Run: python cudnn_examples.py --out results.json
"""
from pathlib import Path
import argparse,json,math
import numpy as np

def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {str(k):serial(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [serial(x) for x in v]
    return v

def geometry(xshape,wshape,padding=(0,0),stride=(1,1),dilation=(1,1)):
    N,C,H,W=xshape;K,Cw,R,S=wshape
    if C!=Cw:raise ValueError("The filter's input channels must match X.")
    ph,pw=padding;u,v=stride;dh,dw=dilation
    P=(H+2*ph-dh*(R-1)-1)//u+1
    Q=(W+2*pw-dw*(S-1)-1)//v+1
    if min(P,Q)<=0:raise ValueError("Kernel does not fit the padded input.")
    return N,C,H,W,K,R,S,P,Q

def im2col(X,kernel,padding=(0,0),stride=(1,1),dilation=(1,1)):
    """Rows=(channel,r,s), columns=(batch,p,q)."""
    R,S=kernel;N,C,H,W=X.shape
    _,_,_,_,_,_,_,P,Q=geometry(X.shape,(1,C,R,S),padding,stride,dilation)
    ph,pw=padding;u,v=stride;dh,dw=dilation
    cols=np.zeros((C*R*S,N*P*Q),dtype=X.dtype)
    for n,p,q in np.ndindex(N,P,Q):
        j=(n*P+p)*Q+q
        for c,r,s in np.ndindex(C,R,S):
            h=p*u+r*dh-ph;w=q*v+s*dw-pw
            if 0<=h<H and 0<=w<W:cols[(c*R+r)*S+s,j]=X[n,c,h,w]
    return cols,(P,Q)

def col2im(cols,xshape,kernel,padding=(0,0),stride=(1,1),dilation=(1,1)):
    """Adjoint of im2col: add every overlapping patch contribution."""
    R,S=kernel;N,C,H,W=xshape
    _,_,_,_,_,_,_,P,Q=geometry(xshape,(1,C,R,S),padding,stride,dilation)
    ph,pw=padding;u,v=stride;dh,dw=dilation
    dx=np.zeros(xshape,dtype=cols.dtype)
    for n,p,q in np.ndindex(N,P,Q):
        j=(n*P+p)*Q+q
        for c,r,s in np.ndindex(C,R,S):
            h=p*u+r*dh-ph;w=q*v+s*dw-pw
            if 0<=h<H and 0<=w<W:dx[n,c,h,w]+=cols[(c*R+r)*S+s,j]
    return dx

def conv_direct(X,F,b=None,padding=(0,0),stride=(1,1),dilation=(1,1),mode="cross_correlation"):
    N,C,H,W,K,R,S,P,Q=geometry(X.shape,F.shape,padding,stride,dilation)
    Wt=F[:,:,::-1,::-1] if mode=="convolution" else F
    ph,pw=padding;u,v=stride;dh,dw=dilation
    Y=np.zeros((N,K,P,Q),dtype=np.result_type(X,F))
    for n,k,p,q in np.ndindex(N,K,P,Q):
        val=0. if b is None else float(b[k])
        for c,r,s in np.ndindex(C,R,S):
            h=p*u+r*dh-ph;w=q*v+s*dw-pw
            if 0<=h<H and 0<=w<W:val+=X[n,c,h,w]*Wt[k,c,r,s]
        Y[n,k,p,q]=val
    return Y

def conv_gemm(X,F,b=None,padding=(0,0),stride=(1,1),dilation=(1,1),mode="cross_correlation"):
    cols,(P,Q)=im2col(X,F.shape[-2:],padding,stride,dilation)
    Wt=F[:,:,::-1,::-1] if mode=="convolution" else F
    ym=Wt.reshape(F.shape[0],-1)@cols
    if b is not None:ym+=np.asarray(b)[:,None]
    return ym.reshape(F.shape[0],X.shape[0],P,Q).transpose(1,0,2,3)

def conv_backward(X,F,dY,padding=(0,0),stride=(1,1),dilation=(1,1)):
    cols,(P,Q)=im2col(X,F.shape[-2:],padding,stride,dilation)
    dy=dY.transpose(1,0,2,3).reshape(F.shape[0],-1)
    dF=(dy@cols.T).reshape(F.shape)
    dcols=F.reshape(F.shape[0],-1).T@dy
    dX=col2im(dcols,X.shape,F.shape[-2:],padding,stride,dilation)
    return dict(dX=dX,dF=dF,db=dy.sum(axis=1),dcols=dcols,dy_matrix=dy,columns=cols)

def pool2d(X,kernel=(2,2),stride=(1,1),mode="max"):
    N,C,H,W=X.shape;R,S=kernel;u,v=stride
    P=(H-R)//u+1;Q=(W-S)//v+1
    Y=np.empty((N,C,P,Q));arg=np.empty((N,C,P,Q,2),dtype=int)
    for n,c,p,q in np.ndindex(N,C,P,Q):
        patch=X[n,c,p*u:p*u+R,q*v:q*v+S]
        if mode=="max":
            a,b=np.unravel_index(np.argmax(patch),patch.shape);Y[n,c,p,q]=patch[a,b]
            arg[n,c,p,q]=p*u+a,q*v+b
        else:Y[n,c,p,q]=patch.mean();arg[n,c,p,q]=-1,-1
    return Y,arg

def pool_backward(dY,xshape,arg=None,kernel=(2,2),stride=(1,1),mode="max"):
    dx=np.zeros(xshape);R,S=kernel;u,v=stride
    for n,c,p,q in np.ndindex(*dY.shape):
        if mode=="max":
            h,w=arg[n,c,p,q];dx[n,c,h,w]+=dY[n,c,p,q]
        else:dx[n,c,p*u:p*u+R,q*v:q*v+S]+=dY[n,c,p,q]/(R*S)
    return dx

def softmax(z,axis=-1):
    e=np.exp(z-np.max(z,axis=axis,keepdims=True));return e/e.sum(axis=axis,keepdims=True)

def amdahl():
    rows=[]
    for p in [.8,.9]:
        for a in [1,2,4,10,100]:
            old=1000.;cpu=(1-p)*old;gpu=p*old/a;new=cpu+gpu
            rows.append(dict(accelerated_fraction=p,kernel_speedup=a,cpu_ms=cpu,kernel_ms=gpu,total_ms=new,speedup=old/new))
    return dict(baseline_ms=1000.,rows=rows,asymptotic_speedup=[5.,10.],
        copy_example=dict(p=.8,kernel_speedup=10,transfer_ms=50,total_ms=330,speedup=1000/330))

def gemv6x6():
    X=np.arange(1,37,dtype=float).reshape(1,1,6,6);F=np.arange(1,10,dtype=float).reshape(1,1,3,3)
    cols,(P,Q)=im2col(X,(3,3));Y=conv_direct(X,F);reverse=conv_direct(X,F,mode="convolution")
    rows=[]
    for p,q in np.ndindex(P,Q):
        patch=cols[:,p*Q+q];products=patch*F.ravel()
        rows.append(dict(output_index=[p,q],input_indices=patch.astype(int),patch=patch,filter=F.ravel(),products=products,sum=products.sum(),convolution=reverse[0,0,p,q]))
    return dict(X=X,F=F,columns=cols,patch_rows=cols.T,Y=Y,true_convolution=reverse,steps=rows,
        column_bytes_float32=cols.size*4,input_bytes_float32=X.size*4)

def multichannel():
    X=np.stack([np.arange(9).reshape(3,3)+10*c for c in range(3)])[None].astype(float)
    F=np.array([[[[1,0],[0,-1]],[[.5,1],[-.5,0]],[[0,1],[1,0]]],
                [[[0,1],[1,0]],[[-1,0],[0,1]],[[1,1],[1,1]]]],dtype=float)
    cols,_=im2col(X,(2,2));Y=conv_direct(X,F)
    components=np.stack([conv_direct(X[:,c:c+1],F[:,c:c+1])[0] for c in range(3)])
    idx,_=im2col(np.arange(9).reshape(1,1,3,3),(2,2))
    return dict(X=X,F=F,filter_matrix=F.reshape(2,12),columns=cols,Y=Y,
        output_matrix=Y[0].reshape(2,4),channel_contributions=components,
        correct_index_block=idx.astype(int),correct_patch_columns=idx.T.astype(int),
        lecture_typo_coordinates_1based=[[2,3],[3,1],[4,1]],lecture_wrong_labels=[3,2,3],correct_labels=[4,3,4],
        true_convolution=conv_direct(X,F,mode="convolution"),
        true_convolution_columns=cols.reshape(3,4,4)[:,::-1,:].reshape(12,4))

def padding_stride():
    X=np.arange(1,21,dtype=float).reshape(1,1,4,5);F=np.array([[1,-1],[2,0],[0,1]],dtype=float).reshape(1,1,3,2)
    pad=(1,0);stride=(2,2);cols,(P,Q)=im2col(X,(3,2),pad,stride)
    coords=[]
    for p,q in np.ndindex(P,Q):
        coords.append(dict(output=[p,q],top_left_original=[p*2-1,q*2],
            coordinates=[[p*2+r-1,q*2+s] for r,s in np.ndindex(3,2)],values=cols[:,p*Q+q]))
    return dict(X=X,F=F,padding=pad,stride=stride,output_shape=[P,Q],Y=conv_direct(X,F,padding=pad,stride=stride),columns=cols,patches=coords,
        same_width_examples=[dict(H=6,R=3,pad_before=1,pad_after=1,output=6),
            dict(H=6,R=4,pad_before=2,pad_after=2,output=7),
            dict(H=6,R=4,pad_before=1,pad_after=2,output=6)])

def batch_columns():
    X=np.arange(18,dtype=float).reshape(2,1,3,3)
    F=np.array([[[[1,0],[0,1]]],[[[0,1],[1,0]]]],dtype=float)
    cols,(P,Q)=im2col(X,(2,2));Y=conv_gemm(X,F)
    return dict(X=X,F=F,columns=cols,Y=Y,output_matrix=Y.transpose(1,0,2,3).reshape(2,8),
        column_indices=[dict(column=(n*P+p)*Q+q,n=n,p=p,q=q) for n,p,q in np.ndindex(2,P,Q)])

def backward():
    X=(np.arange(18)/10-.5).reshape(1,2,3,3)
    F=np.array([.2,-.3,.4,.1,-.2,.5,.3,-.4,.1,.6,-.5,.2,.4,-.1,.2,.3]).reshape(2,2,2,2)
    b=np.array([.05,-.1]);target=np.array([.1,-.2,.3,.4,-.1,.2,-.3,.5]).reshape(1,2,2,2)
    Y=conv_direct(X,F,b);dy=Y-target;g=conv_backward(X,F,dy);lr=.01
    Fnew=F-lr*g['dF'];bnew=b-lr*g['db'];new=conv_direct(X,Fnew,bnew)
    center=[]
    for k,p,q in np.ndindex(2,2,2):
        r=1-p;s=1-q
        center.append(dict(k=k,p=p,q=q,r=r,s=s,dy=dy[0,k,p,q],weight=F[k,0,r,s],product=dy[0,k,p,q]*F[k,0,r,s]))
    table=[]
    for name,value,grad in [('F',F,g['dF']),('b',b,g['db']),('X',X,g['dX'])]:
        for ix in np.ndindex(value.shape):table.append(dict(variable=name,index=list(ix),value=value[ix],gradient=grad[ix],updated_value=None if name=='X' else value[ix]-lr*grad[ix]))
    return dict(X=X,F=F,b=b,target=target,Y=Y,loss=.5*np.sum(dy**2),dY=dy,**g,
        input_center_contributions=center,gradient_table=table,learning_rate=lr,F_after=Fnew,b_after=bnew,Y_after=new,loss_after=.5*np.sum((new-target)**2))

def layouts():
    X=np.arange(24,dtype=float).reshape(1,2,3,4)
    physical=X.transpose(0,2,3,1).copy();logical=physical.transpose(0,3,1,2)
    rows=[]
    for n,c,h,w in np.ndindex(X.shape):
        rows.append(dict(index=[n,c,h,w],value=X[n,c,h,w],offset_nchw=n*24+c*12+h*4+w,offset_nhwc=n*24+h*8+w*2+c))
    crop=X[:,:,1:,1:3]
    return dict(shape=X.shape,nchw_flat=X.ravel(),nhwc_flat=physical.ravel(),nchw_strides=[s//X.itemsize for s in X.strides],
        channels_last_logical_strides=[s//X.itemsize for s in logical.strides],coordinates=rows,
        selected_index=[0,1,1,2],selected_value=18,selected_offsets=[18,13],
        crop=crop,crop_shape=crop.shape,crop_base_offset=5,crop_strides=[s//X.itemsize for s in crop.strides],
        crop_coordinate=[0,1,1,1],crop_storage_offset=22,crop_value=crop[0,1,1,1])

def workspace():
    shapes=[(1,1,6,6,1,3,3,0,1),(1,3,3,3,2,2,2,0,1),(32,64,56,56,64,3,3,1,1)]
    rows=[]
    for N,C,H,W,K,R,S,p,u in shapes:
        P=(H+2*p-R)//u+1;Q=(W+2*p-S)//u+1
        inp=N*C*H*W*4;fil=K*C*R*S*4;out=N*K*P*Q*4;col=N*C*R*S*P*Q*4
        rows.append(dict(N=N,C=C,H=H,W=W,K=K,R=R,S=S,padding=p,stride=u,P=P,Q=Q,
            input_bytes=inp,filter_bytes=fil,output_bytes=out,columns_bytes=col,
            columns_to_input=col/inp,base_bytes=inp+fil+out,total_with_columns=inp+fil+out+col,
            scalar_products=N*K*P*Q*C*R*S,flops_mul_add=2*N*K*P*Q*C*R*S))
    big=rows[-1];D=big['C']*big['R']*big['S']
    tiles=[dict(columns=L,patch_buffer_bytes=4*D*min(L,big['N']*big['P']*big['Q']),matrix_products=math.ceil(big['N']*big['P']*big['Q']/L)) for L in [16,64,128,512,3136,100352]]
    budget=64*1024**2;per_io=(big['input_bytes']+big['output_bytes'])//big['N'];per_col=big['columns_bytes']//big['N']
    return dict(dtype="float32",shapes=rows,tiles=tiles,budget_bytes=budget,
        batch_capacity_base_only=(budget-big['filter_bytes'])//per_io,
        batch_capacity_full_columns=(budget-big['filter_bytes'])//(per_io+per_col),
        capacity_scope="Forward input+filter+output, plus explicit patch matrix when selected.")

def pooling():
    X=np.array([[1,3,2,5],[4,6,0,7],[2,9,8,1],[3,0,4,2]],dtype=float).reshape(1,1,4,4)
    mx,arg=pool2d(X);avg,_=pool2d(X,mode="average");dy=np.arange(1,10,dtype=float).reshape(1,1,3,3)/10
    return dict(X=X,max=mx,average=avg,max_coordinates=arg,dY=dy,
        max_dX=pool_backward(dy,X.shape,arg),average_dX=pool_backward(dy,X.shape,mode="average"),
        border=dict(X=[[-1.,-2.],[-3.,-4.]],kernel=[3,3],padding=[1,1],stride=[1,1],
            include_padding=np.full((2,2),-10/9),exclude_padding=np.full((2,2),-2.5),
            max_ignore_padding=np.full((2,2),-1.),max_if_literal_zero=np.zeros((2,2))))

def activations():
    x=np.array([-2.,-.5,0.,.5,2.]);sig=1/(1+np.exp(-x));t=np.tanh(x)
    return dict(x=x,sigmoid=sig,sigmoid_derivative=sig*(1-sig),tanh=t,tanh_derivative=1-t*t,
        relu=np.maximum(x,0),relu_code_derivative=(x>0).astype(float),relu_at_zero="This example chooses subgradient 0.")

def softmax_example():
    z=np.array([1000.,1001.,999.]);p=softmax(z);target=1;grad=p.copy();grad[target]-=1
    t=np.array([[[[1.,2.]],[[3.,0.]]]])
    return dict(logits=z,shifted=z-z.max(),exp_shifted=np.exp(z-z.max()),probabilities=p,
        target=target,loss=-math.log(p[target]),gradient=grad,jacobian=np.diag(p)-np.outer(p,p),
        spatial_logits=t,channel_softmax=softmax(t,axis=1),instance_softmax=softmax(t.reshape(1,-1),axis=1).reshape(t.shape))

def scaling():
    fresh=np.array([[2.,-1.],[.5,3.]]);old=np.array([[1.,2.],[3.,4.]])
    return dict(fresh=fresh,old=old,alpha=.5,beta=2.,result=.5*fresh+2*old,
        overwrite=fresh,accumulate=fresh+old,zero_beta=.5*fresh)

def convolution3d():
    X=np.arange(1,28,dtype=float).reshape(1,1,3,3,3);F=np.arange(1,9,dtype=float).reshape(1,1,2,2,2)
    Y=np.zeros((1,1,2,2,2));rows=[]
    for d,h,w in np.ndindex(2,2,2):
        patch=X[0,0,d:d+2,h:h+2,w:w+2];products=patch*F[0,0];Y[0,0,d,h,w]=products.sum()
        rows.append(dict(output=[d,h,w],patch=patch,products=products,value=products.sum()))
    return dict(X=X,F=F,Y=Y,steps=rows,scalar_products=64,flops_mul_add=128)

def historical():
    cpu=2.5
    rates=[dict(configuration=n,million_images_per_day=v,images_per_second=v*1e6/86400,speedup_vs_cpu=v/cpu) for n,v in
        [('16-core CPU',2.5),('GTX Titan',18),('Titan Black + cuDNN v1',23),('Titan X + cuDNN v2',43)]]
    old=[156270,109310,21600,2926,290106];new=[120651,75330,14529,2920,213431]
    names=['Backward','Forward','Testing','Update','Overall']
    ratios=[dict(stage=n,original_table_old=a,original_table_new=b,speedup=a/b,time_reduction=1-b/a) for n,a,b in zip(names,old,new)]
    return dict(lecture_chart=rates,lecture_gpu_and_library_changed_ratio=43/23,paper_caffe_table=ratios,
        image_error_rates=[dict(year=2010+i,error_percent=v) for i,v in enumerate([28,26,16,12,7])],
        gpu_entries=[dict(year=2012+i,count=v) for i,v in enumerate([4,60,110])])

def tiny_cnn_parameters():
    return dict(
        X=np.array([.2,-.1,.7,.3,.5,.8,-.4,.6,-.2,.4,.9,-.3,.7,.1,-.5,.2]).reshape(1,1,4,4),
        F=np.array([.3,-.2,.1,.4,-.1,.2,.5,-.3]).reshape(2,1,2,2),
        b=np.array([.05,.1]),A=(np.arange(16).reshape(2,8)/20-.3),d=np.array([-.05,.08]))

def tiny_cnn_value_grad(params=None):
    p=tiny_cnn_parameters() if params is None else params
    X,F,b,A,d=[p[k] for k in ['X','F','b','A','d']]
    z=conv_direct(X,F,b);a=np.maximum(z,0);pooled,arg=pool2d(a);flat=pooled.ravel()
    logits=A@flat+d;prob=softmax(logits);loss=-np.log(prob[1]);dl=prob.copy();dl[1]-=1
    gA=np.outer(dl,flat);gd=dl;dp=(A.T@dl).reshape(pooled.shape)
    da=pool_backward(dp,a.shape,arg);dz=da*(z>0);cg=conv_backward(X,F,dz)
    grads=dict(F=cg['dF'],b=cg['db'],A=gA,d=gd,X=cg['dX'])
    return dict(**p,conv=z,relu=a,pool=pooled,max_coordinates=arg,flat=flat,logits=logits,probabilities=prob,loss=loss,
        d_logits=dl,d_pool=dp,d_relu=da,d_conv=dz,gradients=grads)

def tiny_cnn():
    p=tiny_cnn_parameters();out=tiny_cnn_value_grad(p);lr=.05
    new={k:(v if k=='X' else v-lr*out['gradients'][k]) for k,v in p.items()}
    table=[]
    for name in ['F','b','A','d']:
        for ix in np.ndindex(p[name].shape):
            table.append(dict(parameter=name,index=list(ix),before=p[name][ix],gradient=out['gradients'][name][ix],after=new[name][ix]))
    out.update(learning_rate=lr,parameter_updates=table,loss_after=tiny_cnn_value_grad(new)['loss'])
    return out

def group_connections():
    X=np.arange(36,dtype=float).reshape(1,4,3,3)/10
    compact=np.array([[1,2],[-1,1],[3,-1],[.5,.25]],dtype=float).reshape(4,2,1,1)
    full=np.zeros((4,4,1,1))
    full[:2,:2]=compact[:2];full[2:,2:]=compact[2:]
    return dict(X=X,groups=2,compact_weights=compact,full_block_diagonal_weights=full,
        Y=conv_direct(X,full),connected_input_channels=[[0,1],[0,1],[2,3],[2,3]])

def implicit_indices():
    X=np.arange(80,dtype=float).reshape(2,2,4,5);R,S=3,2;pad=(1,0);stride=(2,1)
    cols,(P,Q)=im2col(X,(R,S),pad,stride);rows=[]
    for a,j in np.ndindex(cols.shape):
        c,r,s=a//(R*S),(a//S)%R,a%S
        n,p,q=j//(P*Q),(j//Q)%P,j%Q
        h=p*2+r-1;w=q+s;valid=0<=h<4 and 0<=w<5
        rows.append(dict(row=a,column=j,c=c,r=r,s=s,n=n,p=p,q=q,h=h,w=w,valid=valid,value=cols[a,j]))
    return dict(X=X,kernel=[R,S],padding=pad,stride=stride,output_shape=[P,Q],columns=cols,mapping=rows,
        selected_rows=[x for x in rows if x['row'] in [0,1,6,11] and x['column'] in [0,3,8,15]])

EXAMPLES=dict(amdahl=amdahl,gemv6x6=gemv6x6,multichannel=multichannel,padding_stride=padding_stride,
    batch_columns=batch_columns,backward=backward,layouts=layouts,workspace=workspace,pooling=pooling,
    activations=activations,softmax=softmax_example,scaling=scaling,convolution3d=convolution3d,
    historical=historical,tiny_cnn=tiny_cnn,group_connections=group_connections,implicit_indices=implicit_indices)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path(__file__).with_name('results.json'));args=parser.parse_args()
    result=dict(dtype='float64 unless an explicit memory-size calculation says float32',examples={k:serial(f()) for k,f in EXAMPLES.items()})
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(groups=len(result['examples']),path=str(args.out),gemv_first=result['examples']['gemv6x6']['Y'][0][0][0][0],
        backward_loss=result['examples']['backward']['loss'],backward_loss_after=result['examples']['backward']['loss_after'],
        cnn_loss=result['examples']['tiny_cnn']['loss'],cnn_loss_after=result['examples']['tiny_cnn']['loss_after'])),flush=True)
