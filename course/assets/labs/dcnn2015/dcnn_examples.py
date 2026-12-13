"""Complete numeric worked examples accompanying both DCNN2015 lessons."""
from __future__ import annotations
from pathlib import Path
import json,itertools,math
import numpy as np
from vision_core import *
HERE=Path(__file__).resolve().parent
EXAMPLES={};CHECKS=[]

def check(name,actual,expected,atol=2e-8,rtol=2e-7):
    a=np.asarray(actual);b=np.asarray(expected)
    delta=np.abs(a-b)
    row={'name':name,'values':int(a.size),'max_abs':float(delta.max(initial=0)),
         'max_scaled':float((delta/(1+np.abs(b))).max(initial=0)),
         'passed':bool(np.allclose(a,b,atol=atol,rtol=rtol))}
    CHECKS.append(row)
    if not row['passed']:raise AssertionError(row)
    return row

def add(name,**values):EXAMPLES[name]=values

def architecture_rows(spec,input_side=227,input_channels=3):
    rows=[];side=input_side;c=input_channels;rf=1;jump=1
    for name,kind,k,out,stride,pad,groups in spec:
        if kind=='conv':
            output=(side+2*pad-k)//stride+1
            weights=out*(c//groups)*k*k;bias=out;mac=output*output*weights
            rf+=(k-1)*jump;jump*=stride
            rows.append(dict(layer=name,kind=kind,input=[c,side,side],output=[out,output,output],
                kernel=k,stride=stride,padding=pad,groups=groups,weights=weights,bias=bias,
                parameters=weights+bias,macs=mac,receptive_field=rf,jump=jump))
            c=out;side=output
        elif kind=='pool':
            output=(side+2*pad-k)//stride+1;rf+=(k-1)*jump;jump*=stride
            rows.append(dict(layer=name,kind=kind,input=[c,side,side],output=[c,output,output],
                kernel=k,stride=stride,padding=pad,weights=0,bias=0,parameters=0,macs=0,
                receptive_field=rf,jump=jump));side=output
        else:
            inputs=c*side*side;weights=inputs*out
            rows.append(dict(layer=name,kind=kind,input=inputs,output=out,weights=weights,
                bias=out,parameters=weights+out,macs=weights))
            c=out;side=1
    params=sum(r['parameters']for r in rows);macs=sum(r['macs']for r in rows)
    return {'layers':rows,'parameters':params,'macs':macs,'two_flops_per_mac':2*macs,
        'weight_bytes_fp32':4*params,'weight_MB':4*params/1e6,'weight_MiB':4*params/2**20}

def feature_examples():
    yy,xx,cc=np.mgrid[:10,:10,:3]
    image=((31*yy+17*xx+5*yy*xx+47*cc)%256).astype(float)
    moments=[];grids=[]
    for i in range(5):
        for j in range(5):
            vals=[]
            for ch in range(3):
                p=image[2*i:2*i+2,2*j:2*j+2,ch]
                mu=p.mean();sd=p.std();m3=np.cbrt(np.mean((p-mu)**3))
                moments.extend([mu,sd,m3]);vals.append([mu,sd,m3])
            grids.append({'row':i,'column':j,'moments_per_channel':vals})
    a=np.array([[0,0,1,1],[0,0,1,1],[2,2,3,3],[2,2,3,3]])
    b=a[:,[0,2,1,3]]
    add('color-moments',rgb=image,grid_moments=grids,descriptor=np.asarray(moments),
        dimension=len(moments),third_moment_convention='cuberoot(mean((x-mean)**3)), population moments',
        histogram_image_a=a,histogram_image_b=b,histogram_a=np.bincount(a.ravel(),minlength=4),
        histogram_b=np.bincount(b.ravel(),minlength=4))
    check('identical_histogram',np.bincount(a.ravel()),np.bincount(b.ravel()),0,0)
    x=np.array([[1,2,0,0],[0,1,3,0],[0,0,2,1],[1,0,0,0]],dtype=float)
    shift=(1,2);translated=np.roll(x,shift,axis=(0,1))
    f=np.fft.fft2(x);ft=np.fft.fft2(translated)
    u,v=np.mgrid[:4,:4];phase=np.exp(-2j*np.pi*(u*shift[0]/4+v*shift[1]/4))
    check('fourier_shift',ft,f*phase);check('fourier_inverse',np.fft.ifft2(f).real,x)
    add('fourier-phase',image=x,translated=translated,shift=shift,real=f.real,imag=f.imag,
        magnitude=abs(f),translated_real=ft.real,translated_imag=ft.imag,
        phase_factor_real=phase.real,phase_factor_imag=phase.imag,
        reconstructed=np.fft.ifft2(f).real,spatial_energy=float((x*x).sum()),
        frequency_energy=float((abs(f)**2).sum()/x.size))
    yy,xx=np.mgrid[:8,:8];texture=(xx%3==0).astype(float)+.25*(yy>=4)
    feature,bank=gabor_features(texture)
    add('gabor-bank',image=texture,feature=feature,dimension=len(feature),bank=bank,
        boundary='reflect, radius3, each complex kernel joint L2 norm1',population_std=True)
    image=np.array([[0,0,0,1,1,1,1],[0,0,1,1,1,1,1],[0,1,1,1,1,0,0],
        [0,1,1,1,0,0,0],[0,1,1,0,0,0,0]],dtype=float)
    gx,gy,mag,angle=sobel(image);mask=mag>2
    feature,raw,cells=phog(mag,angle,8,2,mask)
    angles=np.deg2rad([0,22.5,45,359]);magnitudes=np.array([1,2,3,4.])
    add('phog-pyramid',image=image,gx=gx,gy=gy,magnitude=mag,angle_radians=angle,
        supplied_edge_mask=mask,edge_mask_rule='magnitude>2 for this transparent finite example',
        feature=feature,raw=raw,cells=cells,dimension=len(feature),
        toy_angles_degrees=[0,22.5,45,359],toy_magnitudes=magnitudes,
        toy_histogram=soft_orientation_hist(magnitudes,angles),
        unsigned_histogram=soft_orientation_hist(magnitudes,angles,8,np.pi))
    check('phog_L1',feature.sum(),1.)
    yy,xx=np.mgrid[:7,:7]
    image=np.exp(-((xx-3.1)**2+(yy-2.8)**2)/(2*1.3**2))
    sigmas=1.6*2**(np.arange(6)/3)
    gaussians=np.stack([blur(image,s)for s in sigmas]);dog=np.diff(gaussians,axis=0)
    add('gaussian-dog',image=image,intervals_per_octave=3,k=2**(1/3),
        sigmas=sigmas,gaussians=gaussians,dog=dog,next_octave=gaussians[3,::2,::2],
        convention='Each finite Gaussian blurs the same original image with reflect boundary; next octave samples level3.')
    offset=np.array([.2,-.3,.1]);hessian=-np.diag([.08,.12,.18])
    def quadratic(v):return .08+.5*(v-offset)@hessian@(v-offset)
    offsets=np.array(list(itertools.product([-1,0,1],repeat=3)))
    values=np.array([quadratic(v)for v in offsets]);center=quadratic(np.zeros(3))
    gradient=-hessian@offset;estimate=-np.linalg.solve(hessian,gradient)
    corrected=center+.5*gradient@estimate
    edge_cases=[]
    for name,h in [('corner',np.diag([-.1,-.2])),('edge',np.diag([-.1,-2.])),
                   ('saddle',np.diag([-.1,.2]))]:
        det=np.linalg.det(h);score=np.trace(h)**2/det
        edge_cases.append({'name':name,'hessian':h,'determinant':det,'trace_ratio':score,
                           'accepted':bool(det>0 and score<12.1)})
    add('sift-extremum',neighbor_offsets=offsets,values=values,center_value=center,
        strict_maximum=bool(np.all(center>values[np.any(offsets!=0,axis=1)])),
        gradient=gradient,hessian=hessian,subpixel_offset=estimate,corrected_value=corrected,
        low_contrast_threshold=.03,passes_contrast=bool(abs(corrected)>=.03),
        edge_ratio_threshold=12.1,edge_cases=edge_cases)
    check('quadratic_subpixel',estimate,offset);check('quadratic_corrected_peak',corrected,.08)
    yy,xx=np.mgrid[-3:4,-3:4];mag=np.where(xx<0,1.7,1.)
    angles=np.where(xx<0,0,np.pi/2)+np.where(yy==0,np.deg2rad(5),0)
    weighted=mag*np.exp(-(xx*xx+yy*yy)/(2*2.4**2))
    hist=soft_orientation_hist(weighted,angles,36)
    peaks=[]
    for i in range(36):
        if hist[i]>=.8*hist.max() and hist[i]>hist[(i-1)%36] and hist[i]>hist[(i+1)%36]:
            left,center_h,right=hist[(i-1)%36],hist[i],hist[(i+1)%36]
            delta=.5*(left-right)/(left-2*center_h+right)
            peaks.append({'bin':i,'height':hist[i],'parabolic_bin_offset':delta,
                          'angle_degrees':((i+delta)*10)%360})
    add('sift-orientation',magnitude=mag,angles=angles,gaussian_weighted_magnitude=weighted,
        histogram=hist,peak_fraction=.8,peaks=peaks,gaussian_sigma=2.4)
    yy,xx=np.mgrid[:16,:16];mag=1+yy/16+.2*np.sin(xx)
    angles=np.mod((xx+2*yy)*np.pi/12,2*np.pi)
    descriptor,steps=sift_descriptor(mag,angles,np.pi/6)
    changed,_=sift_descriptor(3*mag,angles,np.pi/6)
    small,small_steps=sift_descriptor(mag[:8,:8],angles[:8,:8],np.pi/6,cells=2)
    add('sift-descriptor',magnitude=mag,angles=angles,main_angle=np.pi/6,
        descriptor=descriptor,steps=steps,scaled_magnitude_descriptor=changed,
        scale_factor=3.,small_descriptor=small,small_steps=small_steps,
        dimensions=[len(descriptor),len(small)])
    check('sift_positive_gradient_scale',changed,descriptor)
    q=np.array([.8,.6,0.]);candidates=np.array([[.78,.62,.02],[.62,.70,.35],[-.2,.9,.3]])
    candidates/=np.linalg.norm(candidates,axis=1,keepdims=True)
    distances=np.linalg.norm(candidates-q,axis=1);order=np.argsort(distances)
    source=np.array([[0,0],[1,0],[0,1],[2,1.]],float)
    a=np.array([[1.2,-.3],[.4,.8]]);t=np.array([2.,-1.])
    target=source@a.T+t;target[-1]+=np.array([.03,-.02])
    design=np.c_[source,np.ones(len(source))];fit=np.linalg.lstsq(design,target,rcond=None)[0]
    add('sift-matching',query=q,candidates=candidates,distances=distances,
        nearest_indices=order,ratio=distances[order[0]]/distances[order[1]],threshold=.8,
        source_points=source,target_points=target,affine_design=design,fit_matrix=fit,
        predicted=design@fit,residual=target-design@fit)

def cnn_examples():
    x=np.array([[35,40,41,45,50],[40,40,42,46,52],[42,46,50,55,55],
                [48,52,56,58,60],[56,60,65,70,75.]],float)
    k=np.array([[0,1,0],[0,0,0],[0,0,0.]])
    laplace=np.array([[0,1,0],[1,-4,1],[0,1,0.]])
    add('original-convolution',image=x,kernel=k,valid_output=corr2(x,k),
        center_patch=x[1:4,1:4],center_value=corr2(x,k)[1,1],
        flipped_kernel_output=corr2(x,k[::-1,::-1]),blur_kernel=np.ones((3,3))/9,
        blur_output=corr2(x,np.ones((3,3))/9),laplace_kernel=laplace,
        laplace_output=corr2(x,laplace))
    check('original_42',corr2(x,k)[1,1],42,0,0)
    x=np.array([[1,1,2,4],[5,6,7,8],[3,2,1,0],[1,2,3,4.]],float)
    dy=np.array([[1,2],[3,4.]])
    pools={}
    for mode in ['max','mean','l2']:
        y,sw=pool2(x,mode=mode);dx=pool2_backward(x,dy,mode=mode)
        pools[mode]={'output':y,'switches':sw,'input_gradient':dx}
        check('pool_'+mode+'_gradient',dx,five_point(lambda z:np.sum(pool2(z,mode=mode)[0]*dy),x))
    oy,os=pool2(x,3,1);ody=np.array([[1,2],[3,4.]])
    add('original-pooling',image=x,upstream_gradient=dy,modes=pools,
        l2_convention='sqrt(sum(x**2)), no division by area',
        overlap_kernel=3,overlap_stride=1,overlap_output=oy,overlap_switches=os,
        overlap_gradient=pool2_backward(x,ody,3,1))
    x=np.arange(1,17,dtype=float).reshape(1,1,4,4)/10
    w=np.array([[[[.2,-.1],[.3,.4]]],[[[-.2,.5],[.1,-.3]]]])
    b=np.array([.05,-.1]);y=conv2d(x,w,b);dy=np.linspace(-.4,.5,y.size).reshape(y.shape)
    dx,dw,db=conv2d_backward(x,w,dy)
    check('shared_conv_dx',dx,five_point(lambda a:np.sum(conv2d(a,w,b)*dy),x))
    check('shared_conv_dw',dw,five_point(lambda a:np.sum(conv2d(x,a,b)*dy),w))
    check('shared_conv_db',db,five_point(lambda a:np.sum(conv2d(x,w,a)*dy),b))
    add('shared-convolution-gradient',x=x,w=w,b=b,y=y,dy=dy,dx=dx,dw=dw,db=db,
        connections={'dense_weights':18*16,'dense_bias':18,'local_unshared_weights':18*4,
         'local_unshared_bias':18,'convolution_weights':2*4,'convolution_bias':2})
    a=np.array([1.,-2,3,4,-1]);dy=np.array([.5,-1,1.5,.25,-.75])
    y,den,jac=lrn(a,n=3,alpha=.1);grad=jac.T@dy
    check('lrn_cross_channel_gradient',grad,five_point(lambda z:np.dot(lrn(z,n=3,alpha=.1)[0],dy),a))
    add('lrn',input=a,n=3,k=2.,alpha=.1,beta=.75,output=y,denominator=den,
        jacobian=jac,dy=dy,gradient=grad,torch_alpha=.3,
        paper_setting_output=lrn(a,n=5,alpha=1e-4)[0])
    z=np.array([1.,-2,3]);w=np.array([[.2,-.3,.4],[-.1,.5,.2]])
    masks=np.array(list(itertools.product([0.,1.],repeat=3)))
    train=z*masks;inverted=train/.5
    logits=train@w.T;prob=softmax(logits)
    add('dropout',input=z,keep_probability=.5,all_masks=masks,
        original_training=train,original_test=.5*z,inverted_training=inverted,
        inverted_test=z,linear_weights=w,training_logits=logits,
        expected_training_logits=logits.mean(0),test_logits=w@(.5*z),
        mean_training_probabilities=prob.mean(0),test_probabilities=softmax(w@(.5*z)))
    check('dropout_expected_original',train.mean(0),.5*z)
    check('dropout_expected_inverted',inverted.mean(0),z)
    rgb=np.array([[.1,.2,.3],[.2,.4,.5],[.3,.2,.1],[.5,.4,.7],
                  [.7,.6,.5],[.8,.9,.7],[.4,.1,.6],[.9,.7,.2]])
    centered=rgb-rgb.mean(0);cov=centered.T@centered/len(rgb)
    eigenvalues,p=np.linalg.eigh(cov);eigenvalues=eigenvalues[::-1];p=p[:,::-1]
    for j in range(3):
        if p[np.argmax(abs(p[:,j])),j]<0:p[:,j]*=-1
    alpha=np.array([.1,-.2,.05]);delta=p@(alpha*eigenvalues)
    add('pca-colour',pixels=rgb,mean=rgb.mean(0),covariance=cov,eigenvalues=eigenvalues,
        eigenvectors=p,alpha=alpha,delta=delta,changed_pixels=rgb+delta,ddof=0)
    check('pca_covariance_reconstruction',p@np.diag(eigenvalues)@p.T,cov)
    spec=[('conv1','conv',11,96,4,0,1),('pool1','pool',3,0,2,0,1),
        ('conv2','conv',5,256,1,2,2),('pool2','pool',3,0,2,0,1),
        ('conv3','conv',3,384,1,1,1),('conv4','conv',3,384,1,1,2),
        ('conv5','conv',3,256,1,1,2),('pool5','pool',3,0,2,0,1),
        ('fc6','fc',0,4096,0,0,1),('fc7','fc',0,4096,0,0,1),('fc8','fc',0,1000,0,0,1)]
    counts=architecture_rows(spec)
    add('alexnet-counts',**counts,convention='227 input, conv1 no padding; original groups2 on conv2/4/5; MAC excludes bias/activation/pooling.')
    counts={'C1':(25+1)*6,'S2':2*6,'C3':25*(6*3+9*4+6)+16,
            'S4':2*16,'C5':(25*16+1)*120,'F6':(120+1)*84}
    prototypes=np.array([[1,1,-1,-1],[1,-1,1,-1],[-1,-1,1,1.]])
    vector=np.array([.8,.7,-.6,-.9]);dist=((prototypes-vector)**2).sum(1)
    add('lenet-counts',trainable_parameters=counts,total=sum(counts.values()),
        c3_connections_per_output=[3]*6+[4]*9+[6],fixed_rbf_weights=10*84,
        new_rbf_example={'feature':vector,'prototypes':prototypes,'squared_distances':dist,
                         'prediction':int(np.argmin(dist))})
    check('lenet_total',sum(counts.values()),60000,0,0)
    z=np.array([[-2,3],[4,-1.]])
    g=np.array([[5,-6],[7,8.]])
    forward=np.maximum(z,0);ordinary=g*(z>0);deconv=np.maximum(g,0)
    image=np.array([[1,2,3,4],[5,9,7,8],[9,10,16,12],[13,14,15,11.]])
    pooled,switch=pool2(image)
    unpool=pool2_backward(image,np.array([[1,2],[3,4.]]))
    add('deconv-switches',forward_preactivation=z,forward_relu=forward,
        backward_signal=g,ordinary_relu_gradient=ordinary,deconv_relu_signal=deconv,
        image=image,pooled=pooled,switches=switch,unpooled=unpool)
    x=np.array([[1,0],[0,1],[1,1],[2,0],[0,2],[2,1.]],float)
    a=np.array([[.5,-.3,.2],[.1,.4,-.2]])
    hidden=np.maximum(x@a+.2,0)
    w=np.array([[.1,-.2,.3],[-.1,.2,.1],[.2,.1,-.2]])
    bias=np.zeros(3);target=np.array([0,1,2,0,1,2])
    logits=hidden@w.T+bias;probs=softmax(logits)
    dl=probs.copy();dl[np.arange(6),target]-=1;dl/=6
    dw=dl.T@hidden;db=dl.sum(0);hidden_grad=dl@w
    backbone_grad=x.T@(hidden_grad*(x@a+.2>0))
    add('frozen-features',input=x,backbone_weights=a,features=hidden,labels=target,
        classifier_weights=w,probabilities=probs,loss=float(-np.log(probs[np.arange(6),target]).mean()),
        classifier_gradient=dw,bias_gradient=db,learning_rate=.1,
        classifier_after=w-.1*dw,bias_after=bias-.1*db,
        backbone_frozen_after=a.copy(),backbone_gradient_if_finetuned=backbone_grad,
        transfer_table=[
          ['SVM layer1',44.8,.7,24.6,.4],['SVM layer2',66.2,.5,39.6,.3],
          ['SVM layer3',72.3,.4,46.0,.3],['SVM layer4',76.6,.4,51.3,.1],
          ['SVM layer5',86.2,.8,65.6,.3],['SVM layer7',85.5,.4,71.7,.2],
          ['softmax layer5',82.9,.4,65.7,.5],['softmax layer7',85.4,.4,72.6,.1]])


def nin_forward(x,p):
    z1=conv2d(x,p['w1'],p['b1']);a1=np.maximum(z1,0)
    z2=conv2d(a1,p['w2'],p['b2']);a2=np.maximum(z2,0)
    z3=conv2d(a2,p['w3'],p['b3']);a3=np.maximum(z3,0)
    logits=a3.mean((2,3));prob=softmax(logits)
    loss=-np.log(prob[0,1])
    return loss,dict(z1=z1,a1=a1,z2=z2,a2=a2,z3=z3,a3=a3,logits=logits,probabilities=prob)

def nin_backward(x,p,f):
    dlogit=f['probabilities'].copy();dlogit[0,1]-=1
    da3=np.broadcast_to(dlogit[:,:,None,None]/(f['a3'].shape[2]*f['a3'].shape[3]),f['a3'].shape)
    dz3=da3*(f['z3']>0)
    da2,dw3,db3=conv2d_backward(f['a2'],p['w3'],dz3)
    dz2=da2*(f['z2']>0)
    da1,dw2,db2=conv2d_backward(f['a1'],p['w2'],dz2)
    dz1=da1*(f['z1']>0)
    dx,dw1,db1=conv2d_backward(x,p['w1'],dz1)
    return dict(x=dx,w1=dw1,b1=db1,w2=dw2,b2=db2,w3=dw3,b3=db3),dict(
        dlogits=dlogit,da3=da3,dz3=dz3,da2=da2,dz2=dz2,da1=da1,dz1=dz1)

def inception_forward(x,p):
    f={}
    def layer(name,inp,padding=0):
        z=conv2d(inp,p[name+'_w'],p[name+'_b'],padding=padding)
        f[name+'_z']=z;f[name]=np.maximum(z,0);return f[name]
    one=layer('one',x)
    three=layer('three',layer('reduce3',x),1)
    five=layer('five',layer('reduce5',x),2)
    xp=np.pad(x,((0,0),(0,0),(1,1),(1,1)),constant_values=-np.inf)
    f['pool_input']=xp;f['pool'],f['pool_switches']=pool2(xp,3,1)
    pooled=layer('poolproj',f['pool'])
    y=np.concatenate([one,three,five,pooled],axis=1)
    return y,f

def inception_backward(x,p,f,dy):
    grads={};branch_dx={}
    def back(name,inp,upstream,padding=0):
        dz=upstream*(f[name+'_z']>0)
        dx,dw,db=conv2d_backward(inp,p[name+'_w'],dz,padding=padding)
        grads[name+'_w']=dw;grads[name+'_b']=db
        return dx
    branch_dx['one']=back('one',x,dy[:,:2])
    d3=back('three',f['reduce3'],dy[:,2:4],1)
    branch_dx['three']=back('reduce3',x,d3)
    d5=back('five',f['reduce5'],dy[:,4:5],2)
    branch_dx['five']=back('reduce5',x,d5)
    dp=back('poolproj',f['pool'],dy[:,5:6])
    branch_dx['pool']=pool2_backward(f['pool_input'],dp,3,1)[:,:,1:-1,1:-1]
    grads['x']=sum(branch_dx.values())
    return grads,branch_dx

def inception_cost(cin,configuration,side):
    one,r3,c3,r5,c5,pool=configuration
    branches=[
        dict(name='1x1',weights=cin*one,bias=one),
        dict(name='reduce3',weights=cin*r3,bias=r3),
        dict(name='3x3',weights=r3*c3*9,bias=c3),
        dict(name='reduce5',weights=cin*r5,bias=r5),
        dict(name='5x5',weights=r5*c5*25,bias=c5),
        dict(name='pool projection',weights=cin*pool,bias=pool)]
    for b in branches:b['parameters']=b['weights']+b['bias'];b['macs']=b['weights']*side*side
    return dict(input_channels=cin,output_channels=one+c3+c5+pool,side=side,
        configuration=configuration,branches=branches,weights=sum(b['weights']for b in branches),
        parameters=sum(b['parameters']for b in branches),macs=sum(b['macs']for b in branches))

def architecture_examples():
    x=np.arange(70,dtype=float).reshape(2,5,7)+.01*np.sin(np.arange(70)).reshape(2,5,7)
    y,bins=spp(x);dy=np.arange(1,len(y)+1)/10;dx=spp_backward(x.shape,bins,dy)
    check('spp_all_input_gradients',dx,five_point(lambda a:spp(a)[0]@dy,x))
    add('spp-bins',x=x,levels=[1,2,3],output=y,bins=bins,dy=dy,dx=dx,
        dimension_examples={'illustration_256x21':256*21,'paper_256x50':256*50},
        convention='level, channel, row, column; left/top floor and right/bottom ceil; half-open bounds')
    rng=np.random.default_rng(311)
    x=np.linspace(-.4,.8,18).reshape(1,2,3,3)
    p={'w1':rng.normal(0,.2,(3,2,2,2)),'b1':np.array([.4,.2,.3]),
       'w2':rng.normal(0,.25,(2,3,1,1)),'b2':np.array([.3,.4]),
       'w3':rng.normal(0,.3,(3,2,1,1)),'b3':np.array([.4,.1,.2])}
    loss,f=nin_forward(x,p);grads,back=nin_backward(x,p,f)
    check('nin_dx',grads['x'],five_point(lambda z:nin_forward(z,p)[0],x))
    for key,value in p.items():
        check('nin_'+key,grads[key],five_point(lambda z:nin_forward(x,{**p,key:z})[0],value))
    add('nin-mlpconv',x=x,parameters=p,forward=f,loss=loss,target=1,gradients=grads,
        backward_intermediates=back,parameter_count=sum(a.size for a in p.values()))
    configs={'A11':[[64],[128],[256,256],[512,512],[512,512]],
        'B13':[[64,64],[128,128],[256,256],[512,512],[512,512]],
        'C16':[[64,64],[128,128],[256,256,(256,1)],[512,512,(512,1)],[512,512,(512,1)]],
        'D16':[[64,64],[128,128],[256,256,256],[512,512,512],[512,512,512]],
        'E19':[[64,64],[128,128],[256]*4,[512]*4,[512]*4]}
    models={}
    for name,stages in configs.items():
        spec=[]
        for i,stage in enumerate(stages,1):
            for j,item in enumerate(stage,1):
                c,k=item if isinstance(item,tuple)else(item,3)
                spec.append((f'conv{i}_{j}','conv',k,c,1,k//2,1))
            spec.append((f'pool{i}','pool',2,0,2,0,1))
        spec.extend([('fc6','fc',0,4096,0,0,1),('fc7','fc',0,4096,0,0,1),('fc8','fc',0,1000,0,0,1)])
        models[name]=architecture_rows(spec,224)
    vals=np.array([-2,-1,1,2.])
    add('vgg-counts',models=models,lecture_diagram='B13',
        fixed_channel_comparison={'C':8,'two_3x3_weights':18*8**2,'one_5x5_weights':25*8**2,
            'three_3x3_weights':27*8**2,'one_7x7_weights':49*8**2},
        nonlinear_example={'input':vals,'two_relu_layers':np.maximum(-np.maximum(vals,0),0),
                           'merged_linear_then_relu':np.maximum(-vals,0)})
    x=np.linspace(.1,1.3,24).reshape(1,2,3,4);rng=np.random.default_rng(701)
    dims={'one':(2,2,1,1),'reduce3':(1,2,1,1),'three':(2,1,3,3),
          'reduce5':(1,2,1,1),'five':(1,1,5,5),'poolproj':(1,2,1,1)}
    p={}
    for name,shape in dims.items():
        p[name+'_w']=rng.uniform(.02,.2,shape);p[name+'_b']=rng.uniform(.03,.1,shape[0])
    y,f=inception_forward(x,p);dy=np.linspace(-.3,.6,y.size).reshape(y.shape)
    grads,branches=inception_backward(x,p,f,dy)
    check('inception_dx',grads['x'],five_point(lambda z:np.sum(inception_forward(z,p)[0]*dy),x))
    for key,value in p.items():
        check('inception_'+key,grads[key],five_point(lambda z:np.sum(inception_forward(x,{**p,key:z})[0]*dy),value))
    configurations=[
        ('3a',192,28,[64,96,128,16,32,32]),('3b',256,28,[128,128,192,32,96,64]),
        ('4a',480,14,[192,96,208,16,48,64]),('4b',512,14,[160,112,224,24,64,64]),
        ('4c',512,14,[128,128,256,24,64,64]),('4d',512,14,[112,144,288,32,64,64]),
        ('4e',528,14,[256,160,320,32,128,128]),('5a',832,7,[256,160,320,32,128,128]),
        ('5b',832,7,[384,192,384,48,128,128])]
    costs={name:inception_cost(c,k,s)for name,c,s,k in configurations}
    first=costs['3a'];naive_weights=192*64+192*128*9+192*32*25+192*32
    # pool_input contains -inf padding; retain a finite copy and explicit padding rule in saved data.
    f.pop('pool_input')
    add('inception-branches',x=x,parameters=p,forward=f,y=y,dy=dy,gradients=grads,
        branch_input_gradients=branches,parameter_count=sum(a.size for a in p.values()),
        original_modules=costs,comparison_same_output={'with_reduction_weights':first['weights'],
            'with_reduction_parameters':first['parameters'],'without_reduction_weights':naive_weights,
            'without_reduction_parameters':naive_weights+256,'same_output_channels':256},
        first_7x7_rgb64={'weights':7*7*3*64,'bias':64,'macs':112*112*7*7*3*64})
    x=np.array([2.,1.]);a=np.array([[.5,.2],[-.1,.4]])
    heads=np.array([[[.2,-.4],[-.3,.5],[.4,.1]],
                    [[-.1,.3],[.4,-.2],[.2,.2]],
                    [[.3,.1],[-.2,.4],[.1,-.3]]])
    targets=np.array([1,0,2]);scales=np.array([1.,.3,.3])
    def auxloss(aa,hh):
        hidden=np.maximum(aa@x,0);logits=hh@hidden;prob=softmax(logits)
        losses=-np.log(prob[np.arange(3),targets])
        return float(scales@losses),hidden,logits,prob,losses
    total,h,logits,prob,losses=auxloss(a,heads)
    dz=prob.copy();dz[np.arange(3),targets]-=1
    hidden_contributions=np.einsum('hkc,hk->hc',heads,dz)*scales[:,None]
    dh=hidden_contributions.sum(0);da=np.outer(dh*(a@x>0),x)
    dheads=scales[:,None,None]*dz[:,:,None]*h[None,None,:]
    check('aux_shared_gradient',da,five_point(lambda z:auxloss(z,heads)[0],a))
    check('aux_head_gradients',dheads,five_point(lambda z:auxloss(a,z)[0],heads))
    add('auxiliary-loss',input=x,shared_weights=a,hidden=h,heads=heads,targets=targets,
        loss_scales=scales,logits=logits,probabilities=prob,individual_losses=losses,total_loss=total,
        hidden_gradient_contributions=hidden_contributions,shared_gradient=da,head_gradients=dheads)

def application_examples():
    logits=np.tile(np.array([6.,5,4,3,2,1]),(6,1));labels=np.arange(6)
    ranks=np.array([np.where(np.argsort(-r,kind='stable')==y)[0][0]+1 for r,y in zip(logits,labels)])
    ensemble_logits=np.array([[8.,0,0],[0,3.,0],[0,.1,.2]])
    add('top-k-ensemble',logits=logits,labels=labels,correct_label_ranks=ranks,
        top1_error=float(np.mean(ranks>1)),top5_error=float(np.mean(ranks>5)),
        crop_logits=ensemble_logits,crop_probabilities=softmax(ensemble_logits),
        mean_probabilities=softmax(ensemble_logits).mean(0),
        softmax_of_mean_logits=softmax(ensemble_logits.mean(0)),
        googlenet_crop_count=4*3*6*2)
    ground_truth=np.array([[0,0,2,2],[3,0,5,2],[6,0,8,2],[9,0,11,2]],float)
    boxes=np.array([[0,0,2,2],[.1,.1,2.1,2.1],[3,0,5,2],[5,5,7,7],[6,0,8,2.]])
    scores=np.array([.95,.90,.85,.8,.7])
    overlaps=np.array([[iou(a,b)for b in ground_truth]for a in boxes])
    def matching(indices):
        used=set();rows=[];tp=[]
        for i in indices:
            j=int(np.argmax(overlaps[i]));ok=bool(overlaps[i,j]>=.5 and j not in used)
            if ok:used.add(j)
            tp.append(int(ok));rows.append({'prediction':int(i),'best_gt':j,
                'iou':overlaps[i,j],'true_positive':ok})
        ap,r,p,e=average_precision(tp,len(ground_truth))
        return dict(rows=rows,tp=tp,ap=ap,recall=r,precision=p,precision_envelope=e)
    keep,trace=nms(boxes,scores,.5)
    before=matching(np.argsort(-scores));after=matching(keep)
    other_ap,r,p,e=average_precision([0,1,1],2)
    add('detection-metrics',ground_truth=ground_truth,boxes=boxes,scores=scores,iou_matrix=overlaps,
        coordinate_convention='continuous xyxy; area=(x2-x1)*(y2-y1), no +1',
        matching_iou_threshold=.5,nms_threshold=.5,nms_keep=keep,nms_trace=trace,
        before_nms=before,after_nms=after,
        other_class={'tp':[0,1,1],'positives':2,'ap':other_ap,'recall':r,'precision':p,'precision_envelope':e},
        mean_ap_before=(before['ap']+other_ap)/2,mean_ap_after=(after['ap']+other_ap)/2,
        ap_convention='all-points integral of the monotonized precision envelope')
    features=np.array([[1.,.2,-.1],[.8,.3,.1],[.1,.4,.7],[.3,.5,.2]])
    w=np.array([[.5,.2,-.4],[-.1,.4,.6]]);b=np.array([-.1,.2])
    score=features@w.T+b
    ious=np.array([1.,.8,.2,.4]);is_gt=np.array([1,0,0,0],bool)
    rows=[]
    for i in range(4):
        rows.append({'proposal':i,'max_iou':ious[i],'is_ground_truth':bool(is_gt[i]),
            'fine_tune_label':'object'if ious[i]>=.5 else 'background',
            'svm_label':'positive'if is_gt[i]else('negative'if ious[i]<.3 else 'ignored')})
    y=np.array([1.,-1]);indices=np.array([0,2]);s=score[indices,0];hinge=np.maximum(0,1-y*s)
    active=(1-y*s)>0;dw=np.mean((-y*active)[:,None]*features[indices],0);db=float(np.mean(-y*active))
    add('rcnn-svm',features=features,classifier_weights=w,bias=b,scores=score,
        stage_label_rules=rows,svm_used_indices=indices,svm_binary_labels=y,hinge_losses=hinge,
        mean_hinge=float(hinge.mean()),class0_weight_gradient=dw,class0_bias_gradient=db,
        learning_rate=.1,class0_after=w[0]-.1*dw,class0_bias_after=b[0]-.1*db)
    image=np.arange(1,26,dtype=float).reshape(5,5)
    crop=image[1:4,1:4]
    # Endpoint-aligned bilinear 3x3 -> 4x4; finite teaching convention.
    coords=np.linspace(0,2,4);resized=np.zeros((4,4));samples=[]
    for i,yy in enumerate(coords):
        for j,xx in enumerate(coords):
            a=int(np.floor(yy));b0=int(np.floor(xx));c=min(a+1,2);d=min(b0+1,2)
            fy=yy-a;fx=xx-b0
            weights=np.array([(1-fy)*(1-fx),(1-fy)*fx,fy*(1-fx),fy*fx])
            values=np.array([crop[a,b0],crop[a,d],crop[c,b0],crop[c,d]])
            resized[i,j]=weights@values
            samples.append({'output':[i,j],'input_coordinate':[yy,xx],
                            'weights':weights,'values':values,'result':resized[i,j]})
    yy,xx=np.mgrid[:5,:5];radius=((yy-2)**2+(xx-2)**2)/8
    vignette=np.clip(1-.6*radius,0,1);normalized=image/25
    add('augmentation-warp',image=image,crop=crop,coordinate_mode='endpoint aligned for this example',
        resized=resized,interpolation_samples=samples,flipped=crop[:,::-1],
        vignette_mask=vignette,vignetted=normalized*vignette,
        intensity_gain=.3,intensity_offset=.3,contrast_changed=.3+.3*normalized,
        high_resolution_weights=212700000,fp32_bytes=212700000*4,
        fp32_MB=212700000*4/1e6,fp32_MiB=212700000*4/2**20)
    x=np.array([[1,2,0],[0,1,1],[2,0,1],[1,1,1],[2,1,0.]],float)
    target=np.array([1.,.5,1.5,1.2,1.8]);w=np.array([.3,-.2,.5])
    pred=x@w;residual=pred-target;full=x.T@residual/len(x)
    local=[]
    for idx in [np.array([0,1]),np.array([2,3,4])]:
        local.append({'indices':idx,'count':len(idx),'prediction':pred[idx],
            'mean_gradient':x[idx].T@residual[idx]/len(idx)})
    combined=sum(a['count']/len(x)*a['mean_gradient']for a in local)
    naive=sum(a['mean_gradient']for a in local)/2
    partial=[x[:,:2]@w[:2],x[:,2:]@w[2:]]
    check('weighted_data_parallel',combined,full)
    check('model_parallel_partial_outputs',sum(partial),pred)
    add('parallel-training',x=x,targets=target,weights=w,prediction=pred,
        mean_half_squared_loss=float(np.mean(residual**2)/2),full_gradient=full,
        workers=local,weighted_gradient=combined,unweighted_worker_average=naive,
        model_parallel_partial_outputs=partial,learning_rate=.1,updated_weights=w-.1*full,
        minwa={'nodes':36,'gpus_per_node':4,'installed_gpus':144,'reference_hours':212.,
            'gpu32_hours':8.6,'convergence_speedup':212/8.6,'gpu32_efficiency':212/8.6/32,
            'gpu64_throughput_speedup':47.,'gpu64_efficiency':47/64})
    parts=np.array([[.8,.2],[.5,.4],[.1,.9]])
    detected=np.array([1,0,1],bool);masked=parts*detected[:,None];global_feature=np.array([.3,.6,.2])
    feature=np.r_[masked.ravel(),global_feature]
    w=np.array([[.5,.1,-.2,.4,.3,-.1,.2,.3,-.2],
                [-.3,.4,.1,.2,-.2,.6,.1,-.1,.4]])
    bias=np.array([-.2,.1]);logits=w@feature+bias;prob=1/(1+np.exp(-logits));target=np.array([1.,0])
    derivative=(prob-target)/2
    add('panda-parts',part_features=parts,detected=detected,masked_parts=masked,
        global_feature=global_feature,concatenated=feature,attribute_names=['hat','coat'],
        classifier_weights=w,bias=bias,logits=logits,probabilities=prob,targets=target,
        mean_binary_cross_entropy=float(np.mean(np.logaddexp(0,logits)-target*logits)),
        weight_gradient=np.outer(derivative,feature),feature_gradient=w.T@derivative,
        bias_gradient=derivative,original_part_dimensions=150*576)
    points3d=np.array(list(itertools.product([-1.,1.],repeat=3)))
    design=np.c_[points3d,np.ones(8)]
    p=np.array([[1.2,.1,.2,2.],[-.2,.8,.1,-1.]])
    target=design@p.T
    noise=np.array([[.01,-.01],[-.02,.01],[.01,.02],[0.,-.01],
                    [-.01,0.],[.02,-.01],[0.,.01],[.3,-.25]])
    observations=target+noise;variance=np.array([1.,1,1,1,1,1,1,25])
    scale=1/np.sqrt(variance)
    weighted=np.linalg.lstsq(design*scale[:,None],observations*scale[:,None],rcond=None)[0]
    ordinary=np.linalg.lstsq(design,observations,rcond=None)[0]
    tri=np.array([[0.,0.],[2,0],[0,2]])
    dest=np.array([[1.,1.],[4,1],[1,5]])
    point=np.array([.5,.75,1.])
    affine=np.linalg.solve(np.c_[tri,np.ones(3)],dest)
    barycentric=np.linalg.solve(np.c_[tri,np.ones(3)].T,point)
    add('face-alignment',points3d=points3d,design=design,true_camera=p,
        observations=observations,variances=variance,weighted_camera=weighted.T,
        ordinary_camera=ordinary.T,weighted_predictions=design@weighted,
        ordinary_predictions=design@ordinary,source_triangle=tri,destination_triangle=dest,
        affine=affine,point=point[:2],barycentric=barycentric,
        affine_mapped=point@affine,barycentric_mapped=barycentric@dest)
    check('triangle_affine_barycentric',point@affine,barycentric@dest)
    x=np.arange(1,10,dtype=float).reshape(3,3)/10
    base=np.array([[1.,0],[0,-1.]])
    kernels=np.stack([base+i*.1 for i in range(4)]).reshape(2,2,2,2)
    bias=np.array([[.1,-.1],[.2,-.2]])
    def local(a,ww,bb):
        return np.array([[np.sum(a[i:i+2,j:j+2]*ww[i,j])+bb[i,j]for j in range(2)]for i in range(2)])
    output=local(x,kernels,bias);dy=np.array([[.5,-1.],[.3,.2]])
    dx=np.zeros_like(x);dw=np.zeros_like(kernels)
    for i in range(2):
        for j in range(2):
            dx[i:i+2,j:j+2]+=dy[i,j]*kernels[i,j]
            dw[i,j]=dy[i,j]*x[i:i+2,j:j+2]
    check('locally_connected_dx',dx,five_point(lambda z:np.sum(local(z,kernels,bias)*dy),x))
    check('locally_connected_dw',dw,five_point(lambda z:np.sum(local(x,z,bias)*dy),kernels))
    check('locally_connected_db',dy,five_point(lambda z:np.sum(local(x,kernels,z)*dy),bias))
    maximum=np.array([2.,4,1,.01])
    raw=np.array([[1.,2,.5,.005],[2.,1,.5,.01]])
    divided=raw/np.maximum(maximum,.05)
    normalized=divided/np.linalg.norm(divided,axis=1,keepdims=True)
    cosine=normalized[0]@normalized[1];dist=np.sum((normalized[0]-normalized[1])**2)
    chi=(normalized[0]-normalized[1])**2/(normalized[0]+normalized[1])
    add('local-face-features',x=x,kernels=kernels,bias=bias,y=output,dy=dy,dx=dx,dw=dw,db=dy,
        shared_kernel=base,shared_output=corr2(x,base),local_parameters=20,shared_parameters=5,
        training_maximum=maximum,epsilon=.05,raw_features=raw,divided_features=divided,
        normalized_features=normalized,cosine_similarity=cosine,squared_l2_distance=dist,
        chi_square_components=chi)
    check('unit_vector_distance_cosine',dist,2-2*cosine)

def main():
    feature_examples();cnn_examples();architecture_examples();application_examples()
    output={'dtype':'float64','description':'New finite worked examples tied to the original 2015 slides and read primary papers.',
            'groups':len(EXAMPLES),'examples':serializable(EXAMPLES)}
    (HERE/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    report={'status':'PASS','groups':list(EXAMPLES),'comparisons':CHECKS,
        'values_compared':sum(c['values']for c in CHECKS),'failed':[],
        'finite_difference':'five-point centered, step1e-4; full coordinates of every listed differentiated input/parameter'}
    root=HERE.parents[2]
    (root/'sources/notes/20261122-dcnn2015-full-author-numerics.json').write_text(
        json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'groups':len(EXAMPLES),'checks':len(CHECKS),
        'values':report['values_compared'],'max_abs':max(c['max_abs']for c in CHECKS)}),flush=True)

if __name__=='__main__':main()
