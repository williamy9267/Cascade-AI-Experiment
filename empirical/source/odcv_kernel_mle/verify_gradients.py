"""Finite-difference checks of the implemented occurrence likelihood gradients."""
import json
import numpy as np
import fit_kernel_mle as f

D=f.prepare();ids=np.flatnonzero(D['mask'])[::7];p=D['X'].shape[1];beta=np.zeros(p);beta[0]=-4.;checks={}
for m,shape in [('exponential',[np.log(.3)]),('power_fixed_1.5',[np.log(3.)]),('power_free',[np.log(3.),np.log(1.5)])]:
    t=np.r_[beta,.08,shape];_,g=f.objective(t,D,ids,m,1.,p);errs=[]
    for j in [0,3,p,p+1]+([p+2] if m=='power_free' else []):
        a=t.copy();b=t.copy();a[j]+=1e-5;b[j]-=1e-5
        num=(f.objective(a,D,ids,m,1.,p)[0]-f.objective(b,D,ids,m,1.,p)[0])/2e-5;errs.append(abs(num-g[j]))
    checks[m]=max(errs);assert max(errs)<1e-5
theta=np.r_[beta,np.log(3.)];_,g=f.frailty_objective(theta,D,ids,1.);errs=[]
for j in [0,3,p]:
    a=theta.copy();b=theta.copy();a[j]+=1e-5;b[j]-=1e-5
    num=(f.frailty_objective(a,D,ids,1.)[0]-f.frailty_objective(b,D,ids,1.)[0])/2e-5;errs.append(abs(num-g[j]))
checks['gamma_frailty']=max(errs);assert max(errs)<1e-5
for m,shape in [('exponential',[np.log(.3)]),('power_free',[np.log(3.),np.log(1.5)])]:
    h,_=f.history(D,m,shape);assert all(h[ix[0]]==0 for ix in D['groups'].values())
(f.ROOT/'gradient_audit.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks))
