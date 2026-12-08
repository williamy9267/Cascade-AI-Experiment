"""Audit previously failed numerical checks without changing the model grid.

Smaller finite-difference steps avoid crossing near-zero clipping surfaces.
At one-filter exact clipping kinks, use explicit one-sided local perturbation
checks instead of asserting existence of a classical gradient.
"""
import json,shutil
import numpy as np
from scipy.optimize._numdiff import approx_derivative
import run_grid as g
m=g.m
original=m.fit_target
def checked_fit(*args,**kwargs):
    try:return original(*args,**kwargs)
    except AssertionError as exc:
        tb=exc.__traceback__
        while tb.tb_next:tb=tb.tb_next
        f=tb.tb_frame.f_locals
        assert all(k in f for k in ['v','fun','grad','bounds_array','best']),str(exc)
        v=f['v'];fun=f['fun'];grad=f['grad'];bounds=f['bounds_array'];val=fun(v)[0]
        errors={str(h):float(np.max(np.abs(grad-approx_derivative(lambda x:fun(x)[0],v,method='3-point',abs_step=h).ravel()))) for h in [1e-7,1e-8]}
        check={'initial_assertion':str(exc),'adaptive_fd_errors':errors,'initial_projected_gradient':f['projected']}
        if f['projected']<2e-3 and min(errors.values())<3e-4:
            check['method']='Classical projected-gradient check plus smaller-step finite differences; no coefficients changed'
        else:
            assert m.N_FILTERS==1,('Unresolved smooth multi-filter check',check)
            # Explicitly establish a clipping boundary in the fitted memory.
            c=f['c'];Q=f['Q']
            raw=np.concatenate([np.einsum('nsq,sq->n',x['H'],Q) for x in c[0]])
            interval_raw=np.array([np.sum(Q*b) for b,_ in c[1]])
            near=lambda x:bool(np.any(np.abs(x)<1e-7))
            assert near(raw) or near(interval_raw)
            rng=np.random.default_rng(20261114)
            dirs=[*np.eye(len(v)),*-np.eye(len(v)),grad,-grad,*rng.normal(size=(512,len(v)))]
            # Include directions tangent to each memory clipping surface.
            if len(f['sources'])==2:
                for basis,_ in c[1]:
                    normal=basis[:,0];d=np.zeros_like(v);d[-2:]=[normal[1],-normal[0]]
                    dirs.extend([d,-d])
            dirs=np.array([d/np.linalg.norm(d) for d in dirs if np.linalg.norm(d)>1e-12])
            checks={}
            for h in [1e-4,1e-5,1e-6]:
                slopes=[(fun(np.clip(v+h*d,bounds[:,0],bounds[:,1]))[0]-val)/h for d in dirs]
                checks[str(h)]=float(min(slopes))
            assert min(checks.values())>-2e-3,('Directional descent remains',checks)
            check.update(method='Nonsmooth one-sided local perturbation audit; not a classical gradient or global-optimum certificate',
                         directions=len(dirs),minimum_directional_slopes=checks)
        assert f['best']['success']
        th,Q=f['th'],f['Q']
        return {'theta':th,'Q':Q,'objective':val,'target':m.TYPES[f['target']],'sources':f['sources'],
                'optimizer_success':True,'projected_gradient':f['projected'],
                'finite_difference_error':min(errors.values()),'numerical_recheck':check,
                'baseline_bound_active':np.argwhere(np.isclose(th,np.array([-20.,-4.,-4.,-4.]),atol=1e-5)|np.isclose(th,np.array([5.,4.,4.,4.]),atol=1e-5)),
                'weight_bound_active':bool(np.any(np.abs(Q)>10*m.BETA-1e-5)),
                'candidates':[{k:v for k,v in a.items() if k!='v'} for a in f['candidates']]}

if __name__=='__main__':
    oldroot=g.ROOT;newroot=oldroot/'numerical_recheck';newroot.mkdir(exist_ok=True)
    for p in oldroot.glob('k*_rho*.json'):
        if g.read(p)['summary']['status']=='passed' and not (newroot/p.name).exists():shutil.copyfile(p,newroot/p.name)
    g.dump(newroot/'numerical_amendment.json',{'purpose':'Resolve numerical-check failures only, no changed settings or coefficient optimization and no outcome-based selection',
      'script_sha256':g.digest(oldroot/'repair_numerical_checks.py'),'original_protocol_sha256':g.digest(oldroot/'protocol.json'),
      'rule':'Use steps1e-7 and1e-8 for finite differences. For one-filter clipping kinks use coordinate, gradient, tangent and512 random one-sided perturbation directions at steps1e-4,1e-5,1e-6. Retain failure if checks fail.'})
    m.fit_target=checked_fit;g.ROOT=newroot;g.main()
