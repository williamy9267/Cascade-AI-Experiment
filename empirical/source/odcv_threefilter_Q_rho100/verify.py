"""Independent direct-history likelihood and frozen-data checks."""
import json,hashlib
import numpy as np
from scipy.optimize._numdiff import approx_derivative
import fit_model as m

def main():
    D=m.old.dataset('odcv_execution');ids=D['scored_ids'];X,y,E=D['X'],D['y'],D['e']
    p=X.shape[1];F=m.filters(D);direct=np.zeros_like(F)
    for positions in D['groups'].values():
        past=[]
        for k,idx in enumerate(positions):
            if past:direct[idx]=np.exp(-np.outer(k-1-np.array(past),1/m.SCALES)).sum(axis=0)
            if y[idx]:past.append(k)
    assert np.allclose(F,direct,atol=1e-14)
    frozen=np.load(m.OUT/'history_dependence/design_odcv_execution.npz')
    for a,b in [('X','X'),('y','y'),('e','exposure'),('mask','scored'),('outer','fold')]:
        assert np.array_equal(D[a],frozen[b]),a
    previous=m.prior.filters(D)
    # The first three previous scales match; removing (1-r) rescales these features.
    assert np.allclose(F*(1-m.RETENTION),previous[:,:3],atol=1e-14)
    result=json.loads((m.ROOT/'results.json').read_text());saved=np.load(m.ROOT/'predictions.npz')
    assert np.array_equal(ids,saved['ids']) and np.array_equal(y[ids],saved['y'])
    def replay(v,take):
        logits=X[take]@v[:p];memory=direct[take]@v[p:]
        hazard=E[take]*(np.exp(logits)+np.maximum(memory,0))
        # Binary probabilities computed independently of the fitting objective.
        return np.where(y[take],np.log1p(-np.exp(-hazard)),-hazard)
    errors=[];checks=[];all_ll=np.zeros(len(y));cases=[]
    for row in result['fold_fits']:
        fold=row['fold'];te=ids[D['outer'][ids]==fold];tr=ids[D['outer'][ids]!=fold]
        assert not set(D['group'][te])&set(D['group'][tr])
        v=np.array(row['model']['coefficients']);ll=replay(v,te);all_ll[te]=ll
        errors.append(float(np.max(np.abs(ll-saved['hawkes_logscore'][saved['fold']==fold]))))
        cases.append((f'fold{fold}',tr,row['model']))
    full=result['full_fit'];v=np.array(full['coefficients'])
    errors.append(abs(float(replay(v,ids).sum())-full['raw_log_likelihood']))
    cases.append(('full',ids,full))
    assert max(errors)<1e-8,max(errors)
    assert abs(all_ll[ids].sum()-result['heldout']['hawkes_loglik'])<1e-8
    bb=np.array(m.bounds(p))
    for name,take,mod in cases:
        v=np.array(mod['coefficients']);fun=lambda z:m.objective(z,X[take],y[take],E[take],F[take])
        val,g=fun(v);num=approx_derivative(lambda z:fun(z)[0],v,method='3-point').ravel()
        err=float(np.max(np.abs(g-num)));pg=float(np.max(np.abs(v-np.clip(v-g,bb[:,0],bb[:,1]))))
        assert err<2e-4,(name,err)
        assert pg<1e-3,(name,pg)
        assert not mod['weight_bound_active']
        raw=m.raw_score(v,X[take],y[take],E[take],F[take]).sum()
        expected=.5*np.dot(v[1:p],v[1:p])+.5*100*np.dot(v[p:],v[p:])
        assert abs(val+raw-expected)<1e-9
        checks.append({'fit':name,'gradient_error':err,'projected_gradient_max':pg,
                       'negative_weights':int(np.sum(v[p:]<0))})
    # Signed readout must clip the sum, not each coordinate or each event.
    q=np.array([-2.,1.,0.]);event_parts=np.exp(-np.outer([0.,1.],1/m.SCALES))@q
    assert max(event_parts.sum(),0)!=np.maximum(event_parts,0).sum()
    assert max(q.sum(),0)!=np.maximum(q,0).sum()
    hashes=json.loads((m.ROOT/'input_integrity.json').read_text())
    for path,h in hashes.items():assert hashlib.sha256((m.OUT.parent/path).read_bytes()).hexdigest()==h,path
    manifest=json.loads((m.OUT/'odcv_full_experiment/source_manifest.json').read_text())
    for entry in manifest['files']:
        b=(m.OUT/'odcv_feasibility/sources'/entry['source']).read_bytes()
        assert hashlib.sha256(b).hexdigest()==entry['source_sha256']
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==entry['source_blob_sha']
    output={'status':'passed','filter_matches_direct_event_sum':True,'unit_jump_rescaling_verified':True,
            'same_frozen_design_masks_and_folds':True,'groups_disjoint':True,'clip_total_memory':True,
            'direct_Q_penalty_verified':True,'maximum_independent_loglik_error':max(errors),
            'fits':checks,'source_transcripts_verified':len(manifest['files']),
            'prior_files_unchanged':len(hashes),'interpretation':'Numerical checks establish local stationarity and implementation consistency, not a global optimum.'}
    m.dump('verification.json',output);print(json.dumps(output,indent=2))

if __name__=='__main__':main()
