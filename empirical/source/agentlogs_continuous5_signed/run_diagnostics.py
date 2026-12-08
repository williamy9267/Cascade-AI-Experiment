"""Reproduce coefficient-bound diagnostics and the regularized descriptive fit."""
import json
import fit_signed as m

def main():
    ss=m.prepare(json.loads((m.PREVIOUS/'eligible_sessions.json').read_text()))
    old=json.loads((m.ROOT/'results.json').read_text())
    warm=old['full_fit']['coef'];checks=[]
    for bound in [50.,100.]:
        m.BOUND=bound
        fit=m.fit(ss,0.,0.,seed=9999,warm_starts=[warm]);warm=fit['coef']
        checks.append({'bound':bound,'loglik':sum(m.score(s,fit) for s in ss),'fit':fit})
    m.dump('bound_diagnostic.json',{'purpose':'Numerical-bound diagnostic for unpenalized fit, not an additional held-out model comparison.',
                                  'reference_bound':10,'reference_loglik':old['full_loglik'],'checks':checks})
    m.BOUND=10.
    groups=list(old['repository_fold_map']);im={g:i%3 for i,g in enumerate(groups)}
    scores={};fits={}
    for rho in m.RHOS:
        val=0.;fits[rho]=[]
        for j in range(3):
            tr=[s for s in ss if im[s['repo']]!=j];te=[s for s in ss if im[s['repo']]==j]
            if not tr or not te:continue
            mod=m.fit(tr,rho,1.,seed=20000+j,extra_starts=2)
            score=sum(m.score(s,mod) for s in te);val+=score
            fits[rho].append({'fold':j,'validation_loglik':score,'model':mod})
        scores[rho]=val
    rho=max(m.RHOS,key=lambda r:scores[r]);mod=m.fit(ss,rho,1.,seed=30000)
    m.dump('regularized_full_fit.json',{
        'purpose':'Separate grouped selection of regularization for a stable all-data descriptive fit; this is not a new held-out test.',
        'selected_rho':rho,'validation_loglik':scores,'inner_fits':fits,'model':mod,
        'raw_loglik':sum(m.score(s,mod) for s in ss)})

if __name__=='__main__':main()
