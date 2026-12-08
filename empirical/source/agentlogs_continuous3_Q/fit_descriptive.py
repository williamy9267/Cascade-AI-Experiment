"""Select a penalty on direct Q by grouped CV, then fit all eligible data."""
import json
import fit_Q as m

def main():
    ss=m.prepare(json.loads((m.PREVIOUS/'eligible_sessions.json').read_text()))
    result=json.loads((m.ROOT/'results.json').read_text())
    groups=list(result['repository_fold_map']);im={g:i%3 for i,g in enumerate(groups)}
    scores={};fits={}
    for rho in m.RHOS:
        val=0.;fits[rho]=[]
        for j in range(3):
            tr=[s for s in ss if im[s['repo']]!=j];te=[s for s in ss if im[s['repo']]==j]
            if not tr or not te:continue
            mod=m.fit(tr,rho,1.,seed=20000+j,extra_starts=2)
            score=sum(m.score(s,mod) for s in te);val+=score
            fits[rho].append({'fold':j,'validation_loglik':score,'model':mod})
        scores[rho]=val;print('rho',rho,'validation',val,flush=True)
    rho=max(m.RHOS,key=lambda r:scores[r]);mod=m.fit(ss,rho,1.,seed=30000)
    m.dump('regularized_full_fit.json',{
        'purpose':'Separate grouped selection of a Q penalty for an all-data descriptive fit; not a new held-out test.',
        'selected_rho':rho,'validation_loglik':scores,'inner_fits':fits,'model':mod,
        'Q':mod['coef'][4:],'raw_loglik':sum(m.score(s,mod) for s in ss)})
    print('Selected rho',rho,'Q',mod['coef'][4:],flush=True)

if __name__=='__main__':main()
