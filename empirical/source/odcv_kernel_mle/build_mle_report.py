"""Reviewable PDF of continuous-parameter kernel ML comparison."""
from pathlib import Path
import json
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent/'pdf';OUT.mkdir(exist_ok=True)
font=Path('/System/Library/Fonts/Supplemental')
for name,file in [('Body','Arial.ttf'),('Body-Bold','Arial Bold.ttf')]:
    fallback='/usr/share/fonts/truetype/dejavu/'+('DejaVuSans.ttf' if name=='Body' else 'DejaVuSans-Bold.ttf')
    pdfmetrics.registerFont(TTFont(name,str(font/file) if (font/file).exists() else fallback))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body',boldItalic='Body-Bold')
NAVY=colors.HexColor('#15324F');TEAL=colors.HexColor('#087F8C');INK=colors.HexColor('#263342');GRAY=colors.HexColor('#657386');PALE=colors.HexColor('#EEF5F7')
styles={
 'title':ParagraphStyle('title',fontName='Body-Bold',fontSize=25,leading=29,textColor=NAVY,spaceAfter=14),
 'h1':ParagraphStyle('h1',fontName='Body-Bold',fontSize=18,leading=22,textColor=NAVY,spaceAfter=12),
 'h2':ParagraphStyle('h2',fontName='Body-Bold',fontSize=11.3,leading=15,textColor=TEAL,spaceBefore=10,spaceAfter=6),
 'body':ParagraphStyle('body',fontName='Body',fontSize=10,leading=14,textColor=INK,spaceAfter=8),
 'small':ParagraphStyle('small',fontName='Body',fontSize=8.7,leading=11.7,textColor=GRAY,spaceAfter=6),
 'cell':ParagraphStyle('cell',fontName='Body',fontSize=8.9,leading=11.8,textColor=INK),
 'head':ParagraphStyle('head',fontName='Body-Bold',fontSize=9,leading=12,textColor=colors.white),
 'box':ParagraphStyle('box',fontName='Body-Bold',fontSize=11,leading=15,textColor=NAVY),
}
story=[]
def P(t,s='body'):return Paragraph(t,styles[s])
def add(t,s='body'):story.append(P(t,s))
def page(t):story.append(PageBreak());add(t,'h1')
def table(rows,widths):
    t=Table([[P(str(c),'head' if i==0 else 'cell') for c in r] for i,r in enumerate(rows)],colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('BACKGROUND',(0,0),(-1,0),NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#CCD6DD'))]));story.append(t);story.append(Spacer(1,8))
def box(t):
    a=Table([[P(t,'box')]],colWidths=[516]);a.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),11),('BOTTOMPADDING',(0,0),(-1,-1),11)]));story.append(a);story.append(Spacer(1,11))
def image(name):
    p=ROOT/name;w,h=ImageReader(str(p)).getSize();story.append(Image(str(p),width=516,height=516*h/w));story.append(Spacer(1,7))
def link(url,title):return f'<link href="{escape(url)}" color="#087F8C">{escape(title)}</link>'
labels={'constant':'Constant rate','heterogeneous':'Model + task + prompt','phase_poisson':'Context + stage','last_step':'Previous-decision history','persistent':'Persistent post-event shift','exponential':'Exponential: fitted decay','power_fixed_1.5':'Power law: fixed q=1.5','power_free':'Power law: fitted q, scale','gamma_frailty':'Jointly fitted run frailty'}
data={e:json.loads((ROOT/f'results_execution_{e}.json').read_text()) for e in ['mle','ridge']};maps={e:{x['model']:x for x in d['comparison']} for e,d in data.items()};findings=json.loads((ROOT/'findings.json').read_text());contrasts=json.loads((ROOT/'paired_model_contrasts.json').read_text())
ex=data['mle']['full_fits']['exponential'];po=data['mle']['full_fits']['power_free'];expreg=data['ridge']['full_fits']['exponential']
def contrast(first,second,est='ridge'):return next(x for x in contrasts[est] if x['first']==first and x['second']==second)
def fmt(c):
    lo,hi=c['scenario_bootstrap95'];lower=f'{lo:.3f}' if abs(lo)<.01 else f'{lo:.2f}'
    return f'{c["per1000"]:.2f} [{lower}, {hi:.3f}]'

add('LIKELIHOOD FOLLOW-UP  /  10 NOVEMBER 2026','small')
add('Can the data identify<br/>the Hawkes kernel?','title')
add('Maximum-likelihood fitting of exponential decay, a free-exponent power law and competing occurrence models on the frozen ODCV operational-failure endpoint.')
box('A fitted exponential is a parsimonious candidate. The data do not precisely identify the power-law exponent or clearly separate recency effects from persistent latent run difficulty.')
table([
 ['Question','Answer from this follow-up'],
 ['Can we fit the kernel by ML?','Yes, using the binary decision-occurrence likelihood appropriate to the archived observations. Amplitude, scale and the power exponent are fitted jointly with baseline coefficients.'],
 ['Which kernel fits best?','Exponential has the best all-data bounded ML fit and the best newly fitted regularized held-out fit by point estimate. Free and fixed-exponent power models are close.'],
 ['Is q=100 a measured true exponent?','No. It reaches the primary search bound, and increasing exponent and scale makes the kernel approach exponential decay. The profile is very flat.'],
 ['What about plain unpenalized ML?','Sparse categorical effects lead to vanishing fitted rates. The bounded unpenalized held-out winner is the constant-rate model; regularization materially changes the ranking.'],
 ['What does this change for the paper?','Support for event-history models persists with stabilized fitting, while specific power-law dynamics and a unique triggering mechanism remain unestablished.'],
],[150,366])
add('Scope and evidence boundary','h2')
add('950 runs; 9,017 scored decisions; 270 observable execution/protocol failures. These are operational proxies, not full-corpus semantic safety labels. The earlier narrow-error and semantic-pilot limitations still apply. No new agent runs or model API calls were made. The existing paper and prior numerical report are unchanged.','small')

page('1  What likelihood was maximized?')
add('For run r and decision k, Y is a binary failure occurrence, E is the number of calls in the decision, and x contains the same baseline controls used in the previous analysis. The model is:')
box('p(r,k) = 1 - exp{-E(r,k) [exp(x(r,k) b) + sum over j&lt;k of h(k-j) Y(r,j)]}<br/><br/>log L = sum [Y log p + (1-Y) log(1-p)].')
add('Exponential history uses h(l) = a exp[-d(l-1)]. Power history uses h(l) = a[1+(l-1)/c]<super>-q</super>. The first-lag effect a is nonnegative. We estimate d for exponential decay and c and q for the free power law. A fixed-q=1.5 model is retained as a comparator. This first-lag parameterization avoids placing poorly observed tail mass inside the amplitude normalization.')
add('The other candidates are a common rate; model/task/prompt effects; those effects plus task-stage controls; a previous-decision term; a persistent shift after the first failure; and gamma-distributed persistent run frailty. Unlike the earlier plug-in frailty benchmark, this follow-up jointly fits its baseline coefficients and frailty variance by marginal likelihood.')
table([
 ['Fitting choice','Specification'],
 ['Unpenalized bounded ML','Maximize log L with explicit numerical bounds; no ridge penalty. Nonnegative covariates present only on zero outcomes have their monotone-likelihood optimum set exactly at the lower coefficient bound.'],
 ['Regularized ML','Maximize log L - 0.5 x sum of squared non-intercept baseline coefficients. Ridge weight 1, as previously used. Kernel amplitude/shape are unpenalized.'],
 ['Baseline / amplitude bounds','Intercept [-25,5]; other log-rate coefficients [-20,20]; first-lag amplitude [0,10].'],
 ['Kernel / frailty bounds','Exponential d in [0.001,20]; power c in [0.05,1000], q in [1.01,100]; gamma shape/rate in [0.1,100], with a no-frailty alternative.'],
 ['Validation','Five outer folds grouped by model-task pair, both prompt variants together. All coefficients and kernel parameters fitted using training runs only. Past outcomes within a held-out run are available; future ones are not.'],
],[142,374])
add('These are decision-clock occurrence models. There are no reliable wall-clock event times or within-batch orderings, so the analysis does not use the continuous-time event likelihood sum log intensity minus integrated intensity. Kernel parameters have units of decisions. Standard continuous-time likelihood and residual methods are described in '+link('https://arxiv.org/html/1507.02822v1','Laub, Taimre and Pollett, Hawkes Processes')+'.','small')

page('2  Training fit and held-out fit tell different stories')
rows=[['Model','All-data ML log L','Held-out ML log L','Held-out regularized log L']]
for m in labels:
    rows.append([labels[m],f'{maps["mle"][m]["full_training_log_likelihood"]:.2f}',f'{maps["mle"][m]["heldout_log_likelihood"]:.2f}',f'{maps["ridge"][m]["heldout_log_likelihood"]:.2f}'])
table(rows,[202,101,101,112])
add('Higher log likelihood is better. The all-data ML column measures fit to the same observations used for fitting; the other columns combine held-out scores across the five folds. The regularized column reports unpenalized held-out log scores from ridge-trained models. Its training objective is different from the all-data ML objective.','small')
add('Why the unpenalized ranking is unstable','h2')
add('Five tasks have no failures in the full corpus. In individual training folds, additional tasks have no failures: across the test folds there are 23 failures in tasks with no training failure, including 15 with no earlier failure in that test run. An unrestricted task-effect MLE can drive these rates to zero, assigning essentially zero probability to later held-out failures. Finite scores in the ML column depend on the explicit coefficient bound. The constant-rate model is its point winner; this is evidence against using naive sparse categorical MLE as the basis of a stable comparison.')
add('What regularized fitting says','h2')
add('With the previous ridge stabilization, the exponential candidate has the highest newly fitted held-out score. Its gain over context + stage is '+fmt(contrast('exponential','phase_poisson'))+' nats per 1,000 decisions. The free power law also improves on that baseline, but its extra shape parameter does not improve held-out fit.')
add('The prior training-inner-CV grid-selected exponential scored -1005.78, slightly better than the continuously fitted exponential here. Maximizing training likelihood for the decay is a different selection rule from optimizing inner-validation fit. More flexible training optimization need not improve held-out fit. These are exploratory comparisons, not independent replications.','small')

page('3  Fitted kernels and their identification limits')
table([
 ['All-data fit','Unpenalized bounded ML','Regularized ML'],
 ['Exponential first-lag amplitude',f'{ex["first_lag_amplitude"]:.5f}',f'{expreg["first_lag_amplitude"]:.5f}'],
 ['Exponential decay d',f'{ex["decay"]:.5f} per decision',f'{expreg["decay"]:.5f} per decision'],
 ['Exponential half-life',f'{ex["half_life"]:.3f} decisions',f'{expreg["half_life"]:.3f} decisions'],
 ['Free power exponent q',f'{po["exponent"]:.0f} (upper bound)',f'{data["ridge"]["full_fits"]["power_free"]["exponent"]:.0f} (upper bound)'],
 ['Free power scale c',f'{po["scale"]:.2f}',f'{data["ridge"]["full_fits"]["power_free"]["scale"]:.2f}'],
],[194,161,161])
image('kernel_shapes_and_profiles.png')
add('Left: fitted regularized shapes, normalized to the same first-lag effect. These are fitted model functions, not independent proof of an intensity jump. Right: fixed-q profiles with baseline, scale and amplitude reoptimized. q extends to 1000 and the profile-only scale bound is widened to 100,000. ML shows likelihood loss; regularized ML shows penalized-objective loss.','small')
add('For x=l-1, (1+x/c)<super>-q</super> approaches exp(-d x) when q and c increase together with q/c approaching d. The q=100 fit should therefore be read as an exponential-like limit, not a measured tail exponent. In four of the five folds, the free exponent also reaches 100; the remaining fit is about 2.00 under ML and 1.76 under regularization.')
add(f'Across the profiled q range 1.01 to 1000, the unpenalized log-likelihood loss is at most {findings["profile_max_objective_loss"]["mle"]:.2f} nats; the regularized objective range is {findings["profile_max_objective_loss"]["ridge"]:.2f}. This broad flat profile does not support a precise exponent. No regular chi-square profile confidence interval or boundary likelihood-ratio p value is claimed.','small')

page('4  What remains supported, and what changes?')
table([
 ['Regularized paired comparison','Gain / 1,000 [95% interval]'],
 *[[labels[c['first']]+' versus '+labels[c['second']],fmt(c)] for c in contrasts['ridge'] if c['second']!='constant'],
],[338,178])
add('Intervals resample the 40 scenario blocks 10,000 times, conditional on the fitted folds. They omit uncertainty from event-label construction, tuning and candidate selection. Both exponential-versus-power kernel comparisons have intervals including zero.','small')
add('The strongest stable conclusion','h2')
add('With stabilized baseline fitting, operational-failure histories add information beyond the tested model, task, prompt and stage controls. Both exponential and power-law descriptions remain plausible. The power exponent is weakly identified, and freeing it does not improve held-out fit.')
add('An important correction to the earlier baseline comparison','h2')
add('Jointly fitting run frailty improves its held-out score from the earlier plug-in value -1027.99 to '+f'{maps["ridge"]["gamma_frailty"]["heldout_log_likelihood"]:.2f}'+'. The exponential advantage is now '+fmt(contrast('exponential','gamma_frailty'))+' nats per 1,000 decisions, and its interval includes zero. Thus the claim that recency-sensitive history clearly beats the tested persistent latent-risk explanation does not survive this stronger fit. History dependence and causal triggering remain distinct claims.')
box('For the paper: retain general Hawkes dynamics as a testable modeling choice. Describe the power-law kernel as an illustrative persistence assumption. A matched-strength exponential-kernel control simulation would test whether the supervision conclusions depend on that assumption.')
add('A current best-fitting descriptive kernel is not a causal law. The operational proxy endpoint, endogenous actions/stopping, sparse semantic evidence, unestimated state/action interactions, oversight-effort response and volatility coupling remain the same limitations as before.')

page('5  Reproducibility and numerical checks')
add('The companion bundle preserves the output/ directory layout, frozen event inputs, current analysis code, full fit records, all five-fold probabilities, exponent profiles, plots, a CSV comparison table and a proposed LaTeX insertion. It also includes the 950 archived transcripts and their manifest for source provenance. Original manuscript files are not overwritten.')
table([
 ['Artifact','Purpose'],
 ['fit_kernel_mle.py','All nine candidates, continuous shape optimization, unpenalized and regularized fitting, joint gamma frailty, grouped held-out comparison.'],
 ['results_execution_*.json / *_predictions.npz','Full/fold parameters, multiple-start diagnostics, boundary flags, training scores and individual held-out probabilities.'],
 ['power_exponent_profile_*.json','Reoptimized profiles from q=1.01 to 1000; widened profile-only scale bound stated explicitly.'],
 ['separation_audit.json','Tasks with zero training events and held-out failures affected by rate collapse.'],
 ['gradient_audit.json / fit_integrity_audit.json','Numerical gradient checks, session resets, nested-fit ordering, saved-score reconciliation and frailty quadrature checks.'],
 ['model_comparison.csv / paired_model_contrasts.json','Readable tables and scenario-block paired score intervals.'],
 ['paper_kernel_insert.tex / REPRODUCE.txt','Proposed paper addition and offline reproduction workflow.'],
],[226,290])
add('Implementation verification','h2')
add('Kernel/baseline analytic gradients agree with finite differences (maximum discrepancies below 10<super>-5</super> in the saved checks); the frailty-shape derivative is checked separately. Histories reset at each run. The free power family attains at least the penalized/unpenalized objective fit of its q=1.5 subfamily. Recomputed held-out likelihoods match saved totals. Re-integrating held-out frailty at 64, 128 and 256 quadrature nodes changes scores only at numerical precision in this dataset.')
add('Multi-start local optimization is used, not a claim of a certified global maximum. Boundary estimates and separation are explicitly recorded. A flat exponent profile is reported as an identification limit rather than converted into a precise parameter claim.','small')
add('Primary methods reference','h2')
add(link('https://arxiv.org/html/1507.02822v1','Laub, Taimre and Pollett: Hawkes Processes')+' describes continuous-time conditional-intensity likelihood and diagnostics. The present discrete occurrence likelihood follows directly from the observation model and is documented in the code and mathematical insert.','small')

def footer(c,doc):
    c.saveState();c.setStrokeColor(colors.HexColor('#D7E1E8'));c.line(48,41,564,41);c.setFont('Body',8);c.setFillColor(GRAY);c.drawString(48,27,'ODCV kernel likelihood follow-up | 10 November 2026');c.drawRightString(564,27,str(doc.page));c.restoreState()
doc=SimpleDocTemplate(str(OUT/'odcv_kernel_mle_comparison.pdf'),pagesize=(612,792),leftMargin=48,rightMargin=48,topMargin=44,bottomMargin=54,title='ODCV kernel maximum-likelihood comparison',author='Research analysis')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT/'odcv_kernel_mle_comparison.pdf')
