"""X-only2016–2019 quality audit; never projects Y, later years or strategy outcomes."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from index_paths import ENHANCEMENT
from build_research_v2_features import FEATURE_NAMES,NEW_COLS,BASE_COLS
import build_research_v2_features as source
from build_final_quote_supervised_features import NAMES as BASE_NAMES

NAME='csi1000-research-v2-feature-quality-20261211-v1'
OUT=ENHANCEMENT/'analysis'/NAME
SRC=ENHANCEMENT/'data/csi1000-research-v2-features-20261211-v1'
PUB=ENHANCEMENT/'analysis'/SRC.name
SOURCE_SHA='ec4a175442f57aebb65f2e41acca50156c1d10ca57842e4694e8934caeb18224'
OLD_COVERAGE=ENHANCEMENT/'analysis/final-quote-supervised-features-20261210-v1/feature_coverage.csv'
YEARS=(2016,2017,2018,2019)
COLS=BASE_COLS+NEW_COLS
PROJECTION=['x_eligible',*COLS]
CORR_TOL=1e-12
AFFINE_TOL=1e-12
GROUP_ORDER=['Legacy18','DailyOHLC','TrendPosition','Activity','Distribution','Dependence']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def groups():
    result={k:'Legacy18' for k in BASE_COLS}
    for col,name in zip(NEW_COLS,FEATURE_NAMES):
        stem=name.rsplit('_',1)[0] if name.rsplit('_',1)[-1] in ['5','20','60'] else name
        if name in source.DAILY:g='DailyOHLC'
        elif stem in source.ROLLING[:5]:g='TrendPosition'
        elif stem in ['positive_fraction','return_skew']:g='Distribution'
        elif stem in ['gap_intraday_corr','return_lag_corr']:g='Dependence'
        else:g='Activity'
        result[col]=g
    assert set(result)==set(COLS)
    return result

def selected(frame,cols):
    if frame.x_eligible.isna().any():raise ValueError('Unknown X eligibility')
    a=frame.loc[frame.x_eligible.eq(True),cols].to_numpy(float)
    if not np.isfinite(a).all():raise ValueError('Eligible encodedX must be finite; do not silently drop rows')
    return a

def analyze(a,cols):
    if a.ndim!=2 or a.shape[1]!=len(cols) or len(a)<2 or not np.isfinite(a).all():raise ValueError('Finite2D X required')
    n=len(a);mean=a.mean(0);centered=a-mean;ss=np.einsum('ij,ij->j',centered,centered)
    sd=np.sqrt(ss/n);lo=a.min(0);hi=a.max(0);constant=lo==hi
    sd[constant]=0
    corr=np.full((len(cols),len(cols)),np.nan);good=~constant
    z=centered[:,good]/sd[good]
    corr[np.ix_(good,good)]=np.clip(z.T@z/n,-1,1)
    stats=pd.DataFrame(dict(feature=cols,n=n,mean=mean,std_ddof0=sd,minimum=lo,maximum=hi,
        encoded_zero_count=(a==0).sum(0),all_zero=(lo==0)&(hi==0),constant=constant))
    candidates=[];proof=[]
    for i in range(len(cols)):
        for j in range(i+1,len(cols)):
            r=corr[i,j]
            if not np.isfinite(r) or abs(r)<1-CORR_TOL:continue
            sign=1. if r>=0 else -1.;za=centered[:,i]/sd[i];zb=centered[:,j]/sd[j]
            residual=zb-sign*za;maximum=float(np.abs(residual).max())
            slope=sign*sd[j]/sd[i];intercept=mean[j]-slope*mean[i]
            verified=maximum<=AFFINE_TOL
            candidates.append(dict(feature_a=cols[i],feature_b=cols[j],pearson=float(r),n=n,sign=int(sign),
                normalized_max_abs_residual=maximum,affine_slope=float(slope),affine_intercept=float(intercept),
                raw_max_abs_residual=float(np.abs(a[:,j]-(intercept+slope*a[:,i])).max()),
                numerically_verified=verified,normalized_bitwise_equal=bool(np.array_equal(zb,sign*za))))
            if verified:
                ix=np.argsort(za,kind='stable')
                for q in [0.,.25,.5,.75,1.]:
                    k=ix[int(q*(n-1))]
                    proof.append(dict(feature_a=cols[i],feature_b=cols[j],n=n,a_order_fraction=q,
                                      normalized_a=float(za[k]),normalized_b=float(zb[k]),sign=int(sign),
                                      normalized_residual=float(residual[k]),all_rows_max_abs_residual=maximum))
    return stats,pd.DataFrame(corr,index=cols,columns=cols),candidates,proof

def family_correlations(corr,mapping):
    out=[]
    for ga in GROUP_ORDER:
        for gb in GROUP_ORDER:
            vals=[]
            for i,a in enumerate(corr.index):
                if mapping[a]!=ga:continue
                for j,b in enumerate(corr.columns):
                    if mapping[b]!=gb or (ga==gb and j<=i):continue
                    value=corr.loc[a,b]
                    if np.isfinite(value):vals.append(abs(value))
            out.append(dict(family_a=ga,family_b=gb,finite_pairs=len(vals),mean_abs_correlation=float(np.mean(vals)) if vals else np.nan))
    return pd.DataFrame(out)

def coverage_table(new,old,year_counts,mapping):
    rows=[]
    for year in YEARS:
        eligible=year_counts[year]['eligible'];base=old.loc[old.year.eq(year)].iloc[0]
        assert int(base.eligible)==eligible
        for c in BASE_COLS:
            finite=int(base[c]);assert 0<=finite<=eligible
            rows.append(dict(year=year,feature=c,family=mapping[c],eligible=eligible,finite=finite,missing=eligible-finite))
        for c,name in zip(NEW_COLS,FEATURE_NAMES):
            r=new.loc[new.year.eq(year)&new.feature.eq(name)]
            assert len(r)==1
            r=r.iloc[0];assert int(r.eligible)==eligible and int(r.finite)+int(r.missing)==eligible
            rows.append(dict(year=year,feature=c,family=mapping[c],eligible=eligible,finite=int(r.finite),missing=int(r.missing)))
    out=pd.DataFrame(rows);out['raw_coverage']=out.finite/out.eligible
    return out

def load_x():
    mf=json.loads((PUB/'manifest.json').read_text());assert sha(PUB/'manifest.json')==SOURCE_SHA
    parts=[];counts={};byyear={}
    for year in YEARS:
        relative=f'year={year}/part.parquet';path=SRC/relative
        assert sha(path)==mf['private_files_sha256'][relative]
        # Physical projection excludes all Y, security IDs, returns and later-year fields.
        frame=pq.ParquetFile(path).read(columns=PROJECTION).to_pandas()
        a=selected(frame,COLS);assert (np.abs(a)<=1+1e-12).all()
        counts[year]=dict(rows=len(frame),eligible=len(a),ineligible=len(frame)-len(a))
        parts.append(a);byyear[year]=a
    return np.concatenate(parts),byyear,counts

def prepare():
    if OUT.exists():raise FileExistsError('New immutable QA directory required')
    assert sha(PUB/'manifest.json')==SOURCE_SHA
    OUT.mkdir(parents=True,exist_ok=False)
    pins={str(p):sha(p) for p in [Path(__file__),Path(source.__file__),Path(__file__).parents[1]/'tests/test_research_v2_feature_quality.py',PUB/'manifest.json',PUB/'coverage.csv',OLD_COVERAGE,
        ENHANCEMENT/'analysis/csi1000-research-v2-protocol-20261211-v1/authorization.json',
        ENHANCEMENT/'analysis/csi1000-research-v2-protocol-20261211-v1/design-decisions.json']}
    put(OUT/'protocol.json',dict(purpose='Pure X quality,not feature selection or alpha evaluation',years=list(YEARS),projection=PROJECTION,
        source_manifest_sha256=SOURCE_SHA,source_pins=pins,families=groups(),family_order=GROUP_ORDER,
        correlation='Pooled Pearson of eligible,already date-ranked/neutral-zero encoded X; not raw-value correlation,not returnIC. No Y columns read.',
        normalization='Global eligible2016–2019 percolumn mean and populationSD(ddof0); constant correlations undefined',
        affine_candidates='abs(r)>=1-1e-12; full-row normalized residual<=1e-12; separately record bitwise equality; empirical input relation,not universal formula identity',
        raw_missing='Only pinned public newcoverage.csv and original18feature_coverage.csv; encoded0 is not a rawmissing flag',
        group_summary='Fixed semantic6groups; meanabs finite pairs,within-family excludes self,not clustered',
        strategy_outcomes_computed=False,labels_projected=False,reserved_partitions_opened=0))

def figures(family,coverage):
    matrix=family.pivot(index='family_a',columns='family_b',values='mean_abs_correlation').reindex(index=GROUP_ORDER,columns=GROUP_ORDER)
    labels=['Legacy18 (18)','Daily OHLC (7)','Trend / position (15)','Activity (21)','Distribution (6)','Dependence (6)']
    fig=Figure(figsize=(9.6,7.7),layout='constrained');FigureCanvasAgg(fig);a=fig.subplots()
    im=a.imshow(matrix.to_numpy(),vmin=0,vmax=1,cmap='YlGnBu')
    a.set_xticks(range(6),labels,rotation=35,ha='right');a.set_yticks(range(6),labels)
    for i in range(6):
        for j in range(6):
            v=matrix.iloc[i,j];a.text(j,i,'N/A' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',color='white' if v>.55 else '#163d48',fontsize=12,fontweight='bold')
    a.set_title('Six fixed input families / mean |rank-input Pearson r|\n2016–2019 eligibleX only; within-family excludes self',fontsize=14,pad=16)
    fig.colorbar(im,ax=a,shrink=.8,label='Mean absolute correlation')
    fig.savefig(OUT/'family_correlation.png',dpi=180)
    pooled=coverage.groupby('family')[['finite','eligible']].sum().reindex(GROUP_ORDER);rate=pooled.finite/pooled.eligible
    fig=Figure(figsize=(10.7,6.7),layout='constrained');FigureCanvasAgg(fig);a=fig.subplots();pos=np.arange(6)
    a.barh(pos,rate*100,color='#167d8d',height=.54,label='2016–2019 pooled raw-finite coverage')
    colors=['#b16518','#735aa2','#3078a8','#506864']
    for year,color in zip(YEARS,colors):
        v=coverage.loc[coverage.year.eq(year)].groupby('family')[['finite','eligible']].sum().reindex(GROUP_ORDER)
        a.scatter(v.finite/v.eligible*100,pos,s=32,color=color,label=str(year),zorder=3)
    for i,v in enumerate(rate):a.text(min(v*100+1,98.5),i,f'{v:.1%}',va='center',ha='left' if v<.95 else 'right',color='#103d47',fontweight='bold')
    a.set_yticks(pos,labels);a.invert_yaxis();a.set_xlim(0,106);a.set_xticks([0,20,40,60,80,100])
    a.set_xlabel('Raw finite observations / eligible feature slots (%)')
    a.set_title('Input coverage before neutral-zero encoding\nPublic coverage receipts only / no Y screening',fontsize=14,pad=14)
    a.grid(axis='x',alpha=.17);a.set_axisbelow(True);a.legend(loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=9,ncol=3)
    fig.savefig(OUT/'family_coverage.png',dpi=180)

def build():
    p=json.loads((OUT/'protocol.json').read_text())
    if (OUT/'attempt.json').exists():raise FileExistsError('QA already attempted')
    for name,h in p['source_pins'].items():assert sha(Path(name))==h,name
    put(OUT/'attempt.json',dict(source_sha256=sha(Path(__file__)),labels_read=False))
    a,byyear,counts=load_x();mapping=groups();stats,corr,candidates,proof=analyze(a,COLS)
    stats['family']=stats.feature.map(mapping);stats['formula_name']=stats.feature.map(dict(zip(BASE_COLS,BASE_NAMES))|dict(zip(NEW_COLS,FEATURE_NAMES)))
    stats.to_csv(OUT/'feature_statistics.csv',index=False);corr.to_csv(OUT/'correlation_pooled.csv',index_label='feature')
    yearly=[]
    for year,x in byyear.items():
        _,c,_,_=analyze(x,COLS);long=c.rename_axis('feature_a').reset_index().melt(id_vars='feature_a',var_name='feature_b',value_name='correlation');long.insert(0,'year',year);yearly.append(long)
    pd.concat(yearly,ignore_index=True).to_csv(OUT/'correlations_by_year.csv',index=False)
    fields=['feature_a','feature_b','pearson','n','sign','normalized_max_abs_residual','affine_slope','affine_intercept','raw_max_abs_residual','numerically_verified','normalized_bitwise_equal']
    pd.DataFrame(candidates,columns=fields).to_csv(OUT/'affine_candidates.csv',index=False)
    pf=['feature_a','feature_b','n','a_order_fraction','normalized_a','normalized_b','sign','normalized_residual','all_rows_max_abs_residual']
    pd.DataFrame(proof,columns=pf).to_csv(OUT/'normalized_relation_proof.csv',index=False)
    family=family_correlations(corr,mapping);family.to_csv(OUT/'family_correlations.csv',index=False)
    coverage=coverage_table(pd.read_csv(PUB/'coverage.csv'),pd.read_csv(OLD_COVERAGE),counts,mapping)
    coverage.to_csv(OUT/'raw_coverage.csv',index=False);figures(family,coverage)
    summary=dict(eligible_rows=len(a),rows_by_year={str(k):v for k,v in counts.items()},features=len(COLS),
        all_zero_columns=stats.loc[stats.all_zero,'feature'].tolist(),constant_columns=stats.loc[stats.constant,'feature'].tolist(),
        correlation_candidate_pairs=len(candidates),numerically_verified_affine_pairs=sum(x['numerically_verified'] for x in candidates),
        bitwise_normalized_pairs=sum(x['normalized_bitwise_equal'] for x in candidates),
        x_eligible_only=True,labels_read=False,strategy_outcomes_computed=False,reserved_partitions_opened=0,
        interpretation='No feature removed or selected. Missing-neutral0 can induce correlation. Numerical affine relation on this sample is not a universal economic/formula identity.')
    put(OUT/'summary.json',summary)
    put(OUT/'manifest.json',dict(passed=True,source_manifest_sha256=SOURCE_SHA,source_code_sha256=sha(Path(__file__)),
        strategy_outcomes_computed=False,labels_read=False,files_sha256={f.name:sha(f) for f in OUT.iterdir() if f.is_file() and f.name!='manifest.json'}))
    print(json.dumps(summary,indent=2),flush=True)

def check_public():
    m=json.loads((OUT/'manifest.json').read_text())
    for name,h in m['files_sha256'].items():assert sha(OUT/name)==h,name
    corr=pd.read_csv(OUT/'correlation_pooled.csv',index_col=0,float_precision='round_trip')
    np.testing.assert_allclose(corr,corr.T,rtol=1e-12,atol=1e-12,equal_nan=True)
    expected=family_correlations(corr,groups());saved=pd.read_csv(OUT/'family_correlations.csv')
    pd.testing.assert_frame_equal(expected,saved,check_exact=False,rtol=1e-12,atol=1e-12)
    coverage=pd.read_csv(OUT/'raw_coverage.csv');assert (coverage.finite+coverage.missing).equals(coverage.eligible)
    stats=pd.read_csv(OUT/'feature_statistics.csv');summary=json.loads((OUT/'summary.json').read_text())
    assert stats.loc[stats.constant,'feature'].tolist()==summary['constant_columns']
    assert stats.loc[stats.all_zero,'feature'].tolist()==summary['all_zero_columns']
    proof=pd.read_csv(OUT/'affine_candidates.csv');assert int(proof.numerically_verified.sum())==summary['numerically_verified_affine_pairs']
    print('PUBLIC CHECK PASS (aggregates only; does not claim public reconstruction of rawX)',flush=True)

def check_private():
    check_public();a,_,_=load_x()
    # Separate pandas correlation implementation validates all73x73 against published NumPy output.
    independent=pd.DataFrame(a,columns=COLS).corr();saved=pd.read_csv(OUT/'correlation_pooled.csv',index_col=0,float_precision='round_trip')
    np.testing.assert_allclose(independent,saved,rtol=1e-12,atol=1e-12,equal_nan=True)
    print('PRIVATE X-ONLY CHECK PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','build','check-public','check-private']:g.add_argument('--'+name,action='store_true')
    a=p.parse_args();(prepare if a.prepare else build if a.build else check_private if a.check_private else check_public)()
