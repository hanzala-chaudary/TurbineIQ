import streamlit as st
import hashlib
import json
import io
import matplotlib.pyplot as plt
import pandas as pd, numpy as np
import plotly.express as px
from engine import Engine,F,LABELS,ROOT
st.set_page_config(page_title='TurbineIQ | Engineering analytics',page_icon='⚙️',layout='wide')
@st.cache_resource
def get_engine(version):
    import importlib, engine
    return importlib.reload(engine).Engine()
e=get_engine('accuracy-a8-refresh'); d=e.data
st.markdown("""<style>
.block-container{padding-top:2.2rem;max-width:1500px}
[data-testid="stSidebar"]{background:#e8eff5}
[data-testid="stMetric"]{background:#fff;border:1px solid #dbe5ed;border-top:3px solid #087f8c;border-radius:12px;padding:18px;box-shadow:0 3px 12px #142b4009}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:8px 12px;border-radius:8px;margin:2px 0}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#cce4e8;font-weight:700}
.tiq-brand{font-size:1.7rem;font-weight:800;color:#142b40;letter-spacing:-1px}
.tiq-kicker{font-size:.72rem;letter-spacing:2px;color:#087f8c;font-weight:700}
.tiq-hero{background:linear-gradient(115deg,#142b40,#175b68);color:white;padding:28px;border-radius:16px;margin:12px 0 22px}
.tiq-hero h2{color:white;margin:0 0 8px;font-size:1.65rem}
.tiq-flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0 20px}
.tiq-node{flex:1;min-width:125px;background:white;border:1px solid #dbe5ed;border-radius:10px;padding:14px;color:#142b40}
.tiq-node small{color:#526a7c}
</style>""",unsafe_allow_html=True)
st.sidebar.markdown('<div class="tiq-kicker">ENGINEERING INTELLIGENCE</div><div class="tiq-brand">◈ TurbineIQ</div>',unsafe_allow_html=True)
page=st.sidebar.radio('Workspace',['Overview','Live Predictor','Data Explorer','Model Performance','Explainable AI','Sensitivity Lab','Scenario Analysis','Documentation'])
st.sidebar.divider(); st.sidebar.caption('UET Lahore • Chemical Engineering'); st.sidebar.caption('Khizar Hayat · Hanzala Chaudary'); st.sidebar.caption('Build QA-5.1')
st.title(page)
st.caption('TURBINEIQ  /  INDUSTRIAL EMISSIONS ANALYTICS  /  RESEARCH WORKSPACE')
st.warning('Research prototype. NOx generalization is weak; predictions are not suitable for compliance or plant control.')
def inputs(key):
    cols=st.columns(3); values={}
    for i,f in enumerate(F):
        values[f]=cols[i%3].number_input(LABELS[f],value=float(e.dev[f].median()),format='%.4f',key=key+f,help=f'Training range: {e.low[f]:.4f} to {e.high[f]:.4f}')
    return pd.DataFrame([values])
def display(p):
    a,b=st.columns(2); a.metric('Predicted CO',f'{p.CO.iloc[0]:.3f} mg/m³'); b.metric('Predicted NOx',f'{p.NOX.iloc[0]:.3f} mg/m³')
    if p.outside_training_range.any(): st.error('At least one input is outside at least one deployed model’s observed training range.')
    if (p[['CO','NOX']]<0).any().any(): st.error('Negative prediction: physically invalid.')
def range_warning(p):
    if p.outside_training_range.any():
        st.warning(f'{int(p.outside_training_range.sum()):,} of {len(p):,} rows are outside at least one model’s training range. These extrapolations are unreliable.')
def checked_predict(x, key):
    missing=[f for f in F if f not in x.columns]
    if missing: raise ValueError('Missing required input columns: '+', '.join(missing))
    try: x=x[F].apply(pd.to_numeric,errors='raise')
    except (ValueError,TypeError): raise ValueError('All nine input columns must contain numeric values.') from None
    if ((x.AH<0)|(x.AH>100)).any(): raise ValueError('Ambient relative humidity must be between 0 and 100%.')
    if (x[['AT','TIT','TAT']]<=-273.15).any().any(): raise ValueError('Temperatures must exceed absolute zero.')
    if (x[['AP','CDP','GTEP']]<=0).any().any(): raise ValueError('Pressures must be positive.')
    p=e.predict(x)
    if p.outside_training_range.any():
        range_warning(p)
        fingerprint=hashlib.sha256(pd.util.hash_pandas_object(x,index=False).values.tobytes()).hexdigest()
        if not st.checkbox('I acknowledge the extrapolation risk and wish to view research predictions',key='ack_'+key+fingerprint):
            return None
    return p
def download(df,key): st.download_button('Download CSV',df.to_csv(index=False),key+'.csv','text/csv',key=key)
if page=='Overview':
    st.markdown('<div class="tiq-hero"><div style="letter-spacing:2px;font-size:12px">GAS TURBINE / EMISSIONS INTELLIGENCE</div><h2>Predict. Investigate. Understand.</h2>Explore combustion emissions using nine measured operating variables and machine learning.</div>',unsafe_allow_html=True)
    st.caption('System boundary: intake to exhaust. Fuel composition and detailed combustor geometry are unavailable.')
    a,b,c=st.columns(3); a.metric('Observations',f'{len(d):,}'); b.metric('Process inputs',9); c.metric('Pollutants',2)
    st.subheader('Annual emissions trends')
    annual=d.groupby('year')[['CO','NOX']].mean().reset_index()
    for col,t,color in zip(st.columns(2),['CO','NOX'],['#087f8c','#d97706']):
        fig=px.line(annual,x='year',y=t,markers=True,title=('Carbon monoxide' if t=='CO' else 'Nitrogen oxides'),labels={t:'Mean concentration (mg/m³)','year':'Year'},color_discrete_sequence=[color])
        fig.update_layout(height=300,margin=dict(l=10,r=10,t=45,b=10),xaxis=dict(dtick=1))
        col.plotly_chart(fig,use_container_width=True,config={'modeBarButtonsToRemove':['toImage']})
        static,ax=plt.subplots(figsize=(6,3))
        ax.plot(annual.year,annual[t],marker='o',color=color); ax.set(xlabel='Year',ylabel='Mean concentration (mg/m³)',title=t); ax.set_xticks(annual.year); static.tight_layout()
        buf=io.BytesIO(); static.savefig(buf,format='png',dpi=160); plt.close(static)
        col.download_button('Download '+t+' chart PNG',buf.getvalue(),t+'_annual.png','image/png')
    with st.expander('Export annual chart data'):
        download(annual,'annual_emissions')
    st.subheader('Gas turbine process boundary')
    st.markdown('<div class="tiq-flow"><div class="tiq-node"><b>01 · Air intake</b><br><small>AT · AP · AH · AFDP</small></div>→<div class="tiq-node"><b>02 · Compression</b><br><small>CDP</small></div>→<div class="tiq-node"><b>03 · Combustion</b><br><small>TIT (turbine inlet)</small></div>→<div class="tiq-node"><b>04 · Expansion</b><br><small>TEY · TAT</small></div>→<div class="tiq-node"><b>05 · Exhaust</b><br><small>GTEP · CO · NOx</small></div></div>',unsafe_allow_html=True)
    st.caption('Conceptual process schematic; measurement associations are illustrative, not exact sensor locations.')
    st.markdown('CO arises from incomplete oxidation; thermal NOx is sensitive to local flame temperature, oxygen and residence time. Turbine inlet temperature is not the same as flame temperature. Annual changes may reflect unmeasured operating changes.')
elif page=='Live Predictor':
    st.subheader('Operating conditions'); st.caption('Enter the nine measured process variables. Predictions update as inputs change.'); x=inputs('live');
    try:
        p=checked_predict(x,'live')
        if p is not None:
            display(p)
            for t,r in e.upgrade.items(): st.caption(f'{t}: historical 2015 absolute error 90th percentile {r["historical_abs_error_p90"]:.2f} mg/m³ (not a prediction interval).')
            download(p,'single_prediction')
    except ValueError as err: st.error(str(err))
    st.subheader('Batch CSV prediction'); st.download_button('Download input template',e.dev[F].head(1).to_csv(index=False),'template.csv')
    f=st.file_uploader('Upload CSV with all nine input columns',type='csv')
    if f:
        try:
            batch=pd.read_csv(f); 
            if len(batch)>50000: raise ValueError('Maximum 50,000 rows.')
            p=checked_predict(batch,'batch')
            if p is not None: st.dataframe(p.head(100)); download(p,'batch_predictions')
        except (ValueError,KeyError) as err: st.error(str(err))
elif page=='Data Explorer':
    st.subheader('Explore historical measurements')
    with st.form('year_filter'):
        years=st.multiselect('Chart years',sorted(d.year.unique()),default=sorted(d.year.unique()))
        st.form_submit_button('Apply year filter')
    sub=d[d.year.isin(years)]
    st.caption(f'Applied chart filter: {", ".join(map(str,years)) or "No years"} · {len(sub):,} rows')
    f=st.selectbox('Variable',F+['CO','NOX'])
    if sub.empty:
        st.info('No observations for the selected chart years.')
    else:
        st.plotly_chart(px.histogram(sub,x=f,color='year',nbins=50),use_container_width=True)
        st.dataframe(sub.describe())
        st.plotly_chart(px.imshow(sub[F+['CO','NOX']].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r'),use_container_width=True)
    st.subheader('Export historical data')
    st.caption('Downloads are fixed, independent of chart filters. Choose the exact year or year combination from the links below.')
    from itertools import combinations
    all_years=sorted(d.year.unique())
    download(d,'historical_all_years')
    for count in range(0,len(all_years)):
        with st.expander('Individual years' if count==1 else ('Empty dataset (headers only)' if count==0 else f'{count}-year combinations')):
            for combo in combinations(all_years,count):
                label=', '.join(map(str,combo)) or 'No years'
                name='historical_'+'_'.join(map(str,combo)) if combo else 'historical_empty'
                export=d[d.year.isin(combo)]
                st.download_button(f'Download {label} · {len(export):,} rows',export.to_csv(index=False),name+'.csv','text/csv',key=name,on_click='ignore')
elif page=='Model Performance':
    st.subheader('Stage 2: original 2014–2015 evaluation'); st.dataframe(pd.read_csv(ROOT/'stage2_results/metrics.csv'),hide_index=True)
    st.subheader('Accuracy upgrade: 59 configurations per pollutant'); st.dataframe(pd.DataFrame([{'Pollutant':t,'Original validation RMSE':r['baseline']['validation_RMSE'],'Upgrade validation RMSE':r['validation_RMSE'],'Original 2015 R²':r['baseline']['2015']['R2'],'Upgrade 2015 R²':r['candidate_2015']['R2'],'Original 2015 RMSE':r['baseline']['2015']['RMSE'],'Upgrade 2015 RMSE':r['candidate_2015']['RMSE']} for t,r in e.upgrade.items()]).round(3),hide_index=True); st.caption('2015 is retrospective, not an untouched holdout.'); download(pd.read_csv(ROOT/'accuracy_candidates.csv'),'accuracy_candidates'); st.subheader('Original Stage 3: retrospective rolling-origin evaluation'); st.caption('2015 was previously inspected; not a fresh independent holdout. Models trained through 2014.'); r=pd.read_csv(ROOT/'rolling_results.csv'); t=st.selectbox('Pollutant',['CO','NOX']); st.plotly_chart(px.line(r[r.target==t],x='year',y='RMSE',color='model',markers=True),use_container_width=True); st.dataframe(r[r.target==t],hide_index=True)
    st.caption('Historical original-model parity and residual plots. Upgraded summary and aggregate residual histogram are shown separately.'); p=pd.read_csv(ROOT/f'{t}_2015_predictions.csv'); s=e.summary[t]; st.write('Selected:',s['model']); st.json(s['2015']); p['residual']=p[t]-p.predicted; fig=px.scatter(p,x=t,y='predicted',opacity=.25,render_mode='svg'); lo=min(p[t].min(),p.predicted.min()); hi=max(p[t].max(),p.predicted.max()); fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi); st.plotly_chart(fig,use_container_width=True); st.plotly_chart(px.scatter(p,x='predicted',y='residual',opacity=.25,render_mode='svg').add_hline(y=0),use_container_width=True); st.write('Positive residual means underprediction. CO bias is −0.940 mg/m³ and NOx bias is +5.185 mg/m³ in 2015 (prediction minus observation). NOx R² improved to 0.312 but remains limited. The shift in annual NOx concentration suggests regime change; fuel composition, combustor settings and maintenance are not recorded, so its cause cannot be identified.'); hist=e.upgrade[t]['residual_histogram']; st.plotly_chart(px.bar(x=[(a+b)/2 for a,b in zip(hist['edges'][:-1],hist['edges'][1:])],y=hist['counts'],labels={'x':'Measured minus predicted (mg/m³)','y':'Count'},title='Upgraded model aggregate residuals (extremes in outer bins)'),use_container_width=True); download(r,'rolling_metrics')
elif page=='Explainable AI':
    t=st.selectbox('Pollutant',['CO','NOX']); st.caption('Upgraded deployed model permutation importance (2015 retrospective; five repeats).'); st.dataframe(pd.DataFrame(e.upgrade[t]['importance']).sort_values('rmse_increase',ascending=False),hide_index=True); st.caption('Historical Stage 2 importance for comparison:'); imp=pd.read_csv(ROOT/f'stage2_results/{t}_importance.csv'); st.dataframe(imp); st.image(str(ROOT/f'stage2_results/{t}_diagnostics.png')); st.markdown('**Engineering interpretation.** CO is a product of incomplete oxidation; higher local temperature can accelerate CO burnout, but residence time, mixing and oxygen availability also matter. TIT and TAT are bulk gas temperatures, not flame temperatures. NOx formation is strongly temperature dependent through thermal nitrogen oxidation; ambient temperature can affect inlet density, compressor work and control schedules. AFDP reflects intake restriction, while CDP and TEY reflect compression and load. These are plausible mechanisms, not causal conclusions. Shuffling correlated inputs measures predictive dependence and may redistribute importance.')
elif page=='Sensitivity Lab':
    x=inputs('sens'); f=st.selectbox('Sweep variable',F,format_func=lambda v:LABELS[v]); grid=np.linspace(e.dev[f].quantile(.05),e.dev[f].quantile(.95),60); sweep=pd.concat([x]*len(grid),ignore_index=True); sweep[f]=grid
    try:
        p=checked_predict(sweep,'sweep')
        if p is not None:
            for t in ['CO','NOX']: st.plotly_chart(px.line(p,x=f,y=t,labels={t:t+' (mg/m³)',f:LABELS[f]}),use_container_width=True)
            st.markdown('**Interpretation:** Compare the slope and plateaus of each predicted curve. Tree models produce piecewise responses; a plateau does not establish physical insensitivity. CO burnout and thermal NOx formation can respond differently to temperature, but the model does not resolve local flame chemistry.'); st.caption('One-at-a-time model sensitivity; holding correlated inputs fixed can create infeasible operating combinations. Not a causal experiment.'); download(p,'sensitivity')
    except ValueError as err: st.error(str(err))
elif page=='Scenario Analysis':
    st.subheader('Compare two operating conditions'); st.write('Scenario A'); a=inputs('a'); st.write('Scenario B'); b=inputs('b')
    try:
        p=checked_predict(pd.concat([a,b],ignore_index=True),'scenarios')
        if p is not None: p.insert(0,'scenario',['A','B']); st.dataframe(p); st.write('Change B minus A (mg/m³)',(p[['CO','NOX']].iloc[1]-p[['CO','NOX']].iloc[0]).to_dict()); download(p,'scenarios')
    except ValueError as err: st.error(str(err))
    st.subheader('Historical operating scenario search'); load=st.slider('Minimum observed energy yield (MWh)',float(e.low.TEY),float(e.high.TEY),float(e.dev.TEY.quantile(.25))); weight=st.slider('Relative CO weight',0.,1.,.5); candidates=e.dev[e.dev.TEY>=load][F]; valid=candidates.AH.between(0,100)&(candidates[['AT','TIT','TAT']]>-273.15).all(axis=1)&(candidates[['AP','CDP','GTEP']]>0).all(axis=1); st.caption(f'Excluded {int((~valid).sum()):,} historical rows failing physical input checks; original dataset and model metrics unchanged.'); candidates=candidates[valid]
    if candidates.empty: st.info('No eligible historical operating conditions.'); st.stop()
    p=e.predict(candidates); p=p[(p.CO>=0)&(p.NOX>=0)]; p['score']=weight*p.CO/e.dev.CO.mean()+(1-weight)*p.NOX/e.dev.NOX.mean(); best=p.nsmallest(10,'score'); st.dataframe(best); download(best,'candidate_scenarios'); st.caption('Ranks historically observed input combinations using normalized predicted emissions; not a validated optimum or operating recommendation.')
else:
    st.markdown('### Methodology\nStage 2 uses 2011–2013 development and 2014–2015 testing. Stage 3 selects models by mean rolling validation RMSE over 2012–2014, then fits through 2014 and evaluates retrospectively on 2015. The upgraded CO model uses an equal-weight physics-informed boosting ensemble fitted through 2014; NOx uses physics-informed boosting trained on 2014 only. No causal or cross-plant validation is claimed.\n\n### Team\nKhizar Hayat — 2023-CH-207  \nHanzala Chaudary — 2023-CH-231\n\n### Reference\nUCI Gas Turbine CO and NOx Emission Data Set: https://doi.org/10.24432/C5WC95')
