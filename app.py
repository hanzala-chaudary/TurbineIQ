import streamlit as st
import pandas as pd, numpy as np
import plotly.express as px
from engine import Engine,F,LABELS,ROOT
st.set_page_config(page_title='TurbineIQ | Engineering analytics',page_icon='⚙️',layout='wide')
@st.cache_resource
def get_engine(): return Engine()
e=get_engine(); d=e.data
st.sidebar.title('TurbineIQ')
page=st.sidebar.radio('Workspace',['Overview','Live Predictor','Data Explorer','Model Performance','Explainable AI','Sensitivity Lab','Scenario Analysis','Documentation'])
st.sidebar.caption('UET Lahore • Chemical Engineering')
st.title('TurbineIQ | '+page)
st.caption('TURBINEIQ / INDUSTRIAL EMISSIONS ANALYTICS')
st.warning('Research prototype. NOx generalization is weak; predictions are not suitable for compliance or plant control.')
def inputs(key):
    cols=st.columns(3); values={}
    for i,f in enumerate(F):
        values[f]=cols[i%3].number_input(LABELS[f],value=float(e.dev[f].median()),format='%.4f',key=key+f,help=f'Training range: {e.low[f]:.4f} to {e.high[f]:.4f}')
    return pd.DataFrame([values])
def display(p):
    a,b=st.columns(2); a.metric('Predicted CO',f'{p.CO.iloc[0]:.3f} mg/m³'); b.metric('Predicted NOx',f'{p.NOX.iloc[0]:.3f} mg/m³')
    if p.outside_training_range.any(): st.error('At least one input is outside the observed training range.')
    if (p[['CO','NOX']]<0).any().any(): st.error('Negative prediction: physically invalid.')
def download(df,key): st.download_button('Download CSV',df.to_csv(index=False),key+'.csv','text/csv',key=key)
if page=='Overview':
    st.markdown('### Predict and investigate combustion emissions\nTurbineIQ estimates exhaust CO and NOx from nine ambient and turbine measurements. The system boundary covers air intake, compression, combustion, expansion and exhaust; fuel composition and detailed combustor geometry are unavailable.')
    a,b,c=st.columns(3); a.metric('Observations',f'{len(d):,}'); b.metric('Process inputs',9); c.metric('Pollutants',2)
    st.plotly_chart(px.line(d.groupby('year')[['CO','NOX']].mean().reset_index(),x='year',y=['CO','NOX'],markers=True,labels={'value':'Mean concentration (mg/m³)'}),use_container_width=True)
    st.markdown('CO arises from incomplete oxidation; thermal NOx is sensitive to local flame temperature, oxygen and residence time. Turbine inlet temperature is not the same as flame temperature. Annual changes may reflect unmeasured operating changes.')
elif page=='Live Predictor':
    x=inputs('live');
    try: p=e.predict(x); display(p); download(p,'single_prediction')
    except ValueError as err: st.error(str(err))
    st.subheader('Batch CSV prediction'); st.download_button('Download input template',e.dev[F].head(1).to_csv(index=False),'template.csv')
    f=st.file_uploader('Upload CSV with all nine input columns',type='csv')
    if f:
        try:
            batch=pd.read_csv(f); 
            if len(batch)>50000: raise ValueError('Maximum 50,000 rows.')
            p=e.predict(batch); st.dataframe(p.head(100)); download(p,'batch_predictions')
        except (ValueError,KeyError) as err: st.error(str(err))
elif page=='Data Explorer':
    years=st.multiselect('Years',sorted(d.year.unique()),default=sorted(d.year.unique())); sub=d[d.year.isin(years)]; f=st.selectbox('Variable',F+['CO','NOX']); st.plotly_chart(px.histogram(sub,x=f,color='year',nbins=50),use_container_width=True); st.dataframe(sub.describe()); st.plotly_chart(px.imshow(sub[F+['CO','NOX']].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r'),use_container_width=True); download(sub,'filtered_data')
elif page=='Model Performance':
    st.subheader('Stage 2: original 2014–2015 evaluation'); st.dataframe(pd.read_csv(ROOT/'stage2_results/metrics.csv'),hide_index=True)
    st.subheader('Stage 3: retrospective rolling-origin evaluation'); st.caption('2015 was previously inspected; not a fresh independent holdout. Models trained through 2014.'); r=pd.read_csv(ROOT/'rolling_results.csv'); t=st.selectbox('Pollutant',['CO','NOX']); st.plotly_chart(px.line(r[r.target==t],x='year',y='RMSE',color='model',markers=True),use_container_width=True); st.dataframe(r[r.target==t],hide_index=True)
    p=pd.read_csv(ROOT/f'{t}_2015_predictions.csv'); s=e.summary[t]; st.write('Selected:',s['model']); st.json(s['2015']); p['residual']=p[t]-p.predicted; fig=px.scatter(p,x=t,y='predicted',opacity=.25); lo=min(p[t].min(),p.predicted.min()); hi=max(p[t].max(),p.predicted.max()); fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi); st.plotly_chart(fig,use_container_width=True); st.plotly_chart(px.scatter(p,x='predicted',y='residual',opacity=.25).add_hline(y=0),use_container_width=True); st.write('Positive residual means underprediction. CO bias is −0.959 mg/m³ and NOx bias is +8.079 mg/m³ in 2015 (prediction minus observation). NOx R² of 0.035 means little improvement over the evaluation-year mean benchmark. The shift in annual NOx concentration suggests regime change; fuel composition, combustor settings and maintenance are not recorded, so its cause cannot be identified.'); download(r,'rolling_metrics')
elif page=='Explainable AI':
    t=st.selectbox('Pollutant',['CO','NOX']); st.caption('Stage 2 permutation importance, not the deployed Stage 3 model.'); imp=pd.read_csv(ROOT/f'stage2_results/{t}_importance.csv'); st.dataframe(imp); st.image(str(ROOT/f'stage2_results/{t}_diagnostics.png')); st.markdown('**Engineering interpretation.** CO is a product of incomplete oxidation; higher local temperature can accelerate CO burnout, but residence time, mixing and oxygen availability also matter. TIT and TAT are bulk gas temperatures, not flame temperatures. NOx formation is strongly temperature dependent through thermal nitrogen oxidation; ambient temperature can affect inlet density, compressor work and control schedules. AFDP reflects intake restriction, while CDP and TEY reflect compression and load. These are plausible mechanisms, not causal conclusions. Shuffling correlated inputs measures predictive dependence and may redistribute importance.')
elif page=='Sensitivity Lab':
    x=inputs('sens'); f=st.selectbox('Sweep variable',F,format_func=lambda v:LABELS[v]); grid=np.linspace(e.dev[f].quantile(.05),e.dev[f].quantile(.95),60); sweep=pd.concat([x]*len(grid),ignore_index=True); sweep[f]=grid
    try:
        p=e.predict(sweep)
        for t in ['CO','NOX']: st.plotly_chart(px.line(p,x=f,y=t,labels={t:t+' (mg/m³)',f:LABELS[f]}),use_container_width=True)
        st.markdown('**Interpretation:** Compare the slope and plateaus of each predicted curve. Tree models produce piecewise responses; a plateau does not establish physical insensitivity. CO burnout and thermal NOx formation can respond differently to temperature, but the model does not resolve local flame chemistry.'); st.caption('One-at-a-time model sensitivity; holding correlated inputs fixed can create infeasible operating combinations. Not a causal experiment.'); download(p,'sensitivity')
    except ValueError as err: st.error(str(err))
elif page=='Scenario Analysis':
    st.subheader('Compare two operating conditions'); st.write('Scenario A'); a=inputs('a'); st.write('Scenario B'); b=inputs('b')
    try:
        p=e.predict(pd.concat([a,b],ignore_index=True)); p.insert(0,'scenario',['A','B']); st.dataframe(p); st.write('Change B minus A (mg/m³)',(p[['CO','NOX']].iloc[1]-p[['CO','NOX']].iloc[0]).to_dict()); download(p,'scenarios')
    except ValueError as err: st.error(str(err))
    st.subheader('Historical operating scenario search'); load=st.slider('Minimum observed energy yield (MWh)',float(e.low.TEY),float(e.high.TEY),float(e.dev.TEY.quantile(.25))); weight=st.slider('Relative CO weight',0.,1.,.5); candidates=e.dev[e.dev.TEY>=load][F]; p=e.predict(candidates); p=p[(p.CO>=0)&(p.NOX>=0)]; p['score']=weight*p.CO/e.dev.CO.mean()+(1-weight)*p.NOX/e.dev.NOX.mean(); best=p.nsmallest(10,'score'); st.dataframe(best); download(best,'candidate_scenarios'); st.caption('Ranks historically observed input combinations using normalized predicted emissions; not a validated optimum or operating recommendation.')
else:
    st.markdown('### Methodology\nStage 2 uses 2011–2013 development and 2014–2015 testing. Stage 3 selects models by mean rolling validation RMSE over 2012–2014, then fits through 2014 and evaluates retrospectively on 2015. CO uses engineered boosting; NOx uses boosting. No causal or cross-plant validation is claimed.\n\n### Team\nKhizar Hayat — 2023-CH-207  \nHanzala Chaudary — 2023-CH-231\n\n### Reference\nUCI Gas Turbine CO and NOx Emission Data Set: https://doi.org/10.24432/C5WC95')
