import streamlit as st
import hashlib
import io
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import plotly.express as px
from engine import Engine,F,LABELS,ROOT
st.set_page_config(page_title='TurbineIQ | Academic Edition',page_icon='⚙️',layout='wide')
@st.cache_resource
def get_engine(): return Engine()
e=get_engine()
d=e.data
st.markdown("""<style>
.block-container{max-width:1050px;padding-top:2rem}
[data-testid="stMetric"]{border:1px solid #dbe5ed;border-top:3px solid #087f8c;border-radius:10px;padding:16px}
@media(max-width:600px){.block-container{padding-left:1rem;padding-right:1rem} [role='radiogroup']{flex-wrap:wrap} [data-testid='stMetricValue']{font-size:1.4rem}}
</style>""",unsafe_allow_html=True)
st.title('TurbineIQ')
st.caption('Academic Edition | UET Lahore • Chemical Engineering')
pages=['Home','Predict Emissions','Project Analysis']
def go(target): st.session_state.nav=target
page=st.radio('Navigate',pages,horizontal=True,key='nav')
st.sidebar.header('About this project')
st.sidebar.write('Hanzala Chaudary — 2023-CH-231')
st.sidebar.write('Khizar Hayat — 2023-CH-207')
st.sidebar.markdown('[Professional Edition — advanced tools](https://turbineiq.streamlit.app/)')
st.sidebar.caption('Academic build A4')
def inputs(key):
    cols=st.columns(3); values={}
    for i,f in enumerate(F):
        values[f]=cols[i%3].number_input(LABELS[f],value=float(e.dev[f].median()),format='%.4f',key=key+f,help=f'Training range: {e.low[f]:.4f} to {e.high[f]:.4f}')
    return pd.DataFrame([values])
def display(p):
    a,b=st.columns(2); a.metric('Predicted CO',f'{p.CO.iloc[0]:.3f} mg/m³'); b.metric('Predicted NOx',f'{p.NOX.iloc[0]:.3f} mg/m³')
    if p.outside_training_range.any(): st.error('At least one input is outside the observed training range.')
    if (p[['CO','NOX']]<0).any().any(): st.error('Negative prediction: physically invalid.')
def range_warning(p):
    if p.outside_training_range.any():
        st.warning(f'{int(p.outside_training_range.sum()):,} of {len(p):,} rows are outside the training range. These extrapolations are unreliable.')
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
def download(df,key):
    st.download_button('Download '+key.replace('academic_','').replace('_',' ').replace('stage2','Stage 2').replace('NOX','NOx')+' CSV',df.to_csv(index=False),key+'.csv','text/csv',key=key,on_click='ignore')
def png(x,y,title,xlabel,ylabel,key,scatter=False,reference=None):
    title=title.replace('NOX','NOx')
    xlabel=xlabel.replace('NOX','NOx'); ylabel=ylabel.replace('NOX','NOx')
    fig,ax=plt.subplots(figsize=(7,4))
    if scatter: ax.scatter(x,y,s=5,alpha=.25)
    else: ax.plot(x,y,marker='o')
    if reference=='diagonal':
        lo=min(min(x),min(y)); hi=max(max(x),max(y)); ax.plot([lo,hi],[lo,hi],color='gray')
    if reference=='zero': ax.axhline(0,color='gray')
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    if xlabel=='Year': ax.set_xticks(list(x))
    fig.tight_layout(); buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=150); plt.close(fig)
    st.download_button('Download '+title+' PNG',buf.getvalue(),key+'.png','image/png',key=key,on_click='ignore')

def explain(t):
    st.write('CO is associated with incomplete combustion. NOx formation is influenced by local flame temperature, oxygen and residence time.')
    st.info('CO predictions have moderate accuracy; The NOx model was much less useful at predicting a later year. Neither is a compliance or plant-control measurement.')
def valid_rows(frame):
    return frame[frame.AH.between(0,100)&(frame[['AT','TIT','TAT']]>-273.15).all(axis=1)&(frame[['AP','CDP','GTEP']]>0).all(axis=1)]
if page=='Home':
    st.header('Predict gas turbine emissions using machine learning')
    st.write('A gas turbine burns fuel to produce power. This project estimates two exhaust pollutants — carbon monoxide (CO) and nitrogen oxides (NOx) — from nine measured operating conditions, without requiring detailed combustion chemistry or geometry.')
    a,b,c=st.columns(3)
    a.metric('Historical observations',f'{len(d):,}')
    b.metric('Operating variables',9)
    c.metric('Pollutants',2)
    st.subheader('How it works')
    st.markdown('**1. Operating conditions → 2. Trained regression models → 3. Estimated CO and NOx concentrations**')
    st.write('Try a real historical example or enter your own conditions. Then explore how the models were trained and what their results mean.')
    st.button('Start predicting emissions',type='primary',on_click=go,args=('Predict Emissions',))
    st.button('Explore the project methodology',on_click=go,args=('Project Analysis',))
    explain(None)
elif page=='Predict Emissions':
    st.header('Estimate emissions')
    st.write('Choose a real example to get started immediately, or enter your own measurements. Results update automatically.')
    mode=st.radio('Input method',['Quick prediction','Custom prediction'],horizontal=True)
    if mode=='Quick prediction':
        eligible=valid_rows(e.dev)
        options=['Lower energy yield','Typical energy yield','Higher energy yield']
        choice=st.selectbox('Choose an operating example',options,index=1,format_func=lambda v: v+' — '+f'{[110.66,133.75,156.70][options.index(v)]:.2f} MWh')
        q=[.1,.5,.9][options.index(choice)]
        row=eligible.loc[(eligible.TEY-eligible.TEY.quantile(q)).abs().idxmin()]
        x=pd.DataFrame([row[F].to_dict()])
        st.caption('These are different real historical operating records with low, typical or high energy output. Other measurements also differ, so this is not a test of energy yield alone.')
        with st.expander('See the nine operating measurements'):
            st.dataframe(x.rename(columns=LABELS),hide_index=True)
    else:
        st.caption('Default values are historical medians. Each input includes its unit and training range.')
        x=inputs('academic')
    try:
        p=checked_predict(x,'academic')
        if p is not None:
            display(p)
            explain(None)
            download(p,'academic_prediction')
    except ValueError as err: st.error(str(err))
    with st.expander('Advanced: explore the effect of one variable'):
        f=st.selectbox('Variable to change',F,format_func=lambda v:LABELS[v])
        grid=np.linspace(e.dev[f].quantile(.05),e.dev[f].quantile(.95),60)
        sweep=pd.concat([x]*len(grid),ignore_index=True); sweep[f]=grid
        try:
            p=checked_predict(sweep,'academic_sweep')
            if p is not None:
                for t in ['CO','NOX']:
                    st.plotly_chart(px.line(p,x=f,y=t,labels={f:LABELS[f],t:t.replace('NOX','NOx')+' (mg/m³)'},title=t.replace('NOX','NOx')+' sensitivity'),use_container_width=True,config={'modeBarButtonsToRemove':['toImage']})
                    png(p[f],p[t],t+' sensitivity',LABELS[f],t+' (mg/m³)','sensitivity_'+t)
                st.write('These curves show how the model responds while other inputs are fixed. Flat sections can reflect tree-model behavior; they do not prove physical insensitivity. The combinations may not be physically feasible.')
        except ValueError as err: st.error(str(err))
    with st.expander('Advanced: compare two operating conditions'):
        st.write('Scenario A uses the selected inputs above. Enter scenario B below.')
        def copy_a():
            for f in F: st.session_state['academic_b'+f]=float(x[f].iloc[0])
        st.button('Copy Scenario A into B',on_click=copy_a)
        b=inputs('academic_b')
        try:
            p=checked_predict(pd.concat([x,b],ignore_index=True),'academic_compare')
            if p is not None:
                st.dataframe(pd.DataFrame({'Measurement':[LABELS[f] for f in F]+['CO (mg/m³)','NOx (mg/m³)'],'Scenario A':[float(x[f].iloc[0]) for f in F]+[p.CO.iloc[0],p.NOX.iloc[0]],'Scenario B':[float(b[f].iloc[0]) for f in F]+[p.CO.iloc[1],p.NOX.iloc[1]]}),hide_index=True)
                st.write('Change: B minus A')
                for col,t in zip(st.columns(2),['CO','NOX']):
                    col.metric(t+' — Scenario B',f'{p[t].iloc[1]:.3f} mg/m³',f'{p[t].iloc[1]-p[t].iloc[0]:+.3f} mg/m³',delta_color='off')
                st.caption('Differences are model estimates, not validated causal effects or operating recommendations.')
        except ValueError as err: st.error(str(err))
    st.markdown('[Batch prediction and historical scenario search in Professional Edition](https://turbineiq.streamlit.app/)')
else:
    st.header('Project analysis')
    st.write('Main findings: CO is moderately predictable, while NOx is much harder to predict in later years.')
    st.table(pd.DataFrame({'Pollutant':['CO','NOx'],'Deployed model':['Engineered gradient boosting','Gradient boosting'],'2015 R²':[.437,.035],'RMSE (mg/m³)':[1.677,10.934],'MAE (mg/m³)':[1.079,9.036]}))
    st.caption('2015 retrospective results; smaller errors are better.')
    st.subheader('1. Engineering problem')
    st.write('Estimate continuous CO and NOx concentrations in mg/m³ from measured gas turbine conditions. Detailed fuel composition, geometry and reaction kinetics are unavailable, motivating empirical supervised regression.')
    st.subheader('2. Dataset and preprocessing')
    st.write('36,733 observations from 2011–2015. No missing or nonfinite observations were found. Seven identical 2014 records were retained because timestamps were unavailable. Outliers were inspected rather than automatically deleted. Recorded humidity anomalies were retained for reproducibility, but physically invalid prediction inputs are rejected.')
    st.write('Linear and Ridge models use training-fitted standardization; tree models do not require scaling. Chronological validation avoids training on future observations.')
    with st.expander('Input variables and historical data'):
        glossary=pd.DataFrame({'Code':F,'Measurement': [LABELS[f] for f in F]})
        st.dataframe(glossary,hide_index=True)
        download(glossary,'academic_input_glossary')
        download(d,'academic_historical_all_years')
    st.subheader('3. Model development')
    st.write('Stage 2: 2011–2013 development (22,191 rows), 2014–2015 independent test (14,542 rows). Models were selected using annual validation RMSE, not test results.')
    metrics=pd.read_csv(ROOT/'stage2_results/metrics.csv')
    st.dataframe(metrics,hide_index=True)
    download(metrics,'academic_stage2_metrics')
    st.caption('RMSE and MAE measure prediction error in mg/m³; smaller is better. R² measures improvement over the evaluation mean benchmark; negative values indicate worse performance.')
    st.write('CO test RMSE improved from 1.921 to 1.577 mg/m³. NOx selected boosting performed worse than the linear baseline on the independent test, showing weak transfer to later years.')
    st.subheader('4. Results and diagnostics')
    st.write('Stage 3 compared four model configurations by repeatedly training on earlier years and checking predictions on the following year, selected by average 2012–2014 validation error (RMSE) and fitted through 2014. The 2015 evaluation is retrospective because that year was previously inspected.')
    a,b=st.columns(2); a.metric('CO — 2015 R²','0.437'); b.metric('NOx — 2015 R²','0.035')
    st.write('CO shows moderate predictive skill. NOx provides little improvement over the 2015 mean benchmark. Neither result establishes cross-plant validity.')
    t=st.selectbox('Choose pollutant for charts',['CO','NOX'])
    annual=d.groupby('year')[t].mean().reset_index()
    st.plotly_chart(px.line(annual,x='year',y=t,markers=True,labels={t:'Mean concentration (mg/m³)','year':'Year'},title=t.replace('NOX','NOx')+' annual measured emissions').update_xaxes(dtick=1),use_container_width=True,config={'modeBarButtonsToRemove':['toImage']})
    png(annual.year,annual[t],t+' annual measured emissions','Year','Mean concentration (mg/m³)','annual_'+t)
    st.write('The graph compares annual measured concentrations. Changes in operating regimes can reduce model accuracy; the cause of the NOx shift cannot be identified from these measurements alone.')
    p=pd.read_csv(ROOT/f'{t}_2015_predictions.csv')
    p['residual']=p[t]-p.predicted
    lo=min(p[t].min(),p.predicted.min()); hi=max(p[t].max(),p.predicted.max())
    fig=px.scatter(p,x=t,y='predicted',render_mode='svg',opacity=.25,labels={t:'Measured (mg/m³)','predicted':'Predicted (mg/m³)'},title=t.replace('NOX','NOx')+' measured versus predicted')
    fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi)
    st.plotly_chart(fig,use_container_width=True,config={'modeBarButtonsToRemove':['toImage']})
    png(p[t],p.predicted,t+' measured versus predicted','Measured (mg/m³)','Predicted (mg/m³)','parity_'+t,True,'diagonal')
    st.write('Points near the diagonal indicate accurate predictions; scatter away from it indicates error. The NOx model has especially limited predictive skill.')
    st.plotly_chart(px.scatter(p,x='predicted',y='residual',render_mode='svg',opacity=.25,title=t.replace('NOX','NOx')+' prediction errors',labels={'predicted':'Predicted (mg/m³)','residual':'Residual (mg/m³)'}).add_hline(y=0),use_container_width=True,config={'modeBarButtonsToRemove':['toImage']})
    png(p.predicted,p.residual,t+' prediction errors','Predicted (mg/m³)','Residual (mg/m³)','residual_'+t,True,'zero')
    st.write('Residual = measured minus predicted. Ideally errors cluster around zero. In 2015 CO underpredicts by 0.959 mg/m³ on average; NOx overpredicts by 8.079 mg/m³.')
    with st.expander('Detailed rolling results and feature importance'):
        rolling=pd.read_csv(ROOT/'rolling_results.csv')
        st.dataframe(rolling,hide_index=True)
        download(rolling,'academic_rolling_results')
        st.caption('Stage 2 permutation importance, not deployed Stage 3 importance.')
        importance=pd.read_csv(ROOT/f'stage2_results/{t}_importance.csv').rename(columns={'Unnamed: 0':'Input variable'})
        st.dataframe(importance)
        download(importance,'academic_'+t+'_importance')
        st.image(str(ROOT/f'stage2_results/{t}_diagnostics.png'))
        st.write('Permutation importance measures predictive dependence, not causation. Correlated features may share importance.')
    st.subheader('5. Chemical engineering interpretation')
    st.write('CO forms during incomplete oxidation; higher local temperatures may accelerate burnout, depending on mixing, oxygen and residence time. Thermal NOx is sensitive to local flame temperature, oxygen and residence time. TIT and TAT are bulk temperatures, not flame temperatures. Ambient temperature affects inlet density and compressor operation; CDP and TEY reflect compression and load. These are plausible mechanisms, not proven causal relationships.')
    st.subheader('6. Conclusion')
    st.write('The project demonstrates end-to-end regression, chronological evaluation and interactive engineering analysis. Future work requires fresh independent observations, fuel and combustor measurements and cross-plant validation. This is a research prototype, not a compliance or plant-control system.')
    st.markdown('Dataset: [UCI Gas Turbine CO and NOx Emission Data Set](https://doi.org/10.24432/C5WC95) · [Source code](https://github.com/hanzala-chaudary/TurbineIQ) · [Professional Edition](https://turbineiq.streamlit.app/)')
