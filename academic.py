import streamlit as st
import hashlib
import io
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go_fig
import plotly.io as pio
pio.templates.default='plotly_dark'
from engine import Engine,F,LABELS,ROOT
from improve import load
st.set_page_config(page_title='TurbineIQ | Academic Edition',page_icon='⚙️',layout='wide')
@st.cache_resource
def get_engine(): return Engine()
@st.cache_data(show_spinner=False)
def get_data(): return load()
d=get_data()
st.markdown("""<style>
.stApp{background:#10151d;color:#e5edf5}
[data-testid="stHeader"],[data-testid="stSidebar"]{background:#151d28;color:#e5edf5}
/* Streamlit-native chrome icons use independent colors, including a baked-in GitHub SVG. */
.stApp button[aria-controls="stSidebar"],.stApp button[aria-label="Expand sidebar"],.stApp button[aria-label="Collapse sidebar"]{color:#e5edf5!important}
.stApp button[aria-controls="stSidebar"] [data-testid="stIconMaterial"],.stApp button[aria-label="Expand sidebar"] span,.stApp button[aria-label="Collapse sidebar"] span{color:#e5edf5!important}
.stApp [data-testid="stSidebarCollapseButton"]{visibility:visible!important;opacity:1!important}
.stApp [data-testid="stHeader"] [data-testid="stToolbarActionButtonIcon"]{filter:brightness(0) invert(1)!important}
.stApp [data-testid="stHeader"] [data-testid="stMainMenuButton"]{color:#e5edf5!important}

.block-container{max-width:1280px;padding-top:2rem}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp [data-testid="stMetricValue"],.stApp [data-testid="stMetricLabel"]{color:#e5edf5}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] *{color:#bccbdd!important;opacity:1!important}
.stApp [data-testid="stWidgetLabel"] svg,.stApp [data-testid="stTooltipIcon"] svg{fill:#bccbdd;color:#bccbdd}
.stApp [data-testid="stAlert"]>div{background:#203346!important;color:#e5edf5!important}
.stApp [data-testid="stAlert"] p{color:#e5edf5!important}
.stApp button[aria-label^="Help for"]{background:transparent;border:none;color:#bccbdd}
.stApp [data-testid="stExpander"] details{background:#192331;border-color:#42536a;color:#e5edf5}
.stApp [data-testid="stExpander"] summary{background:#192331!important;color:#e5edf5!important}
.stApp [data-testid="stExpander"] summary:hover,.stApp [data-testid="stExpander"] summary:focus-visible{background:#253448!important}
.stApp [data-testid="stExpander"] summary *{color:#e5edf5!important}
.stApp [data-testid="stTable"] th,.stApp [data-testid="stTable"] td{background:#192331;color:#e5edf5;border-color:#42536a}
.matrix-scroll{width:100%;overflow-x:auto;border:1px solid #42536a;border-radius:8px}
.matrix-scroll table{border-collapse:collapse;min-width:650px;width:100%;table-layout:fixed;font-variant-numeric:tabular-nums}
.matrix-scroll th,.matrix-scroll td{padding:7px 3px;font-size:12px;text-align:center;border:1px solid #435369;white-space:nowrap}
.matrix-scroll th{background:#192331;color:#e5edf5;font-weight:600}
.matrix-scroll td{color:#fff}
.matrix-scroll tr th:first-child{position:sticky;left:0;z-index:1;background:#192331}

.stApp [data-baseweb="select"]>div,.stApp [data-baseweb="input"]>div{background:#202b39;color:#e5edf5}
.stApp button{background:#202b39;color:#e5edf5;border-color:#42536a}
.stApp button[kind="primary"]{background:#087f8c;color:white}
.stApp [role="radiogroup"]{gap:1rem}
.stApp [data-testid="stPlotlyChart"]{border:1px solid #344255;border-radius:10px;overflow:hidden}
.stApp a{color:#65d5d0}

[data-testid="stMetric"]{background:#192331;border:1px solid #344255;border-top:3px solid #36bdb5;border-radius:10px;padding:16px}
@media(max-width:600px){.block-container{padding-left:1rem;padding-right:1rem} [role='radiogroup']{flex-wrap:wrap} [data-testid='stMetricValue']{font-size:1.4rem}}
</style>""",unsafe_allow_html=True)
st.title('TurbineIQ')
st.caption('Academic Edition | UET Lahore • Chemical Engineering')
pages=['Home','Prediction','Results & Conclusions']
def go(target): st.session_state.nav=target
page=st.radio('Navigation',pages,horizontal=True,key='nav',label_visibility='collapsed')
e=get_engine() if page=='Prediction' else None
st.sidebar.header('About this project')
st.sidebar.write('Hanzala Chaudary — 2023-CH-231')
st.sidebar.write('Khizar Hayat — 2023-CH-207')
st.sidebar.markdown('[Professional Edition — advanced tools](https://turbineiq.streamlit.app/)')
st.sidebar.caption('Academic build A7.4')
 
# Reproduced offline from the existing Stage 3 artifacts using the original
# algorithm: all 2015 records, seed 42, five independently shuffled repeats
# per raw feature, recomputing engineered features for every evaluation.
# No inference or fitting is performed when rendering Home.
IMPORTANCE_CSV = {'CO': 'Input variable,RMSE increase (mg/m³),Repeat SD (mg/m³)\nAT,0.054459855862596517,0.0042186463631151624\nAP,-0.011134957219062613,0.0028977582742202392\nAH,0.020712375799425996,0.002148196343899345\nAFDP,0.01795513751869917,0.004115782456395649\nGTEP,0.04294908093624268,0.006064353663562017\nTIT,1.2417377747026972,0.0687219482158538\nTAT,1.1041511215404094,0.047391511989152035\nTEY,0.5716336240866767,0.010471711048932308\nCDP,-0.08329772117036952,0.0021225363021348115\n', 'NOX': 'Input variable,RMSE increase (mg/m³),Repeat SD (mg/m³)\nAT,4.624752456942057,0.11479010311534055\nAP,0.3255606399026455,0.013117678427213234\nAH,0.27313184535926316,0.02476405735830024\nAFDP,0.1680379359457568,0.029213198268075103\nGTEP,2.894195883053689,0.13259188414793266\nTIT,2.131839267060496,0.06290017557025959\nTAT,2.5929642005316116,0.02345496357442207\nTEY,-0.14680690762868878,0.00822109224013005\nCDP,0.36586535089740907,0.005220593300662009\n'}
IMPORTANCE_BASELINE={'CO':1.677253092541918,'NOX':10.934061684484393}
IMPORTANCE_ARTIFACTS={
    'dataset.zip':'d8213a1f39222dddf53eeb9201d12c20cce672ae',
    'models/CO.joblib':'4413853c9a46369ca3da95a24f2a4c07ac79b76a',
    'models/NOX.joblib':'61e7c1afe44b219ba9dd5f4421342bc70f0dc73d',
    'improve.py':'48e145f082ba525aa18324e7a3c7346c4cedb87e',
}
@st.cache_data(show_spinner=False)
def importance_artifacts_match():
    for name,expected in IMPORTANCE_ARTIFACTS.items():
        payload=(ROOT/name).read_bytes()
        if hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()!=expected:
            return False
    return True

@st.cache_data(show_spinner=False)
def deployed_importance(t):
    if not importance_artifacts_match():
        return None,None
    imp=pd.read_csv(io.StringIO(IMPORTANCE_CSV[t]),float_precision='round_trip')
    imp.insert(1,'Measurement',imp['Input variable'].map(LABELS))
    return imp.sort_values('RMSE increase (mg/m³)',ascending=False),IMPORTANCE_BASELINE[t]

def correlation_matrix(corr):
    # HTML table has no Plotly or WebGL dependency and remains scrollable on phones.
    head='<thead><tr><th scope="col">r</th>'+''.join(f'<th scope="col">{c}</th>' for c in corr.columns)+'</tr></thead>'
    rows=[]
    for name,row in corr.iterrows():
        cells=[]
        for value in row:
            v=float(value)
            color=(25,35,49)
            end=(29,91,147) if v<0 else (153,54,45)
            rgb=tuple(round(a+(b-a)*abs(v)) for a,b in zip(color,end))
            cells.append(f'<td style="background:rgb{rgb}" title="{v:.5f}">{v:.2f}</td>')
        rows.append(f'<tr><th scope="row">{name}</th>'+''.join(cells)+'</tr>')
    st.markdown('<div class="matrix-scroll" role="region" aria-label="Pearson correlation matrix" tabindex="0"><table aria-label="Pearson correlation matrix">'+head+'<tbody>'+''.join(rows)+'</tbody></table></div>',unsafe_allow_html=True)
    st.caption('Blue = negative correlation; red = positive correlation. Values range from −1 to +1; scroll horizontally on small screens.')

@st.cache_data(show_spinner=False)
def history_histogram(t):
    counts,edges=np.histogram(get_data()[t].to_numpy(),bins=60)
    return counts,edges

def histogram_fig(values,edges,title,xlabel,color):
    centers=(edges[:-1]+edges[1:])/2
    labels=[f'{lo:.2f}–{hi:.2f}' for lo,hi in zip(edges[:-1],edges[1:])]
    fig=go_fig.Figure(go_fig.Bar(x=centers,y=values,width=np.diff(edges),marker_color=color,customdata=labels,hovertemplate='%{customdata} mg/m³<br>Count: %{y}<extra></extra>'))
    fig.update_layout(title=title,xaxis_title=xlabel,yaxis_title='Count',bargap=0)
    return fig

MECHANISMS={
    'AT':'Warmer inlet air generally reduces density at fixed pressure and changes compressor operation. Emissions also depend on fuel scheduling and load.',
    'AP':'Ambient pressure affects inlet density and compressor mass flow; combustion controls can offset these effects.',
    'AH':'Water vapour changes heat capacity and oxygen availability. At comparable flame conditions, dilution can suppress thermal NOx, but ambient humidity alone does not establish those conditions.',
    'AFDP':'Filter pressure loss can restrict inlet flow; its emissions effect depends on compressor and fuel controls.',
    'GTEP':'Exhaust pressure affects expansion and turbine operating conditions; no universal emissions direction follows.',
    'TIT':'Higher local flame temperature can accelerate CO oxidation and thermal NOx formation, but bulk turbine inlet temperature is not flame temperature.',
    'TAT':'After-turbine temperature reflects expansion and load, not directly the local combustion temperature.',
    'TEY':'Energy yield reflects load; fuel flow, mixing and combustion control may change together.',
    'CDP':'Compressor discharge pressure reflects compression and air supply; fuel-air ratio and controls determine the resulting emissions.'
}
def process_diagram():
    st.markdown("""<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:stretch">
    <div style="flex:1 1 145px;border:1px solid #94a3b8;border-radius:10px;padding:12px"><b>1 · Air intake & filter</b><br>AT · AP · AH · AFDP<br><small>Air density and inlet losses</small></div>
    <div style="flex:1 1 145px;border:1px solid #94a3b8;border-radius:10px;padding:12px"><b>2 · Compressor</b><br>CDP<br><small>Pressurized air</small></div>
    <div style="flex:1 1 145px;border:1px solid #94a3b8;border-radius:10px;padding:12px"><b>3 · Combustor + fuel</b><br>TIT at turbine inlet<br><small>Heat release and pollutant formation</small></div>
    <div style="flex:1 1 145px;border:1px solid #94a3b8;border-radius:10px;padding:12px"><b>4 · Turbine & exhaust</b><br>TAT · GTEP · TEY<br><small>Expansion, energy output and CO / NOx</small></div>
    </div>""",unsafe_allow_html=True)
    st.caption('Flow: intake → compressor → combustor → turbine → exhaust. Conceptual system boundary, not a plant P&ID. Fuel and local flame conditions are not measured in this dataset.')
def trend_check(p,f):
    st.markdown('**Engineering interpretation of this sweep**')
    st.write(MECHANISMS[f])
    for t in ['CO','NOX']:
        delta=float(p[t].iloc[-1]-p[t].iloc[0])
        direction='increases' if delta>1e-9 else 'decreases' if delta< -1e-9 else 'is unchanged'
        st.write(f"{t.replace('NOX','NOx')} {direction} by a signed change of {delta:+.3f} mg/m³ from the lower to upper endpoint.")
        if f=='TIT':
            expected=-1 if t=='CO' else 1
            verdict='matches' if delta*expected>1e-9 else 'does not match' if delta*expected< -1e-9 else 'does not resolve'
            st.caption(f'The endpoint direction {verdict} the simplified local-flame-temperature expectation. TIT is only a bulk-temperature proxy, so this is not a physical validation.')
    st.caption('For other variables no universal emissions sign is assumed. Endpoint changes do not establish monotonicity or causality. NOx has weak retrospective predictive skill.')

def chart(fig,**kwargs):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#192331',plot_bgcolor='#192331',font=dict(family='Arial, sans-serif',color='#e5edf5'),margin=dict(l=45,r=25,t=65,b=45))
    kwargs.pop('use_container_width',None)
    config=kwargs.pop('config',{})
    config={**config,'displaylogo':False,'modeBarButtonsToRemove':[]}
    st.plotly_chart(fig,use_container_width=True,theme=None,config=config,**kwargs)

def bounds(f):
    lo=float(e.low[f]); hi=float(e.high[f])
    if f=='AH': lo=max(lo,0.); hi=min(hi,100.)
    return lo,hi

def inputs(key):
    cols=st.columns(3); values={}
    for i,f in enumerate(F):
        lo,hi=bounds(f)
        values[f]=cols[i%3].slider(LABELS[f],min_value=lo,max_value=hi,value=float(np.clip(e.dev[f].median(),lo,hi)),step=0.0001,format='%.4f',key=key+f,help='Observed training bounds, restricted to physically valid humidity.')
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
@st.cache_data(show_spinner=False,max_entries=64)
def png_bytes(x,y,title,xlabel,ylabel,scatter=False,reference=None):
    title=title.replace('NOX','NOx')
    xlabel=xlabel.replace('NOX','NOx'); ylabel=ylabel.replace('NOX','NOx')
    fig,ax=plt.subplots(figsize=(7,4),facecolor='#192331')
    ax.set_facecolor('#192331')
    ax.tick_params(colors='#e5edf5')
    ax.xaxis.label.set_color('#e5edf5'); ax.yaxis.label.set_color('#e5edf5')
    ax.title.set_color('#e5edf5')
    for spine in ax.spines.values(): spine.set_color('#65778a')
    ax.grid(color='#42536a',alpha=.35)
    color='#e7ae55' if 'NOx' in title else '#36bdb5'
    if scatter: ax.scatter(x,y,s=5,alpha=.3,color=color,edgecolors='none')
    else: ax.plot(x,y,marker='o',color=color)
    if reference=='diagonal':
        lo=min(min(x),min(y)); hi=max(max(x),max(y)); ax.plot([lo,hi],[lo,hi],color='gray')
    if reference=='zero': ax.axhline(0,color='gray')
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    if xlabel=='Year': ax.set_xticks(list(x))
    fig.tight_layout(); buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=150); plt.close(fig)
    return buf.getvalue()

def png(x,y,title,xlabel,ylabel,key,scatter=False,reference=None,visible=False):
    data=png_bytes(x,y,title,xlabel,ylabel,scatter,reference)
    if visible:
        st.image(data,use_container_width=True)
    st.download_button('Download '+title.replace('NOX','NOx')+' PNG',data,key+'.png','image/png',key=key,on_click='ignore')

def explain(t):
    st.markdown('**What the emissions mean**')
    st.write('CO indicates incomplete fuel oxidation; NOx forms through temperature-sensitive reactions involving nitrogen and oxygen. These estimates describe exhaust concentrations, not total emitted mass or regulatory compliance.')
    st.info('CO predictions have moderate accuracy; the NOx model was much less useful at predicting a later year. Neither is a compliance or plant-control measurement.')
def valid_rows(frame):
    return frame[frame.AH.between(0,100)&(frame[['AT','TIT','TAT']]>-273.15).all(axis=1)&(frame[['AP','CDP','GTEP']]>0).all(axis=1)]
if page=='Home':
    st.header('Predict gas turbine emissions using machine learning')
    st.write('A gas turbine burns fuel to produce power. This project estimates two exhaust pollutants — carbon monoxide (CO) and nitrogen oxides (NOx) — from nine measured operating conditions, without requiring detailed combustion chemistry or geometry.')
    a,b,c=st.columns(3)
    a.metric('Historical observations',f'{len(d):,}')
    b.metric('Operating variables',9)
    c.metric('Pollutants',2)
    st.subheader('Inside the gas turbine')
    process_diagram()
    st.subheader('How it works')
    st.markdown('**1. Operating conditions → 2. Trained regression models → 3. Estimated CO and NOx concentrations**')
    st.write('Try a real historical example or enter your own conditions. Then explore how the models were trained and what their results mean.')
    st.button('Start predicting emissions',type='primary',on_click=go,args=('Prediction',))
    
    explain(None)
    st.subheader('2. Dataset and preprocessing')
    st.markdown('Dataset: [UCI Gas Turbine CO and NOx Emission Data Set](https://doi.org/10.24432/C5WC95) · Single industrial plant in Turkey.')
    st.write('36,733 observations from 2011–2015. No missing or nonfinite observations were found. Seven identical 2014 records were retained because timestamps were unavailable. Outliers were inspected rather than automatically deleted. 478 relative humidity readings above 100% were retained for reproducibility, but physically invalid prediction inputs are rejected.')
    st.write('Linear and Ridge models use training-fitted standardization; tree models do not require scaling. Chronological validation avoids training on future observations.')
    with st.expander('Input variables and historical data'):
        glossary=pd.DataFrame({'Code':F,'Measurement': [LABELS[f] for f in F]})
        st.dataframe(glossary,hide_index=True)
        download(glossary,'academic_input_glossary')
        download(d,'academic_historical_all_years')
    st.subheader('Correlation matrix')
    corr=d.loc[d.year<=2013,F+['CO','NOX']].corr().rename(index={'NOX':'NOx'},columns={'NOX':'NOx'})
    st.caption('Pearson correlation · Stage 2 development data (2011–2013)')
    correlation_matrix(corr)
    st.caption('Linear association among measured variables; correlation does not establish causation.')
    download(corr.reset_index().rename(columns={'index':'Variable'}),'academic_correlation_matrix')
    st.subheader('3. Model development')
    st.write('Stage 2: 2011–2013 development (22,191 rows), 2014–2015 independent test (14,542 rows). Models were selected using annual validation RMSE, not test results.')
    metrics=pd.read_csv(ROOT/'stage2_results/metrics.csv')
    display_metrics=metrics.assign(target=metrics.target.replace({'NOX':'NOx'})).rename(columns={'target':'Pollutant','model':'Model','selected':'Selected','CV_RMSE':'CV RMSE (mg/m³)','R2':'R²','RMSE':'Test RMSE (mg/m³)','MAE':'Test MAE (mg/m³)'})
    st.dataframe(display_metrics.round(3),hide_index=True)
    comparison=pd.DataFrame({'Model':['Linear','Boosting','Linear','Boosting'],'Pollutant':['CO','CO','NOx','NOx'],'Independent test RMSE (mg/m³)':[1.921038,1.577330,10.260778,12.328852]})
    chart(px.bar(comparison,x='Model',y='Independent test RMSE (mg/m³)',facet_col='Pollutant',color='Model',text_auto='.3f',title='Stage 2 · baseline versus selected model').update_yaxes(matches=None,showticklabels=True,rangemode='tozero'))
    st.caption('Compare models within each pollutant, not across pollutants.')
    download(metrics,'academic_stage2_metrics')
    st.caption('RMSE and MAE measure prediction error in mg/m³; smaller is better. R² measures improvement over the evaluation mean benchmark; negative values indicate worse performance.')
    st.write('CO test RMSE improved from 1.921 to 1.577 mg/m³. NOx selected boosting performed worse than the linear baseline on the independent test, showing weak transfer to later years.')
    st.subheader('4. Results and diagnostics')
    st.write('Stage 3 compared four model configurations by repeatedly training on earlier years and checking predictions on the following year, selected by average 2012–2014 validation error (RMSE) and fitted through 2014. The 2015 evaluation is retrospective because that year was previously inspected.')
    a,b=st.columns(2); a.metric('CO — 2015 R²','0.437'); b.metric('NOx — 2015 R²','0.035')
    st.write('CO shows moderate predictive skill. NOx provides little improvement over the 2015 mean benchmark. Neither result establishes cross-plant validity.')
    t=st.selectbox('Choose pollutant for charts',['CO','NOX'],format_func=lambda v:v.replace('NOX','NOx'))
    annual=d.groupby('year')[t].mean().reset_index()
    chart(px.line(annual,x='year',y=t,markers=True,labels={t:'Mean concentration (mg/m³)','year':'Year'},title=t.replace('NOX','NOx')+' annual measured emissions').update_xaxes(dtick=1),config={'modeBarButtonsToRemove':['toImage']})
    png(annual.year,annual[t],t+' annual measured emissions','Year','Mean concentration (mg/m³)','annual_'+t)
    st.write('The graph compares annual measured concentrations. Changes in operating regimes can reduce model accuracy; the cause of the NOx shift cannot be identified from these measurements alone.')
    p=pd.read_csv(ROOT/f'{t}_2015_predictions.csv')
    p['residual']=p[t]-p.predicted
    png(p[t],p.predicted,t+' measured versus predicted','Measured (mg/m³)','Predicted (mg/m³)','parity_'+t,True,'diagonal',visible=True)
    st.write('Points near the diagonal indicate accurate predictions; scatter away from it indicates error. The NOx model has especially limited predictive skill.')
    png(p.predicted,p.residual,t+' prediction errors','Predicted (mg/m³)','Residual (mg/m³)','residual_'+t,True,'zero',visible=True)
    st.write('Residual = measured minus predicted. Ideally errors cluster around zero. In 2015 CO underpredicts by 0.959 mg/m³ on average; NOx overpredicts by 8.079 mg/m³.')
    counts,edges=np.histogram(p.residual.to_numpy(),bins=50)
    chart(histogram_fig(counts,edges,t.replace('NOX','NOx')+' residual distribution','Measured minus predicted (mg/m³)','#36bdb5' if t=='CO' else '#e7ae55'))
    st.caption('A shifted or broad distribution indicates systematic bias or substantial prediction error.')
    st.subheader('Which measurements matter to the deployed model?')
    st.write('Shuffle one original measurement at a time and recompute derived features before predicting. A larger increase in error indicates stronger predictive dependence, not a causal effect.')
    st.caption('Uses all recorded 2015 observations, including recorded sensor anomalies, for consistency with the retrospective evaluation. Five seeded permutations per input; no retraining. Correlated inputs can distort attribution.')
    imp,base=deployed_importance(t)
    if imp is None:
        st.warning('The saved importance analysis does not match the current model/data files. Recompute it offline before interpreting feature importance.')
    else:
        st.caption(f'Precomputed from the unchanged deployed models. Unshuffled retrospective RMSE: {base:.3f} mg/m³. Repeat SD describes shuffle variability, not a confidence interval.')
        chart(px.bar(imp,x='RMSE increase (mg/m³)',y='Input variable',orientation='h',title=t.replace('NOX','NOx')+' deployed model importance',hover_data=['Measurement','Repeat SD (mg/m³)'],color_discrete_sequence=['#36bdb5' if t=='CO' else '#e7ae55']).update_yaxes(autorange='reversed'))
        st.dataframe(imp,hide_index=True)
        download(imp,'academic_'+t+'_deployed_importance')
        st.markdown('**Engineering interpretation of the measured importance**')
        if t=='CO':
            st.write('TIT (+1.242 mg/m³), TAT (+1.104 mg/m³) and TEY (+0.572 mg/m³) account for the largest increases in RMSE when shuffled. This is consistent with temperature-dependent CO oxidation and changes in load, mixing and residence time. TIT and TAT are bulk operating temperatures, not measured local flame temperatures.')
        else:
            st.write('AT (+4.625 mg/m³), GTEP (+2.894 mg/m³) and TAT (+2.593 mg/m³) produce the largest increases in RMSE when shuffled. Ambient temperature affects inlet density and compressor operation, while exhaust pressure and after-turbine temperature reflect turbine expansion and load. These variables may proxy combustion conditions, but weak NOx predictive skill prevents a reliable causal interpretation.')
        st.caption('Negative importance can occur when shuffling improves retrospective error; it does not imply that increasing the measurement reduces emissions. Strongly correlated measurements may share predictive information.')
    with st.expander('Detailed rolling results and historical Stage 2 feature importance'):
        rolling=pd.read_csv(ROOT/'rolling_results.csv')
        st.dataframe(rolling,hide_index=True)
        download(rolling,'academic_rolling_results')
        st.caption('Stage 2 permutation importance, not deployed Stage 3 importance.')
        importance=pd.read_csv(ROOT/f'stage2_results/{t}_importance.csv').rename(columns={'Unnamed: 0':'Input variable'})
        st.dataframe(importance)
        download(importance,'academic_'+t+'_importance')
        st.image(str(ROOT/f'stage2_results/{t}_diagnostics.png'))
        st.write('Permutation importance measures predictive dependence, not causation. Correlated features may share importance.')
elif page=='Prediction':
    st.header('Estimate emissions')
    st.write('Choose a real example to get started immediately, or enter your own measurements. Results update automatically.')
    eligible=valid_rows(e.dev)
    def preset(q=None):
        row=e.dev[F].median() if q is None else eligible.loc[(eligible.TEY-eligible.TEY.quantile(q)).abs().idxmin()]
        for f in F:
            lo,hi=bounds(f)
            st.session_state['academic'+f]=float(np.clip(row[f],lo,hi))
    cols=st.columns(4)
    for col,label,q in zip(cols,['Lower yield','Typical yield','Higher yield','Reset medians'],[.1,.5,.9,None]):
        col.button(label,on_click=preset,args=(q,),use_container_width=True)
    st.caption('Presets load real historical records; reset restores development medians. Sliders use observed training ranges and physical humidity limits. Individually valid inputs do not guarantee a jointly feasible operating condition.')
    x=inputs('academic')
    try:
        p=checked_predict(x,'academic')
        if p is not None:
            display(p)
            reference=e.predict(pd.DataFrame([e.dev[F].median().to_dict()]))
            for col,t,color in zip(st.columns(2),['CO','NOX'],['#36bdb5','#e7ae55']):
                with col:
                    value=float(p[t].iloc[0]); ref=float(reference[t].iloc[0])
                    fig=go_fig.Figure(go_fig.Indicator(mode='gauge+number+delta',value=value,number={'suffix':' mg/m³','valueformat':'.3f'},delta={'reference':ref,'valueformat':'.3f','increasing':{'color':'#a9b9ca'},'decreasing':{'color':'#a9b9ca'}},title={'text':t.replace('NOX','NOx')},gauge={'axis':{'range':[min(0,value),max(float(d[t].max()),value,1)]},'bar':{'color':color}}))
                    fig.update_layout(height=270)
                    chart(fig)
                    counts,edges=history_histogram(t)
                    hist=histogram_fig(counts,edges,t.replace('NOX','NOx')+' · historical measured distribution','Concentration (mg/m³)',color)
                    hist.add_vline(x=value,line_color='white',line_width=3,annotation_text='Current estimate')
                    hist.add_vline(x=ref,line_color='#a9b9ca',line_dash='dash',annotation_text='Median-input estimate')
                    chart(hist)
            st.caption('Gauge scales span recorded concentrations, not safety limits. Delta compares against the median-input model estimate; historical histograms are not prediction intervals.')
            explain(None)
            download(p,'academic_prediction')
    except ValueError as err: st.error(str(err))
    st.subheader('Live sensitivity analysis')
    with st.container():
        f=st.selectbox('Variable to change',F,format_func=lambda v:LABELS[v])
        lo,hi=bounds(f)
        grid=np.linspace(max(lo,e.dev[f].quantile(.05)),min(hi,e.dev[f].quantile(.95)),60)
        sweep=pd.concat([x]*len(grid),ignore_index=True); sweep[f]=grid
        try:
            p=checked_predict(sweep,'academic_sweep')
            if p is not None:
                for t in ['CO','NOX']:
                    chart(px.line(p,x=f,y=t,labels={f:LABELS[f],t:t.replace('NOX','NOx')+' (mg/m³)'},title=t.replace('NOX','NOx')+' sensitivity',color_discrete_sequence=['#36bdb5' if t=='CO' else '#e7ae55']).add_vline(x=float(x[f].iloc[0]),line_dash='dash'),use_container_width=True,config={'modeBarButtonsToRemove':['toImage']})
                    png(p[f],p[t],t+' sensitivity',LABELS[f],t+' (mg/m³)','sensitivity_'+t)
                chart(px.scatter(p,x='CO',y='NOX',color=f,title='CO–NOx trade-off along selected sweep',labels={'CO':'CO (mg/m³)','NOX':'NOx (mg/m³)',f:LABELS[f]}))
                download(p,'academic_sensitivity_data')
                trend_check(p,f)
                st.write('These curves show how the model responds while other inputs are fixed. Flat sections can reflect tree-model behavior; they do not prove physical insensitivity. The combinations may not be physically feasible.')
        except ValueError as err: st.error(str(err))
    with st.expander('Advanced: compare two operating conditions'):
        st.write('Scenario A uses the selected inputs above. Enter scenario B below.')
        compare_enabled=st.checkbox('Enable live scenario comparison',key='academic_enable_comparison')
        def copy_a():
            for f in F: st.session_state['academic_b'+f]=float(x[f].iloc[0])
        st.button('Copy Scenario A into B',on_click=copy_a)
        b=inputs('academic_b')
        try:
            p=checked_predict(pd.concat([x,b],ignore_index=True),'academic_compare') if compare_enabled else None
            if p is not None:
                st.dataframe(pd.DataFrame({'Measurement':[LABELS[f] for f in F]+['CO (mg/m³)','NOx (mg/m³)'],'Scenario A':[float(x[f].iloc[0]) for f in F]+[p.CO.iloc[0],p.NOX.iloc[0]],'Scenario B':[float(b[f].iloc[0]) for f in F]+[p.CO.iloc[1],p.NOX.iloc[1]]}),hide_index=True)
                st.write('Change: B minus A')
                for col,t in zip(st.columns(2),['CO','NOX']):
                    col.metric(t.replace('NOX','NOx')+' — Scenario B',f'{p[t].iloc[1]:.3f} mg/m³',f'{p[t].iloc[1]-p[t].iloc[0]:+.3f} mg/m³',delta_color='off')
                st.caption('Differences are model estimates, not validated causal effects or operating recommendations.')
        except ValueError as err: st.error(str(err))
    st.markdown('[Batch prediction and historical scenario search in Professional Edition](https://turbineiq.streamlit.app/)')
else:
    st.header('Results & Conclusions')
    st.write('Main findings: CO is moderately predictable, while NOx is much harder to predict in later years.')
    st.table(pd.DataFrame({'Pollutant':['CO','NOx'],'Deployed model':['Engineered gradient boosting','Gradient boosting'],'2015 R²':[.437,.035],'RMSE (mg/m³)':[1.677,10.934],'MAE (mg/m³)':[1.079,9.036]}))
    st.caption('2015 retrospective results; smaller errors are better.')
    st.subheader('Historical emissions trends')
    for col,t in zip(st.columns(2),['CO','NOX']):
        with col:
            annual=d.groupby('year')[t].mean().reset_index()
            chart(px.line(annual,x='year',y=t,markers=True,title=t.replace('NOX','NOx')+' annual measured emissions',labels={t:'Mean concentration (mg/m³)','year':'Year'}).update_xaxes(dtick=1))
            png(annual.year,annual[t],t+' annual measured emissions','Year','Mean concentration (mg/m³)','results_annual_'+t)
    st.write('Annual shifts demonstrate why chronological evaluation matters. Their causes cannot be identified from these measurements alone.')
    st.subheader('Key findings')
    st.write('Stage 2 CO RMSE improved by 17.9% against linear regression. Selected NOx boosting performed worse than the independent-test baseline. Stage 3 retrospective NOx skill remains weak; no fresh independent test or cross-plant validation is available.')
    st.subheader('Chemical engineering interpretation')
    st.write('CO forms during incomplete oxidation; higher local temperatures may accelerate burnout, depending on mixing, oxygen and residence time. Thermal NOx is sensitive to local flame temperature, oxygen and residence time. TIT and TAT are bulk temperatures, not flame temperatures. Ambient temperature affects inlet density and compressor operation; CDP and TEY reflect compression and load. These are plausible mechanisms, not proven causal relationships.')
    if importance_artifacts_match():
        st.markdown('**Evidence from the deployed-model diagnostics**')
        st.write('For CO, shuffling turbine inlet temperature increased 2015 RMSE by 1.242 mg/m³; shuffling turbine after temperature increased it by 1.104 mg/m³. This is consistent with temperature-dependent oxidation and load effects. For NOx, ambient temperature had the largest permutation impact (+4.625 mg/m³), plausibly reflecting inlet density and operating regime. This association is not chemical causation; the NOx model explains very little of 2015 variation.')
        st.caption('See the Home tab for the complete five-repeat permutation analysis and its limitations.')
    st.subheader('Conclusion and future work')
    st.write('The project demonstrates end-to-end regression, chronological evaluation and interactive engineering analysis. Future work requires fresh independent observations, fuel and combustor measurements and cross-plant validation. This is a research prototype, not a compliance or plant-control system.')
    st.markdown('Dataset: [UCI Gas Turbine CO and NOx Emission Data Set](https://doi.org/10.24432/C5WC95) · [Source code](https://github.com/hanzala-chaudary/TurbineIQ) · [Professional Edition](https://turbineiq.streamlit.app/)')

