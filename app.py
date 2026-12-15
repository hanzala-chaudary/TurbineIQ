import streamlit as st
import hashlib
import io
import matplotlib.pyplot as plt
import pandas as pd, numpy as np
import plotly.express as px
from engine import Engine,F,LABELS,ROOT
st.set_page_config(page_title='TurbineIQ | Engineering analytics',page_icon='⚙️',layout='wide')
@st.cache_resource
def get_engine(version): return Engine()
e=get_engine('qa3'); d=e.data
THEMES={
'Graphite':('#171717','#262626','#F5F5F5','#FACC15','#A3A3A3'),
'Arctic':('#F1F5F9','#FFFFFF','#142B40','#087F8C','#D97706'),
'Midnight':('#0B1120','#172337','#E2E8F0','#22D3EE','#FB923C'),
'Blueprint':('#102A43','#183D5D','#E0F2FE','#60A5FA','#FBBF24'),
'Emerald':('#071E19','#12372C','#ECFDF5','#34D399','#FBBF24'),
'Porcelain':('#F4F0E8','#FFFCF6','#302D28','#956B40','#52796F')}
st.sidebar.markdown("""<div style="display:flex;align-items:center;gap:12px"><svg width="44" height="44" viewBox="0 0 48 48"><circle cx="24" cy="24" r="22" fill="#262626" stroke="#FACC15"/><g fill="#FACC15"><path d="M24 22 Q8 20 13 8 Q24 8 27 20Z"/><path d="M26 24 Q28 8 40 13 Q40 24 28 27Z"/><path d="M24 26 Q40 28 35 40 Q24 40 21 28Z"/><path d="M22 24 Q20 40 8 35 Q8 24 20 21Z"/></g><circle cx="24" cy="24" r="4" fill="#fff"/></svg><strong style="font-size:24px">TurbineIQ</strong></div>""",unsafe_allow_html=True)
def toggle_theme():
    st.session_state.appearance='Arctic' if st.session_state.get('appearance','Graphite') not in ['Arctic','Porcelain'] else 'Graphite'
st.sidebar.button('Switch light / dark',on_click=toggle_theme)
theme=st.sidebar.selectbox('Appearance',list(THEMES),key='appearance')
bg,surface,ink,accent,secondary=THEMES[theme]
wide=st.sidebar.toggle('Presentation layout')
st.markdown(f"""<style>
.stApp, [data-testid="stHeader"] {{background:{bg};color:{ink}}}
[data-testid="stSidebar"],[data-testid="stMetric"],[data-testid="stExpander"] {{background:{surface};color:{ink}}}
.stApp p,.stApp h1,.stApp h2,.stApp h3,.stApp label,[data-testid="stMetricValue"] {{color:{ink}}}
.block-container {{padding-top:2.2rem;max-width:{'none' if wide else '1500px'}}}
[data-testid="stMetric"] {{border:1px solid {secondary}55;border-top:3px solid {accent};border-radius:12px;padding:18px;animation:tiq-in .25s ease-out}}
[data-testid="stSidebar"] [role="radiogroup"] label {{padding:8px;border-radius:8px}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:{accent}25}}
.stButton button,.stDownloadButton button {{background:{surface};color:{ink};border:1px solid {secondary}}}
.tiq-hero {{background:{surface};color:{ink};border-left:4px solid {accent};padding:28px;border-radius:12px;margin:12px 0 22px}}
.tiq-flow {{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.tiq-node {{flex:1;min-width:125px;background:{surface};border:1px solid {secondary};border-radius:10px;padding:14px;color:{ink}}}
@keyframes tiq-in {{from {{opacity:.7;transform:translateY(3px)}} to {{opacity:1;transform:translateY(0)}}}}
@media(prefers-reduced-motion:reduce) {{* {{animation:none!important}}}}
[data-baseweb="input"],[data-baseweb="select"] > div {{background:{surface};color:{ink}}}
[data-testid="stNumberInput"] input {{color:{ink};background:{surface}}}
@media(max-width:700px) {{.block-container {{padding:1rem!important}} .tiq-hero {{padding:16px}} [data-testid="stHorizontalBlock"] {{flex-wrap:wrap}} [data-testid="stColumn"] {{min-width: min(100%,220px)}}}}
</style>""",unsafe_allow_html=True)
import plotly.io as pio
import plotly.graph_objects as go
theme_template=go.layout.Template(layout=go.Layout(paper_bgcolor=surface,plot_bgcolor=surface,font=dict(color=ink),colorway=[accent,secondary,'#60A5FA','#34D399','#FB923C'],xaxis=dict(gridcolor=secondary),yaxis=dict(gridcolor=secondary)))
# Plotly grid colors use rgba rather than eight-digit hex.
theme_template.layout.xaxis.gridcolor=secondary
theme_template.layout.yaxis.gridcolor=secondary

def chart(kind,*args,**kwargs):
    kwargs.setdefault('template',theme_template)
    return getattr(px,kind)(*args,**kwargs)
pages=['Overview','Live Predictor','Data Explorer','Model Performance','Explainable AI','Sensitivity Lab','Scenario Analysis','Documentation']
icons=['⌂','◉','▤','▥','◇','∿','⇄','≡']
page=st.sidebar.radio('Workspace',pages,format_func=lambda p:icons[pages.index(p)]+'  '+p,key='workspace')
st.sidebar.divider(); st.sidebar.caption('UET Lahore • Chemical Engineering'); st.sidebar.caption('Khizar Hayat · Hanzala Chaudary'); st.sidebar.caption('Design v2 preview')
st.title(page)
def navigate(target):
    st.session_state.workspace=target
st.caption('TURBINEIQ  /  INDUSTRIAL EMISSIONS ANALYTICS  /  RESEARCH WORKSPACE')
st.warning('Research prototype. NOx generalization is weak; predictions are not suitable for compliance or plant control.')
def inputs(key):
    cols=st.columns(3); values={}
    for i,f in enumerate(F):
        values[f]=cols[i%3].number_input(LABELS[f],value=float(e.dev[f].median()),format='%.4f',key=key+f,help=f'Training range: {e.low[f]:.4f} to {e.high[f]:.4f}')
    return pd.DataFrame([values])
def display(p):
    a,b=st.columns(2); a.metric('Predicted CO',f'{p.CO.iloc[0]:.3f} mg/m³'); b.metric('Predicted NOx',f'{p.NOX.iloc[0]:.3f} mg/m³')
    for col,t in zip((a,b),('CO','NOX')):
        percentile=float((e.dev[t]<=p[t].iloc[0]).mean()*100)
        col.caption(f'{percentile:.1f}th percentile relative to historical measured emissions')
        col.progress(percentile/100)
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
def pdf_export(p,key):
    # Matplotlib PDF backend; no new dependency.
    from matplotlib.backends.backend_pdf import PdfPages
    buf=io.BytesIO()
    with PdfPages(buf) as pdf:
        fig=plt.figure(figsize=(8.27,11.69),facecolor='white')
        fig.text(.08,.94,'TurbineIQ | Engineering research',fontsize=20,weight='bold',color='#142B40')
        fig.text(.08,.90,key.replace('_',' ').title(),fontsize=14)
        fig.text(.08,.85,'Research predictions — not for compliance or plant control.',fontsize=10)
        fig.text(.08,.82,'NOx generalization is weak. Concentrations in mg/m³.',fontsize=10)
        for i,(_,row) in enumerate(p.head(2).iterrows()):
            y=.76-i*.31
            fig.text(.08,y,f'Condition {i+1}: CO {row.CO:.3f} | NOx {row.NOX:.3f}',fontsize=12,weight='bold')
            fig.text(.08,y-.035,f'Outside training range: {row.outside_training_range}',fontsize=10)
            for j,f in enumerate(F):
                fig.text(.08+(j//5)*.47,y-.075-(j%5)*.035,f'{LABELS[f]}: {row[f]:.4f}',fontsize=9)
        fig.text(.08,.06,'UET Lahore | Khizar Hayat · Hanzala Chaudary | Design v2',fontsize=9)
        pdf.savefig(fig); plt.close(fig)
    st.download_button('Download engineering report PDF',buf.getvalue(),key+'.pdf','application/pdf',key='pdf_'+key)
def download(df,key): st.download_button('Download CSV',df.to_csv(index=False),key+'.csv','text/csv',key=key)
if page=='Overview':
    st.markdown('<div class="tiq-hero"><div style="letter-spacing:2px;font-size:12px">GAS TURBINE / EMISSIONS INTELLIGENCE</div><h2>Predict. Investigate. Understand.</h2>Explore combustion emissions using nine measured operating variables and machine learning.</div>',unsafe_allow_html=True)
    st.caption('System boundary: intake to exhaust. Fuel composition and detailed combustor geometry are unavailable.')
    a,b,c=st.columns(3); a.metric('Observations',f'{len(d):,}'); b.metric('Process inputs',9); c.metric('Pollutants',2)
    links=st.columns(3)
    for col,target in zip(links,['Live Predictor','Sensitivity Lab','Scenario Analysis']):
        col.button(target,on_click=navigate,args=(target,),key='quick_'+target)
    st.caption('2015 retrospective evaluation')
    m1,m2=st.columns(2); m1.metric('CO R²','0.437'); m2.metric('NOx R²','0.035')
    st.subheader('Annual emissions trends')
    annual=d.groupby('year')[['CO','NOX']].mean().reset_index()
    for col,t,color in zip(st.columns(2),['CO','NOX'],[accent,secondary]):
        fig=chart('line',annual,x='year',y=t,markers=True,title=('Carbon monoxide' if t=='CO' else 'Nitrogen oxides'),labels={t:'Mean concentration (mg/m³)','year':'Year'},color_discrete_sequence=[color])
        fig.update_layout(height=300,margin=dict(l=10,r=10,t=45,b=10),xaxis=dict(dtick=1))
        col.plotly_chart(fig,use_container_width=True,theme=None,config={'modeBarButtonsToRemove':['toImage']})
        static,ax=plt.subplots(figsize=(6,3))
        ax.plot(annual.year,annual[t],marker='o',color=color); ax.set(xlabel='Year',ylabel='Mean concentration (mg/m³)',title=t); ax.set_xticks(annual.year); static.tight_layout()
        buf=io.BytesIO(); static.savefig(buf,format='png',dpi=160); plt.close(static)
        col.download_button('Download '+t+' chart PNG',buf.getvalue(),t+'_annual.png','image/png')
    with st.expander('Export annual chart data'):
        download(annual,'annual_emissions')
    st.subheader('Gas turbine process boundary')
    st.markdown('<div class="tiq-flow"><div class="tiq-node"><b>01 · Air intake</b><br><small>AT · AP · AH · AFDP</small></div>→<div class="tiq-node"><b>02 · Compression</b><br><small>CDP</small></div>→<div class="tiq-node"><b>03 · Combustion</b><br><small>TIT (turbine inlet)</small></div>→<div class="tiq-node"><b>04 · Expansion</b><br><small>TEY · TAT</small></div>→<div class="tiq-node"><b>05 · Exhaust</b><br><small>GTEP · CO · NOx</small></div></div>',unsafe_allow_html=True)
    stages={'Air intake':['AT','AP','AH','AFDP'],'Compression':['CDP'],'Combustion':['TIT'],'Expansion':['TEY','TAT'],'Exhaust':['GTEP']}
    stage=st.radio('Explore turbine components',list(stages),horizontal=True)
    st.markdown(f"""<svg viewBox="0 0 640 140" width="100%" role="img" aria-label="Conceptual turbine cross section"><path d="M15 40 L130 48 L260 30 L390 30 L510 48 L625 40 L625 100 L510 92 L390 110 L260 110 L130 92 L15 100Z" fill="{surface}" stroke="{ink}"/><path d="M20 70 H620" stroke="{ink}" stroke-width="4"/>{''.join(f'<rect x="{25+i*120}" y="48" width="105" height="44" rx="8" fill="{accent if name==stage else secondary}" opacity=".65"/><text x="{77+i*120}" y="75" text-anchor="middle" font-size="12" fill="{bg}">{name}</text>' for i,name in enumerate(stages))}</svg>""",unsafe_allow_html=True)
    for f in stages[stage]: st.write(f'**{f}** — {LABELS[f]}')
    if stage=='Exhaust': st.caption('CO and NOx are the measured target concentrations.')
    st.caption('Conceptual process schematic; measurement associations are illustrative, not exact sensor locations.')
    st.markdown('CO arises from incomplete oxidation; thermal NOx is sensitive to local flame temperature, oxygen and residence time. Turbine inlet temperature is not the same as flame temperature. Annual changes may reflect unmeasured operating changes.')
elif page=='Live Predictor':
    st.subheader('Operating conditions'); st.caption('Enter the nine measured process variables. Predictions update as inputs change.'); x=inputs('live');
    try:
        p=checked_predict(x,'live')
        if p is not None: display(p); download(p,'single_prediction'); pdf_export(p,'single_prediction')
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
        st.plotly_chart(chart('histogram',sub,x=f,color='year',nbins=50),use_container_width=True,theme=None)
        st.dataframe(sub.describe())
        st.plotly_chart(chart('imshow',sub[F+['CO','NOX']].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r'),use_container_width=True,theme=None)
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
    st.subheader('Stage 3: retrospective rolling-origin evaluation'); st.caption('2015 was previously inspected; not a fresh independent holdout. Models trained through 2014.'); r=pd.read_csv(ROOT/'rolling_results.csv'); t=st.selectbox('Pollutant',['CO','NOX']); st.plotly_chart(chart('line',r[r.target==t],x='year',y='RMSE',color='model',markers=True),use_container_width=True,theme=None); st.dataframe(r[r.target==t],hide_index=True)
    p=pd.read_csv(ROOT/f'{t}_2015_predictions.csv'); s=e.summary[t]; st.write('Selected:',s['model']); st.json(s['2015']); p['residual']=p[t]-p.predicted; fig=chart('scatter',p,x=t,y='predicted',opacity=.25,render_mode='svg'); lo=min(p[t].min(),p.predicted.min()); hi=max(p[t].max(),p.predicted.max()); fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi); st.plotly_chart(fig,use_container_width=True,theme=None); st.plotly_chart(chart('scatter',p,x='predicted',y='residual',opacity=.25,render_mode='svg').add_hline(y=0),use_container_width=True,theme=None); st.write('Positive residual means underprediction. CO bias is −0.959 mg/m³ and NOx bias is +8.079 mg/m³ in 2015 (prediction minus observation). NOx R² of 0.035 means little improvement over the evaluation-year mean benchmark. The shift in annual NOx concentration suggests regime change; fuel composition, combustor settings and maintenance are not recorded, so its cause cannot be identified.'); download(r,'rolling_metrics')
elif page=='Explainable AI':
    t=st.selectbox('Pollutant',['CO','NOX']); st.caption('Stage 2 permutation importance, not the deployed Stage 3 model.'); imp=pd.read_csv(ROOT/f'stage2_results/{t}_importance.csv'); st.dataframe(imp); st.image(str(ROOT/f'stage2_results/{t}_diagnostics.png')); st.markdown('**Engineering interpretation.** CO is a product of incomplete oxidation; higher local temperature can accelerate CO burnout, but residence time, mixing and oxygen availability also matter. TIT and TAT are bulk gas temperatures, not flame temperatures. NOx formation is strongly temperature dependent through thermal nitrogen oxidation; ambient temperature can affect inlet density, compressor work and control schedules. AFDP reflects intake restriction, while CDP and TEY reflect compression and load. These are plausible mechanisms, not causal conclusions. Shuffling correlated inputs measures predictive dependence and may redistribute importance.')
elif page=='Sensitivity Lab':
    x=inputs('sens'); f=st.selectbox('Sweep variable',F,format_func=lambda v:LABELS[v]); grid=np.linspace(e.dev[f].quantile(.05),e.dev[f].quantile(.95),60); sweep=pd.concat([x]*len(grid),ignore_index=True); sweep[f]=grid
    try:
        p=checked_predict(sweep,'sweep')
        if p is not None:
            for t in ['CO','NOX']: st.plotly_chart(chart('line',p,x=f,y=t,labels={t:t+' (mg/m³)',f:LABELS[f]}),use_container_width=True,theme=None)
            st.markdown('**Interpretation:** Compare the slope and plateaus of each predicted curve. Tree models produce piecewise responses; a plateau does not establish physical insensitivity. CO burnout and thermal NOx formation can respond differently to temperature, but the model does not resolve local flame chemistry.'); st.caption('One-at-a-time model sensitivity; holding correlated inputs fixed can create infeasible operating combinations. Not a causal experiment.'); download(p,'sensitivity')
    except ValueError as err: st.error(str(err))
elif page=='Scenario Analysis':
    st.subheader('Compare two operating conditions'); st.write('Scenario A'); a=inputs('a'); st.write('Scenario B'); b=inputs('b')
    try:
        p=checked_predict(pd.concat([a,b],ignore_index=True),'scenarios')
        if p is not None: p.insert(0,'scenario',['A','B']); st.dataframe(p); st.write('Change B minus A (mg/m³)',(p[['CO','NOX']].iloc[1]-p[['CO','NOX']].iloc[0]).to_dict()); download(p,'scenarios'); pdf_export(p,'scenarios')
        if p is not None:
            cols=st.columns(2)
            for col,t in zip(cols,['CO','NOX']):
                base=float(p[t].iloc[0]); new=float(p[t].iloc[1]); delta=new-base
                col.metric(t+' · Scenario B',f'{new:.3f} mg/m³',f'{delta:+.3f} mg/m³',delta_color='off')
                col.caption(f'Relative change: {delta/base*100:+.2f}%' if base!=0 else 'Relative change undefined at zero baseline')
            st.plotly_chart(chart('bar',p.melt(id_vars='scenario',value_vars=['CO','NOX']),x='scenario',y='value',color='scenario',facet_col='variable',labels={'value':'mg/m³'}).update_yaxes(matches=None),theme=None,use_container_width=True)
    except ValueError as err: st.error(str(err))
    st.subheader('Historical operating scenario search'); load=st.slider('Minimum observed energy yield (MWh)',float(e.low.TEY),float(e.high.TEY),float(e.dev.TEY.quantile(.25))); weight=st.slider('Relative CO weight',0.,1.,.5); candidates=e.dev[e.dev.TEY>=load][F]; valid=candidates.AH.between(0,100)&(candidates[['AT','TIT','TAT']]>-273.15).all(axis=1)&(candidates[['AP','CDP','GTEP']]>0).all(axis=1); st.caption(f'Excluded {int((~valid).sum()):,} historical rows failing physical input checks; original dataset and model metrics unchanged.'); candidates=candidates[valid]
    if candidates.empty: st.info('No eligible historical operating conditions.'); st.stop()
    p=e.predict(candidates); p=p[(p.CO>=0)&(p.NOX>=0)]; p['score']=weight*p.CO/e.dev.CO.mean()+(1-weight)*p.NOX/e.dev.NOX.mean(); best=p.nsmallest(10,'score'); st.dataframe(best); download(best,'candidate_scenarios'); st.caption('Ranks historically observed input combinations using normalized predicted emissions; not a validated optimum or operating recommendation.')
else:
    st.markdown('### Methodology\nStage 2 uses 2011–2013 development and 2014–2015 testing. Stage 3 selects models by mean rolling validation RMSE over 2012–2014, then fits through 2014 and evaluates retrospectively on 2015. CO uses engineered boosting; NOx uses boosting. No causal or cross-plant validation is claimed.\n\n### Team\nKhizar Hayat — 2023-CH-207  \nHanzala Chaudary — 2023-CH-231\n\n### Reference\nUCI Gas Turbine CO and NOx Emission Data Set: https://doi.org/10.24432/C5WC95')
