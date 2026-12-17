import hashlib
from operating_checks import VERSION, read_upload, limits, flags, validate
import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from improve import ROOT, F, load, features, score
from fit_compare import inputs
from monitoring import history_features, predict_window

NAMES = ['Linear Regression','XGBoost','History-Assisted Histogram Gradient Boosting Regressor']
COLORS = ['#92b6ff','#ffbf75','#45dec4']
TARGETS = ['CO','NOX']
LABEL = ['Ambient temperature (°C)','Ambient pressure (mbar)','Relative humidity (%)',
         'Filter pressure drop (mbar)','Exhaust pressure (mbar)','Turbine inlet (°C)',
         'Turbine outlet (°C)','Energy yield (MWh)','Compressor discharge (bar)']
UNIT = 'mg/m³'

@st.cache_resource
def assets():
    folder = ROOT/'models'
    meta = json.loads((folder/'compare.json').read_text())
    models = {}
    for t in TARGETS:
        xgb = XGBRegressor(n_jobs=1)
        xgb.load_model(folder/f'{t}_compare.ubj')
        models[t] = (meta[t],joblib.load(folder/f'{t}_monitor.joblib'),xgb)
    data = load()
    return data[data.year < 2015], data[data.year == 2015], models

def predict(frame, history_x=None):
    models = assets()[2]
    out = {}
    with threadpool_limits(limits=1):
        for t,(m,hist,xgb) in models.items():
            columns = [
                frame[F].to_numpy() @ np.asarray(m['coef']) + m['intercept'],
                xgb.predict(inputs(frame,m['best'][4]))]
            if history_x is not None:
                columns.append(hist.predict(history_x))
            out[t] = np.column_stack(columns)
    return out

@st.cache_data
def retrospective():
    d = assets()[1]
    x = history_features(d).iloc[24:]
    d = d.iloc[24:]
    pred = predict(d,x)
    return pred, {t:pd.DataFrame([score(d[t].values,p) for p in pred[t].T],
                     index=NAMES).rename(columns={'R2':'R²'}).drop(columns='bias') for t in TARGETS}

@st.cache_resource
def training_limits():
    return limits(assets()[0],assets()[2])

@st.cache_data
def reliance(t):
    d = assets()[1]
    x = history_features(d).iloc[24:]
    y = d[t].values[24:]
    model = assets()[2][t][1]
    groups = {
        'Previous emissions': [c for c in x if c.startswith(('CO_', 'NOX_'))],
        'Sensor history & changes': [c for c in x if c.endswith(('_change','_mean4','_lag1','_lag2','_lag4')) and not c.startswith(('CO_', 'NOX_'))]}
    groups['Current sensors & ratios'] = [c for c in x if not any(c in g for g in groups.values())]
    effects = {}
    with threadpool_limits(limits=1):
        base = score(y,model.predict(x))['RMSE']
        for key,cols in groups.items():
            changed = x.copy()
            errors = []
            for seed in range(5):
                changed[cols] = x[cols].sample(frac=1,random_state=seed).to_numpy()
                errors.append(score(y,model.predict(changed))['RMSE']-base)
            effects[key] = float(np.mean(errors))
    return pd.Series(effects).sort_values(ascending=False)

def chart(fig,height=330):
    fig.update_layout(height=height,margin=dict(l=65,r=22,t=24,b=62),showlegend=False,
                      paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#c2d3e8'),hovermode='closest')
    fig.update_xaxes(automargin=True,title_standoff=12,gridcolor='#26384d')
    fig.update_yaxes(automargin=True,title_standoff=12,gridcolor='#26384d')
    st.plotly_chart(fig,use_container_width=True,theme=None,config={'displayModeBar':False})

def table(df):
    st.dataframe(df.rename_axis('Model').reset_index().style.format(
        {c:'{:.4f}' for c in df.columns}),hide_index=True,use_container_width=True)

def home(dev):
    st.subheader('Estimate gas turbine emissions')
    st.write('Use nine operating measurements to estimate carbon monoxide (CO) and nitrogen oxides (NOx).')
    for col,n,tag,description,color in zip(st.columns(3),NAMES,['01   /   BASELINE','02   /   TESTED','03   /   SELECTED'],
        ['Fits a straight-line relationship for each input.','Uses tuned decision trees and the nine current readings.',
         'Adds 24 prior records of sensors and measured emissions.'],COLORS):
        with col.container(border=True):
            st.markdown(f'<small style="color:{color}">{tag}</small>',unsafe_allow_html=True)
            st.markdown(f'**{n}**')
            st.caption(description)
    st.markdown('#### Operating data')
    st.caption('36,733 records · 2011–2015 · UCI Gas Turbine CO and NOx Emission Data Set')
    t = st.radio('Explore emissions',TARGETS,format_func=display,horizontal=True,label_visibility='collapsed')
    data = pd.concat([dev,assets()[1]])
    sample = data.iloc[::12]
    fig = go.Figure(go.Scatter(x=sample.TEY,y=sample[t],mode='markers',
                    marker=dict(color=sample.AT,colorscale='Tealrose',opacity=.65,size=5,
                    showscale=True,colorbar=dict(title='°C',thickness=9,len=.90)),
                    hovertemplate='%{x:.2f} MWh · %{y:.2f} mg/m³<extra></extra>'))
    fig.update_xaxes(title='Turbine energy yield (MWh)')
    fig.update_yaxes(title=f'{display(t)} ({UNIT})')
    chart(fig)
    st.caption('Every 12th observation, colored by ambient temperature.')
    with st.expander('Correlation matrix'):
        corr = data[F+TARGETS].corr(method='pearson')
        labels = F + ['CO', 'NOx']
        from matplotlib import colormaps,colors
        palette = colormaps['RdBu']
        rows = ['<tr><th></th>'+''.join(f'<th scope="col">{c}</th>' for c in labels)+'</tr>']
        for label,values in zip(labels,corr.values):
            cells = []
            for c,value in zip(labels,values):
                rgb = palette((value+1)/2)
                ink = '#fff' if np.dot(rgb[:3],[.2126,.7152,.0722])<.46 else '#091427'
                cells.append(f'<td title="{label} × {c} · {value:.4f}" style="background:{colors.to_hex(rgb)};color:{ink}">{value:.2f}</td>')
            rows.append(f'<tr><th scope="row">{label}</th>'+''.join(cells)+'</tr>')
        st.markdown('<div class="corr-scroll" tabindex="0"><table aria-label="Pearson correlation">'+''.join(rows)+'</table></div>',unsafe_allow_html=True)
        st.caption('Pearson correlation · Red −1 · White 0 · Blue +1')
        st.caption(' · '.join(f'{f} = {l}' for f,l in zip(F,LABEL)))

def display(t):
    return 'NOx' if t=='NOX' else t

def prediction(dev):
    low,high = dev[F].min(),dev[F].max()
    high.AH = min(100.,high.AH)
    demo = assets()[1].reset_index(drop=True)
    eligible = demo.iloc[24:].loc[lambda d: ((d[F]>=low)&(d[F]<=high)).all(axis=1)]
    def preset(q):
        idx = int((eligible.TEY-eligible.TEY.quantile(q)).abs().idxmin())
        st.session_state['demo_row'] = idx
        st.session_state['current_point'] = demo.loc[idx,F].to_dict()
        st.session_state['preset_id'] = st.session_state.get('preset_id',0)+1
    if 'demo_row' not in st.session_state:
        preset(.5)
    st.markdown('#### Operating conditions')
    source = st.radio('History',['2015 demo','Upload history','Sensors only'],horizontal=True)
    for col,n,q in zip(st.columns(3),['Low load','Typical load','High load'],[.1,.5,.9]):
        col.button(n,on_click=preset,args=(q,),use_container_width=True)
    idx = st.session_state['demo_row']
    example = demo.iloc[idx-24:idx][F+TARGETS]
    history_id = ""
    past = None
    if source == '2015 demo':
        past = example
        history_id = f"2015 rows {idx-23}-{idx}"
        st.caption(f'2015 records {idx-23}–{idx} supply the history. Sliders change only the current point.')
    elif source == 'Upload history':
        st.caption('Sequence 1–24, oldest first. Order is checked by sequence only. Include measured CO and NOX in mg/m³.')
        st.download_button('Example history CSV',example.assign(sequence=range(1,25)).to_csv(index=False),'history.csv','text/csv')
        file = st.file_uploader('Previous measurements',type='csv',key='past_csv')
        if file:
            try:
                raw = file.getvalue()
                past = read_upload(raw,history=True)
                history_id = 'sha256:' + hashlib.sha256(raw).hexdigest()
            except ValueError as exc:
                st.error(str(exc))
    if past is None:
        st.caption('The selected model needs 24 prior records. Two sensor models are available.')
    values = {}
    cols = st.columns(3)
    for i,(f,l) in enumerate(zip(F,LABEL)):
        values[f] = cols[i//3].slider(l,float(low[f]),float(high[f]),value=float(st.session_state['current_point'][f]),step=.0001,
                                        format='%.4f',key=f"op_{st.session_state['preset_id']}_{f}")
    st.session_state['current_point'] = values.copy()
    frame = pd.DataFrame([values])
    try:
        validate(frame)
    except ValueError as exc:
        st.error(str(exc))
        return
    risk = flags(frame,assets()[2],training_limits())
    out = predict(frame)
    df = pd.DataFrame({f'{display(t)} ({UNIT})':out[t][0] for t in TARGETS},index=NAMES[:2])
    st.markdown('#### Predictions')
    if past is not None:
        try:
            window = pd.concat([past,frame],ignore_index=True)
            report = json.loads((ROOT/'monitoring_report.json').read_text())
            with threadpool_limits(limits=1):
                values_hist, outside = predict_window(window,{t:m[1] for t,m in assets()[2].items()},report,per_target=True)
            df.loc[NAMES[2]] = [values_hist[t] for t in TARGETS]
            st.markdown('**Selected · History-assisted**')
            for col,t in zip(st.columns(2),TARGETS):
                col.metric(display(t),f'{values_hist[t]:.3f} {UNIT}')
            for t in TARGETS:
                risk[2,t] = pd.Series([outside[t]])
        except (ValueError,OverflowError) as exc:
            st.error(f'History unavailable. {exc}')
    table(df.rename(index={NAMES[2]:'History-assisted HGB'}))
    export = df.assign(Release=VERSION,History=source if len(df)==3 else 'Unavailable',
                       History_ID=history_id if len(df)==3 else '',**values)
    for j,t in enumerate(TARGETS):
        export[t+'_negative'] = df.iloc[:,j]<0
        export[t+'_outside_training'] = [bool(risk[i,t].iloc[0]) for i in range(len(df))]
    for suffix,reason in [('_negative','Physically invalid negative estimate'),('_outside_training','Outside training range')]:
        labels = [f'{["Linear","XGBoost","HGB"][i]} {display(t)}' for i in range(len(df))
                  for t in TARGETS if export[t+suffix].iloc[i]]
        if labels:
            st.warning(reason+' · '+', '.join(labels))
    st.caption('Individual ranges do not guarantee a feasible operating point. Negative estimates are invalid and retained for review.')
    st.download_button('Download comparison',export.to_csv(index_label='Model'),'TurbineIQ.csv','text/csv')
    with st.expander('Batch prediction · two sensor models'):
        st.download_button('CSV template',frame.to_csv(index=False),'inputs.csv','text/csv')
        file = st.file_uploader('Upload operating measurements',type='csv')
        if file:
            try:
                batch = read_upload(file.getvalue())
                results = predict(batch)
                bounds = flags(batch,assets()[2],training_limits())
                batch['Release'] = VERSION
                issues = [[] for _ in range(len(batch))]
                for t in TARGETS:
                    for i,name in enumerate(NAMES[:2]):
                        key = name+' '+display(t)
                        raw = results[t][:,i]
                        batch[key+' (mg/m³)'] = raw
                        for suffix,mask in [('negative',raw<0),('outside training',bounds[i,t])]:
                            batch[key+' '+suffix] = mask
                            for n in np.flatnonzero(mask):
                                issues[n].append(key+' '+suffix)
                batch.insert(0,'Review',[' · '.join(items) or 'No flags' for items in issues])
                count = sum(bool(items) for items in issues)
                if count:
                    st.warning(f'{count} of {len(batch)} rows flagged. Negative results are invalid. Inspect Review before use.')
                st.caption('Preview · first 20 rows. Download includes all flags and raw estimates.')
                st.dataframe(batch.head(20),hide_index=True)
                st.download_button('Download all predictions',batch.to_csv(index=False),'predictions.csv','text/csv')
            except ValueError as exc:
                st.error(str(exc))

def results(dev):
    pred,metrics = retrospective()
    d = assets()[1].iloc[24:]
    t = st.radio('Pollutant',TARGETS,format_func=display,horizontal=True)
    m = metrics[t]
    st.subheader(f'History-assisted HGB · {display(t)}')
    previous = assets()[1][t].shift().iloc[24:].values
    baseline = score(d[t].values,previous)
    st.write(f"R² **{m.iloc[2]['R²']:.4f}** with HGB versus **{baseline['R2']:.4f}** when repeating the last measured value.")
    st.caption('CO can rise with incomplete oxidation. High local flame temperatures favor thermal NOx. Turbine inlet temperature is a proxy for combustion conditions, not a flame measurement.')
    st.caption('2015 retrospective comparison · 7,360 shared observations · Previously inspected data')
    st.caption('Only the selected model uses the previous 24 measured records. The first 24 rows supply initial history.')
    table(m.rename(index={NAMES[2]:'History-assisted HGB'}))
    st.caption('Higher R² is better. Lower RMSE and MAE are better. Both errors are in mg/m³.')
    metric = st.radio('Compare scores',list(m.columns),horizontal=True,label_visibility='collapsed')
    fig = go.Figure(go.Bar(x=['Linear','XGBoost','HGB'],y=m[metric],marker_color=COLORS,
                           text=m[metric],texttemplate='%{text:.4f}',textposition='auto'))
    fig.update_yaxes(title=metric if metric=='R²' else f'{metric} ({UNIT})',rangemode='tozero')
    chart(fig,285)
    with st.expander('Prediction errors'):
        name = st.selectbox('Model',NAMES,index=2)
        i = NAMES.index(name)
        a,p = d[t].values,pred[t][:,i]
        l,r = st.columns(2)
        with l:
            fig = go.Figure(go.Scatter(x=a,y=p,mode='markers',marker=dict(size=3,color=COLORS[i],opacity=.35)))
            bounds = [min(a.min(),p.min()),max(a.max(),p.max())]
            fig.add_scatter(x=bounds,y=bounds,mode='lines',line=dict(dash='dot',color='white'))
            fig.update_xaxes(title='Measured (mg/m³)')
            fig.update_yaxes(title='Predicted (mg/m³)')
            chart(fig)
        with r:
            fig = go.Figure(go.Histogram(x=a-p,marker_color=COLORS[i]))
            fig.update_xaxes(title='Measured − predicted (mg/m³)')
            fig.update_yaxes(title='Records')
            chart(fig)
    with st.expander('Selected model · what drives its predictions?'):
        st.write('HGB combines current operating conditions with changes and recent measurements. Repeating the last reading captures persistence alone.')
        st.caption('Mean increase in RMSE (mg/m³) after shuffling each feature group together five times on the same 2015 rows. Larger increases indicate greater reliance. Shuffling breaks correlations and cannot establish causality.')
        if st.checkbox('Show feature group effects',value=False):
            effects = reliance(t)
            st.table(effects.rename('Δ RMSE').round(4).to_frame())
        st.caption(f"Previous reading · RMSE {baseline['RMSE']:.4f} · MAE {baseline['MAE']:.4f} mg/m³")
    with st.expander('XGBoost · feature importance'):
        xgb = assets()[2][t][2]
        imp = pd.Series(xgb.feature_importances_,index=xgb.get_booster().feature_names).nlargest(8)
        st.table(imp.rename(index=lambda c:c.replace('_',' ')).rename('Relative gain').round(4).to_frame())
        st.caption('Top eight features by split gain. These scores describe XGBoost only.')
    with st.expander('Training details'):
        st.write('Linear Regression and history-assisted boosting use 2011–2014. Monitoring uses earlier measured emissions, never current CO or NOx. Scores reflect different inputs.')
        st.write('XGBoost uses 2011–2014 for CO and 2014 for NOx. We selected settings by mean annual validation RMSE across 2012–2014.')
        st.caption('Annual validation used earlier years. HGB internal early stopping used a random subset of the training period. The 24 earlier records are sequential, with no timestamps to confirm a full day.')
        st.caption('478 archived humidity readings above 100% remain in the training data for reproducibility. None occur in 2015. New inputs are limited to 0–100%.')
        st.caption('These scores describe the fitted models with their individual training windows. Future performance may differ.')

def run(academic):
    st.set_page_config(page_title='TurbineIQ',page_icon='⚙️',layout='wide')
    st.markdown("""<style>
    .block-container{max-width:1080px;padding-top:3.6rem;padding-bottom:2rem}
    div[data-testid="stSlider"]{padding-bottom:.2rem}
    .corr-scroll{max-width:100%;overflow-x:auto}
    .corr-scroll table{width:100%;min-width:715px;border-spacing:0;border-collapse:separate}
    .corr-scroll table :is(th,td){padding:11px 5px;text-align:center;font:500 14px/1.3 sans-serif;font-variant-numeric:tabular-nums;border:0}
    .corr-scroll table th{background:#142339;color:#edf5ff}
    .corr-scroll table th:first-child{position:sticky;left:0}
    h1,h2,h3{letter-spacing:-.035em}
    </style>""",unsafe_allow_html=True)
    st.markdown('## TurbineIQ  :green[•]  '+('Academic' if academic else 'Engineering'))
    page = st.radio('Workspace',['Home','Prediction','Results'],horizontal=True,label_visibility='collapsed')
    dev = assets()[0]
    {'Home':home,'Prediction':prediction,'Results':results}[page](dev)
    st.divider()
    st.caption('UET Lahore · Chemical Engineering · Hanzala Chaudary (2023-CH-231) & Khizar Hayat (2023-CH-207)')
    st.caption('Research prototype only · Unsuitable for plant control or compliance decisions · v11.0')
