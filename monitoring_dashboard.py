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

def chart(fig,height=290):
    fig.update_layout(height=height,margin=dict(l=10,r=18,t=18,b=10),showlegend=False,
                      paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#c2d3e8'),hovermode='closest')
    fig.update_xaxes(gridcolor='#26384d')
    fig.update_yaxes(gridcolor='#26384d')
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
                    showscale=True,colorbar=dict(title='°C',thickness=9)),
                    hovertemplate='%{x:.2f} MWh · %{y:.2f} mg/m³<extra></extra>'))
    fig.update_xaxes(title='Turbine energy yield (MWh)')
    fig.update_yaxes(title=f'{display(t)} ({UNIT})')
    chart(fig)
    st.caption('Every 12th observation, colored by ambient temperature.')
    with st.expander('Correlation matrix'):
        corr = data[F+TARGETS].corr(method='pearson')
        labels = F + ['CO', 'NOx']
        matrix = go.Figure(go.Heatmap(
            z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
            colorscale='RdBu', texttemplate='%{z:.2f}', showscale=False,
            hovertemplate='%{y} × %{x}<br>Pearson r = %{z:.4f}<extra></extra>'))
        ticks = dict(type='category', categoryorder='array', categoryarray=labels,
                     tickmode='array', tickvals=labels, ticktext=labels,
                     automargin=True, fixedrange=True, ticks='', showgrid=False,
                     tickfont=dict(color='#dfebf8', size=12))
        matrix.update_xaxes(**ticks, side='top', tickangle=0)
        matrix.update_yaxes(**ticks, autorange='reversed')
        matrix.update_layout(height=550, margin=dict(l=58,r=14,t=42,b=8),
                             paper_bgcolor='#0B1321', plot_bgcolor='#0B1321')
        st.plotly_chart(matrix,use_container_width=True,theme=None,
                        config={'displayModeBar':False})
        st.caption('Pearson correlation · Red −1 · White 0 · Blue +1')
        st.caption(' · '.join(f'{f} = {l}' for f,l in zip(F,LABEL)))

def display(t):
    return 'NOx' if t=='NOX' else t

def prediction(dev):
    low,high = dev[F].min(),dev[F].max()
    demo = assets()[1].reset_index(drop=True)
    eligible = demo.iloc[24:].loc[lambda d: ((d[F]>=low)&(d[F]<=high)).all(axis=1)]
    def preset(q):
        idx = int((eligible.TEY-eligible.TEY.quantile(q)).abs().idxmin())
        st.session_state['demo_row'] = idx
        for f in F:
            st.session_state['op_'+f] = float(demo.loc[idx,f])
    if 'op_AT' not in st.session_state:
        preset(.5)
    st.markdown('#### Operating conditions')
    source = st.radio('History',['2015 demo','Upload history','Sensors only'],horizontal=True)
    for col,n,q in zip(st.columns(3),['Low load','Typical load','High load'],[.1,.5,.9]):
        col.button(n,on_click=preset,args=(q,),use_container_width=True)
    idx = st.session_state['demo_row']
    example = demo.iloc[idx-24:idx][F+TARGETS]
    past = None
    if source == '2015 demo':
        past = example
        st.caption(f'2015 records {idx-23}–{idx} supply the history. Sliders change only the current point.')
    elif source == 'Upload history':
        st.caption('24 previous records, oldest first. Include measured CO and NOX in mg/m³.')
        st.download_button('Example history CSV',example.to_csv(index=False),'history.csv','text/csv')
        file = st.file_uploader('Previous measurements',type='csv',key='past_csv')
        if file:
            try:
                past = pd.read_csv(file,usecols=F+TARGETS)
                if len(past)!=24:
                    raise ValueError
            except (ValueError,UnicodeError):
                past = None
                st.error('Use exactly 24 rows with all 11 example columns.')
    if past is None:
        st.caption('The selected model needs 24 prior records. Two sensor models are available.')
    values = {}
    cols = st.columns(3)
    for i,(f,l) in enumerate(zip(F,LABEL)):
        values[f] = cols[i//3].slider(l,float(low[f]),float(high[f]),step=.0001,
                                        format='%.4f',key='op_'+f)
    frame = pd.DataFrame([values])
    out = predict(frame)
    df = pd.DataFrame({f'{display(t)} ({UNIT})':out[t][0] for t in TARGETS},index=NAMES[:2])
    st.markdown('#### Predictions')
    if past is not None:
        try:
            window = pd.concat([past,frame],ignore_index=True)
            report = json.loads((ROOT/'monitoring_report.json').read_text())
            with threadpool_limits(limits=1):
                values_hist, outside = predict_window(window,{t:m[1] for t,m in assets()[2].items()},report)
            df.loc[NAMES[2]] = [values_hist[t] for t in TARGETS]
            st.markdown('**Selected · History-assisted**')
            for col,t in zip(st.columns(2),TARGETS):
                col.metric(display(t),f'{values_hist[t]:.3f} {UNIT}')
            if outside:
                st.warning('History or current conditions exceed the training range.')
        except (ValueError,OverflowError) as exc:
            st.error(f'History unavailable. {exc}')
    table(df.rename(index={NAMES[2]:'History-assisted HGB'}))
    if (df.values<0).any():
        st.warning('Negative estimates are physically invalid. Recheck the operating conditions.')
    if ((frame[F]<dev[dev.year==2014][F].min()) | (frame[F]>dev[dev.year==2014][F].max())).any(axis=None):
        st.warning('At least one input is outside the NOx XGBoost training range.')
    st.caption('Presets use observed operating points. Custom combinations may be physically unrealistic.')
    st.download_button('Download comparison',df.assign(History=source if len(df)==3 else 'Unavailable',**values).to_csv(index_label='Model'),
                       'TurbineIQ.csv','text/csv')
    with st.expander('Batch prediction · two sensor models'):
        st.download_button('CSV template',frame.to_csv(index=False),'inputs.csv','text/csv')
        file = st.file_uploader('Upload operating measurements',type='csv')
        if file:
            try:
                batch = pd.read_csv(file,usecols=F)[F].astype(float)
                if batch.empty or not np.isfinite(batch.values).all():
                    raise ValueError
                results = predict(batch)
                for t in TARGETS:
                    for i,name in enumerate(NAMES[:2]):
                        batch[f'{name} {display(t)} ({UNIT})'] = results[t][:,i]
                batch['Outside training bounds'] = ((batch[F]<low)|(batch[F]>high)).any(axis=1)
                st.dataframe(batch.head(20),hide_index=True)
                st.download_button('Download all predictions',batch.to_csv(index=False),'predictions.csv','text/csv')
            except (ValueError,UnicodeError):
                st.error('Use the template with nine numeric columns and no missing values.')

def results(dev):
    pred,metrics = retrospective()
    d = assets()[1].iloc[24:]
    t = st.radio('Pollutant',TARGETS,format_func=display,horizontal=True)
    m = metrics[t]
    st.subheader(f'{m["R²"].idxmax()} leads for {display(t)}')
    st.caption('2015 retrospective comparison · 7,360 shared observations · Previously inspected data')
    st.caption('Only the selected model uses the previous 24 measured records. The first 24 rows supply initial history.')
    table(m.rename(index={NAMES[2]:'History-assisted HGB'}))
    st.caption('Higher R² is better. Lower RMSE and MAE are better. Both errors are in mg/m³.')
    metric = st.radio('Compare scores',list(m.columns),horizontal=True,label_visibility='collapsed')
    fig = go.Figure(go.Bar(x=['Linear','XGBoost','History-assisted HGB'],y=m[metric],marker_color=COLORS,
                           text=m[metric],texttemplate='%{text:.4f}',textposition='auto'))
    fig.update_yaxes(title=metric if metric=='R²' else f'{metric} ({UNIT})',rangemode='tozero')
    chart(fig,235)
    with st.expander('Prediction errors and feature importance'):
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
        st.markdown('**XGBoost feature importance**')
        xgb = assets()[2][t][2]
        imp = pd.Series(xgb.feature_importances_,index=xgb.get_booster().feature_names).nlargest(8).sort_values()
        chart(go.Figure(go.Bar(y=imp.index,x=imp.values,orientation='h',marker_color=COLORS[2])))
        st.caption('Relative split gain measures model reliance. It does not establish causality.')
    with st.expander('Training details'):
        st.write('Linear Regression and history-assisted boosting use 2011–2014. Monitoring uses earlier measured emissions, never current CO or NOx. Scores reflect different inputs.')
        st.write('XGBoost uses 2011–2014 for CO and 2014 for NOx. We selected settings by mean annual validation RMSE across 2012–2014.')
        st.caption('These scores describe the fitted models with their individual training windows. Future performance may differ.')

def run(academic):
    st.set_page_config(page_title='TurbineIQ',page_icon='⚙️',layout='wide')
    st.markdown("""<style>
    .block-container{max-width:1080px;padding-top:3.6rem;padding-bottom:2rem}
    div[data-testid="stSlider"]{padding-bottom:.2rem}
    h1,h2,h3{letter-spacing:-.035em}
    </style>""",unsafe_allow_html=True)
    st.markdown('## TurbineIQ  :green[•]  '+('Academic' if academic else 'Engineering'))
    page = st.radio('Workspace',['Home','Prediction','Results'],horizontal=True,label_visibility='collapsed')
    dev = assets()[0]
    {'Home':home,'Prediction':prediction,'Results':results}[page](dev)
    st.divider()
    st.caption('UET Lahore · Chemical Engineering · Hanzala Chaudary (2023-CH-231) & Khizar Hayat (2023-CH-207)')
    st.caption('Research prototype only · Unsuitable for plant control or compliance decisions · v10.1')
