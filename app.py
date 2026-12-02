from pathlib import Path
import tempfile
import pandas as pd
import numpy as np
import streamlit as st
from forecast import load_weekly
from forecast_v2 import run_v2

st.set_page_config(page_title='AI Supply Chain Dashboard', page_icon='📦', layout='wide')
st.title('AI Supply Chain Dashboard')
st.caption('Machine Learning Demand Forecasting + Inventory Decision Support | Student-built prototype')
root=Path(__file__).parent
with st.sidebar:
    st.header('Data & model execution')
    st.write('Explore the original evaluated results, or upload the UCI Online Retail dataset to retrain the models.')
    uploaded=st.file_uploader('UCI Online Retail (.xlsx or .csv)', type=['xlsx','csv'])
    run=st.button('▶ Train & evaluate models', type='primary', disabled=uploaded is None)
    st.caption('Training uses Random Forest and Ridge Regression; moving average is the non-AI baseline.')

if run and uploaded is not None:
    try:
        with st.spinner('Cleaning data, training models and evaluating 10 held-out weeks…'):
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/uploaded.name
                p.write_bytes(uploaded.getvalue())
                weekly=load_weekly(p)
                scores,preds,future=run_v2(weekly, output=str(Path(tmp)/'results'))
            st.session_state['results']=(scores,preds,future)
            st.session_state['weekly_count']=len(weekly)
        st.success(f'Models trained and evaluated using {st.session_state["weekly_count"]} complete weeks.')
    except Exception as exc:
        st.error(f'Could not run the models: {exc}')

if 'results' in st.session_state:
    scores,preds,future=st.session_state['results']
    st.info('LIVE TRAINING RESULTS — computed from your uploaded dataset')
else:
    scores=pd.read_csv(root/'model_metrics_v2.csv')
    preds=pd.read_csv(root/'test_predictions_v2.csv')
    future=pd.read_csv(root/'next_week_forecast_v2.csv')
    st.info('SAVED EXPERIMENT RESULTS — upload the original dataset and click Train to demonstrate model execution.')

names={'moving_average_units':'4-week moving average','random_forest_units':'Random Forest','ridge_units':'Trend-aware Ridge'}
st.subheader('1 · Model evaluation')
st.write('All methods are compared on the same 10 held-out weeks. Lower MAE and RMSE are better.')
st.dataframe(scores.style.format({'MAE_units':'{:,.2f}','RMSE_units':'{:,.2f}'}),hide_index=True,use_container_width=True)
st.bar_chart(scores.set_index('model')['MAE_units'],x_label='Method',y_label='MAE (units)')
st.subheader('2 · Forecast comparison')
preds['week_ending']=pd.to_datetime(preds['week_ending'])
st.line_chart(preds.set_index('week_ending')[['actual_units','moving_average_units','random_forest_units','ridge_units']])
st.write('One-week-ahead predictions use observed previous weeks. This is not a recursive multi-week forecast.')
st.subheader('3 · Next-week demand forecast')
cols=st.columns(3)
for col,(key,name) in zip(cols,names.items()):
    col.metric(name,f'{float(future.iloc[0][key]):,.0f} units')
st.caption(f'Forecast week ending: {str(future.iloc[0]["week_ending"])[:10]} (historical demonstration period)')
st.subheader('4 · Inventory decision simulator')
st.write('Change the assumptions to see how the forecast affects a replenishment recommendation.')
left,right=st.columns(2)
with left:
    model=st.selectbox('Forecasting method',list(names.keys()),format_func=lambda x:names[x])
    on_hand=st.number_input('On-hand inventory (units)',min_value=0,value=100000,step=10000)
    on_order=st.number_input('On-order inventory (units)',min_value=0,value=0,step=1000)
with right:
    lead=st.number_input('Supplier lead time (days)',min_value=1,value=7,step=1)
    safety=st.number_input('Safety stock (units)',min_value=0,value=20000,step=5000)
    backorders=st.number_input('Backorders (units)',min_value=0,value=0,step=1000)
forecast=float(future.iloc[0][model])
lead_demand=forecast*lead/7
position=on_hand+on_order-backorders
reorder_point=lead_demand+safety
suggested=max(0,int(np.ceil(reorder_point-position)))
a,b,c=st.columns(3)
a.metric('Lead-time demand',f'{lead_demand:,.0f}')
b.metric('Inventory position',f'{position:,.0f}')
c.metric('Suggested order',f'{suggested:,} units')
st.code('Suggested order = max(0, ceil(weekly forecast × lead time / 7 + safety stock − inventory position))')
scenario=pd.DataFrame([{'forecast_method':names[model],'weekly_forecast':forecast,'on_hand':on_hand,'on_order':on_order,'backorders':backorders,'lead_days':lead,'safety_stock':safety,'suggested_order':suggested}])
st.download_button('Download scenario CSV',scenario.to_csv(index=False).encode(),file_name='inventory_scenario.csv',mime='text/csv')
st.divider()
st.caption('Educational prototype. Weekly aggregate sales are a proxy for demand, not unconstrained SKU-level demand. Inventory assumptions are hypothetical. No measured cost savings or real purchase orders are claimed. The inventory calculation is rule-based, not AI.')
