"""Version 2: compare rolling average, Random Forest, and trend-aware Ridge.
Uses existing forecast.py from V1 for UCI data cleaning and feature creation.
Forecasts are one-week-ahead with observed prior weeks (not multi-week recursive).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from forecast import make_features, FEATURES

def run_v2(weekly, output='results_v2', test_weeks=10):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    frame=make_features(weekly)
    if len(frame)<=test_weeks+12: raise ValueError('Insufficient weekly history')
    train,test=frame.iloc[:-test_weeks],frame.iloc[-test_weeks:]
    rf=RandomForestRegressor(n_estimators=200,min_samples_leaf=2,max_features=0.8,random_state=42,n_jobs=-1)
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
    rf.fit(train[FEATURES],train.actual)
    ridge.fit(train[FEATURES],train.actual)
    actual=test.actual.to_numpy()
    preds={'4-week moving average':test.rolling_mean_4.to_numpy(),
           'Random Forest':np.maximum(0,rf.predict(test[FEATURES])),
           'Trend-aware Ridge':np.maximum(0,ridge.predict(test[FEATURES]))}
    result=pd.DataFrame({'week_ending':test.index,'actual_units':actual})
    metrics=[]
    for name,values in preds.items():
        key={'4-week moving average':'moving_average_units','Random Forest':'random_forest_units','Trend-aware Ridge':'ridge_units'}[name]
        result[key]=values
        metrics.append({'model':name,'MAE_units':mean_absolute_error(actual,values),'RMSE_units':np.sqrt(mean_squared_error(actual,values))})
    scores=pd.DataFrame(metrics).sort_values('MAE_units').reset_index(drop=True)
    result.to_csv(output/'test_predictions_v2.csv',index=False)
    scores.to_csv(output/'model_metrics_v2.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,5.5))
    ax.plot(test.index,actual,'o-',label='Actual')
    for name,values in preds.items():ax.plot(test.index,values,'--',marker='.',label=name)
    ax.set(title='Weekly Demand: 10-Week Holdout (One-Step-Ahead)',xlabel='Week ending',ylabel='Units sold')
    ax.grid(alpha=.2);ax.legend();fig.autofmt_xdate();fig.tight_layout()
    fig.savefig(output/'forecast_comparison_v2.png',dpi=180);plt.close(fig)
    # Refit models using all available historical observations before next-week forecast.
    rf.fit(frame[FEATURES],frame.actual);ridge.fit(frame[FEATURES],frame.actual)
    next_date=weekly.index[-1]+pd.Timedelta(days=7)
    last=weekly.to_numpy(); w=next_date.isocalendar().week
    future_row=pd.DataFrame([{'lag_1':last[-1],'lag_2':last[-2],'lag_3':last[-3],'lag_4':last[-4],
        'rolling_mean_4':last[-4:].mean(),'week_sin':np.sin(2*np.pi*w/52.18),
        'week_cos':np.cos(2*np.pi*w/52.18),'time_index':len(weekly)}])
    future=pd.DataFrame([{'week_ending':next_date,'moving_average_units':last[-4:].mean(),
        'random_forest_units':max(0,rf.predict(future_row[FEATURES])[0]),
        'ridge_units':max(0,ridge.predict(future_row[FEATURES])[0])}])
    future.to_csv(output/'next_week_forecast_v2.csv',index=False)
    return scores,result,future
