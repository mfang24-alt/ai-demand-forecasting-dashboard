"""AI Demand Forecasting Assistant: UCI Online Retail weekly sales forecast.
Run: python forecast.py --input 'Online Retail.xlsx' --output results
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

SOURCE = 'https://archive.ics.uci.edu/dataset/352/online+retail'
FEATURES = ['lag_1','lag_2','lag_3','lag_4','rolling_mean_4','week_sin','week_cos','time_index']

def load_weekly(path):
    path = Path(path)
    df = pd.read_excel(path) if path.suffix.lower() in ('.xlsx','.xls') else pd.read_csv(path)
    needed = {'InvoiceNo','InvoiceDate','Quantity','UnitPrice','StockCode'}
    if not needed.issubset(df.columns):
        raise ValueError(f'Missing columns: {sorted(needed-set(df.columns))}')
    df = df.drop_duplicates().copy()
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
    df['UnitPrice'] = pd.to_numeric(df['UnitPrice'], errors='coerce')
    df = df.loc[df.InvoiceDate.notna() & (df.Quantity > 0) & (df.UnitPrice > 0) & ~df.InvoiceNo.astype(str).str.upper().str.startswith('C')]
    # Aggregate all product sales: units per full Monday-Sunday week.
    daily = df.set_index('InvoiceDate')['Quantity'].resample('W-SUN').sum()
    weekly = daily.iloc[1:-1].astype(float)  # exclude incomplete boundary weeks
    if len(weekly) < 30: raise ValueError('At least 30 complete weeks are required')
    return weekly

def make_features(series):
    x = pd.DataFrame({'actual':series.astype(float)})
    for lag in range(1,5): x[f'lag_{lag}'] = x.actual.shift(lag)
    x['rolling_mean_4'] = x.actual.shift(1).rolling(4).mean()
    weeks = x.index.isocalendar().week.astype(int).to_numpy()
    x['week_sin'] = np.sin(2*np.pi*weeks/52.18)
    x['week_cos'] = np.cos(2*np.pi*weeks/52.18)
    x['time_index'] = np.arange(len(x))
    return x.dropna()

def run_forecast(weekly, output='results', test_weeks=10):
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    frame = make_features(weekly)
    if len(frame) <= test_weeks + 12: raise ValueError('Insufficient training weeks')
    train, test = frame.iloc[:-test_weeks], frame.iloc[-test_weeks:]
    model = RandomForestRegressor(n_estimators=200,min_samples_leaf=2,max_features=0.8,random_state=42,n_jobs=-1)
    model.fit(train[FEATURES],train.actual)
    ml = np.maximum(0,model.predict(test[FEATURES]))
    baseline = test['rolling_mean_4'].to_numpy()
    actual = test.actual.to_numpy()
    results = pd.DataFrame({'week_ending':test.index,'actual_units':actual,'baseline_units':baseline,'ml_units':ml})
    results.to_csv(output/'test_predictions.csv',index=False)
    scores = pd.DataFrame([{'model':name,'MAE_units':mean_absolute_error(actual,pred),'RMSE_units':np.sqrt(mean_squared_error(actual,pred))} for name,pred in [('Four-week moving average',baseline),('Random Forest',ml)]])
    scores.to_csv(output/'model_metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5)); ax.plot(test.index,actual,'o-',label='Actual');ax.plot(test.index,baseline,'s--',label='4-week moving average');ax.plot(test.index,ml,'^--',label='Random Forest');ax.set(title='Weekly Demand: Held-out Test Period',xlabel='Week ending',ylabel='Units sold');ax.legend();ax.grid(alpha=.2);fig.autofmt_xdate();fig.tight_layout();fig.savefig(output/'forecast_comparison.png',dpi=170);plt.close(fig)
    # One-step-ahead next-week estimate; model has not observed this target.
    next_date = weekly.index[-1] + pd.Timedelta(days=7)
    last = weekly.to_numpy()
    w = next_date.isocalendar().week
    row = pd.DataFrame([{'lag_1':last[-1],'lag_2':last[-2],'lag_3':last[-3],'lag_4':last[-4],'rolling_mean_4':last[-4:].mean(),'week_sin':np.sin(2*np.pi*w/52.18),'week_cos':np.cos(2*np.pi*w/52.18),'time_index':len(weekly)}])
    # Refit on all known history after holdout evaluation.
    model.fit(frame[FEATURES],frame.actual)
    future = pd.DataFrame([{'week_ending':next_date,'random_forest_units':max(0,model.predict(row[FEATURES])[0]),'moving_average_units':last[-4:].mean()}]);future.to_csv(output/'next_week_forecast.csv',index=False)
    return scores, results, future

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',default='results');args=p.parse_args()
    weekly=load_weekly(args.input);scores,_,future=run_forecast(weekly,args.output)
    print('Weekly observations:',len(weekly));print(scores.to_string(index=False));print('\nNext-week forecast:\n',future.to_string(index=False))

if __name__=='__main__':main()
