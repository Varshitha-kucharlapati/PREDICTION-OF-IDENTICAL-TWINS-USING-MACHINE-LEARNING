import numpy as np
import pandas as pd
RAW = ['age','ht1','ht2','wt1','wt2']
FEATURES = ['age','mean_height','height_difference','mean_weight','weight_difference','mean_bmi','bmi_difference']

def valid_rows(frame):
    f = frame[RAW].apply(pd.to_numeric, errors='coerce')
    return (np.isfinite(f).all(axis=1) & f.age.between(18,100) & f.ht1.between(1.1,2.3) & f.ht2.between(1.1,2.3) & f.wt1.between(25,250) & f.wt2.between(25,250))

def transform(frame):
    f = frame[RAW].apply(pd.to_numeric, errors='raise')
    if not valid_rows(f).all():
        raise ValueError('Use adult ages 18–100, heights 1.1–2.3 metres and weights 25–250 kg.')
    b1, b2 = f.wt1/f.ht1**2, f.wt2/f.ht2**2
    return pd.DataFrame({'age':f.age,'mean_height':(f.ht1+f.ht2)/2,'height_difference':abs(f.ht1-f.ht2),'mean_weight':(f.wt1+f.wt2)/2,'weight_difference':abs(f.wt1-f.wt2),'mean_bmi':(b1+b2)/2,'bmi_difference':abs(b1-b2)},index=f.index)[FEATURES]
