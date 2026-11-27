"""Generate synthetic fixtures for software testing only; never patient data."""
from pathlib import Path
import numpy as np, pandas as pd
from train import fit
ROOT=Path(__file__).resolve().parent

def fixture(n=300):
    r=np.random.default_rng(42); y=r.integers(0,2,n); h=r.uniform(1.5,1.9,n); w=r.uniform(48,95,n)
    return pd.DataFrame({'fam':range(n),'age':r.integers(18,75,n),'zyg':np.where(y==1,1,3),'ht1':h,'ht2':h+r.normal(0,.035+.035*(1-y),n),'wt1':w,'wt2':w+r.normal(0,4+5*(1-y),n)})
if __name__=='__main__':
    path=ROOT/'data'/'synthetic_demo.csv'; fixture().to_csv(path,index=False); fit(path,ROOT/'models'/'demo',demo=True)
