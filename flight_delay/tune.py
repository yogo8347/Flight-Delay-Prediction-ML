"""Pick hyper-parameters on a validation window INSIDE the training months (the test months are never touched).
Run: python -m flight_delay.tune Airline_Delay_Cause.csv"""
import sys, warnings; warnings.filterwarnings("ignore"); 
from .data import load_raw, build, time_split
from . import model as M
d=build(load_raw(sys.argv[1] if len(sys.argv) > 1 else "Airline_Delay_Cause.csv"))
tr,te,cut=time_split(d)                 # test is NOT touched below
fit,val,_=time_split(tr,0.2)            # validation = last 20% of the TRAINING months
print("fit",len(fit),"val",len(val))
grid=[dict(n_estimators=n,learning_rate=lr,num_leaves=nl,min_child_samples=mc,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_lambda=rl)
      for n,lr,nl,mc,rl in [(300,.05,31,50,1),(300,.05,15,100,5),(200,.05,15,200,10),(400,.03,7,100,5),(150,.05,7,200,10),(600,.02,15,100,10)]]
for g in grid:
    r=M.evaluate(fit,val,g); c,rg=r["classification"],r["regression"]
    print(f"leaves {g['num_leaves']:2d} n {g['n_estimators']:3d} lr {g['learning_rate']} mc {g['min_child_samples']:3d} l2 {g['reg_lambda']:4}: clf val AUC {c['roc_auc']:.4f} (train {c['train_roc_auc']:.3f}) | reg val MAE {rg['mae']:.3f} R2 {rg['r2']:.3f} (train R2 {rg['train_r2']:.3f})")
