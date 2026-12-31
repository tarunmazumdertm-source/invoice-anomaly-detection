"""Flag unusual invoices for human review, not fraud allegations."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score
from common import SEED

TITLE="Invoice anomaly detection — accounts payable"

def make_data(n, seed, anomaly_rate):
    r=np.random.default_rng(seed)
    amount=r.lognormal(7.7,.7,n)
    ratio=r.normal(1,.035,n)
    days=r.integers(10,61,n)
    duplicate=r.binomial(1,.015,n)
    labels=r.binomial(1,anomaly_rate,n)
    ix=labels==1; kind=r.integers(0,3,n)
    amount[ix & (kind==0)]*=5
    ratio[ix & (kind==1)]+=r.uniform(.35,.8,sum(ix & (kind==1)))
    duplicate[ix & (kind==2)]=1
    days[ix & (kind==2)]=1
    return pd.DataFrame({"log_amount":np.log(amount),"po_amount_ratio":ratio,
                         "payment_due_days":days,"duplicate_reference":duplicate,"anomaly":labels})

def run(use_llm=False):
    train=make_data(1500,SEED,.0); val=make_data(600,SEED+1,.04); test=make_data(800,SEED+2,.06)
    f=["log_amount","po_amount_ratio","payment_due_days","duplicate_reference"]
    model=IsolationForest(n_estimators=150,random_state=SEED,contamination=.06).fit(train[f])
    val_scores=-model.score_samples(val[f]); threshold=float(np.quantile(val_scores,.92))
    p=-model.score_samples(test[f]); flag=p>=threshold
    top=test[f].copy();top["invoice_id"]=[f"DEMO-{i:04d}" for i in range(len(test))]
    top["anomaly_score"]=p
    return {"project":TITLE,"data":"Synthetic invoices with injected unusual patterns; not real fraud data.",
        "evaluation":{"average_precision":float(average_precision_score(test.anomaly,p)),
                      "precision":float(precision_score(test.anomaly,flag,zero_division=0)),
                      "recall":float(recall_score(test.anomaly,flag,zero_division=0)),
                      "review_rate":float(np.mean(flag)),"test_count":len(test)},
        "split":"Clean synthetic training records; validation score quantile sets review capacity; independent test.",
        "example_reviews":top.nlargest(6,"anomaly_score").round(3).to_dict("records"),
        "decision":"Flag records for accounts-payable review. Never label a supplier fraudulent or block payment automatically."}
