"""Equal-weight soft voting, without fitting or selecting weights on the test set."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from paired_evaluation import align, paired, PROBS
from analysis import LABELS

def study():
    root=Path('results')
    out=root/'ensembles'
    out.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(root/'test_predictions.csv').set_index('file')
    assert ref.index.is_unique and len(ref)==3404
    files=dict(R='transformer_roberta-base_cleaned_predictions.csv',
               D='transformer_distilroberta-base_cleaned_predictions.csv',
               M='modern_sweep/predictions.csv')
    parts={}
    for key,name in files.items():
        frame=align(pd.read_csv(root/name),ref)
        a=frame[PROBS].to_numpy()
        assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1,rtol=0,atol=1e-6)
        assert np.array_equal(np.array(LABELS)[a.argmax(1)],frame.predicted)
        parts[key]=a
    report=dict(files=files,classes=LABELS,method='Equal arithmetic mean of probabilities',scores={},comparisons={})
    pred={}
    for group in ['R','D','M','RD','RM','DM','RDM']:
        a=np.mean([parts[k] for k in group],axis=0)
        pred[group]=y=np.array(LABELS)[a.argmax(1)]
        if group=='RD':
            old=align(pd.read_csv(root/'ensemble_predictions.csv'),ref)
            assert np.array_equal(y,old.predicted) and np.allclose(a,old[PROBS])
        if group in ('RM','DM','RDM'):
            df=ref[['label']].assign(predicted=y)
            df[PROBS]=a
            df.to_csv(out/(group+'.csv'))
        scores=f1_score(ref.label,y,labels=LABELS,average=None)
        report['scores'][group]=dict(macro_f1=float(scores.mean()),accuracy=float(np.mean(ref.label==y)),
            correct=int((ref.label==y).sum()),f1=dict(zip(LABELS,scores.tolist())),
            matrix=confusion_matrix(ref.label,y,labels=LABELS).tolist())
        print(group,round(scores.mean(),6),int((ref.label==y).sum()))
    for group in ['RM','DM','RDM']:
        for base in ['R','RD']:
            result=paired(ref.label,pred[base],pred[group],draws=100000)
            report['comparisons'][group+'_vs_'+base]=result
            print(group,base,round(result['delta'],6),np.round(result['delta_ci'],6),result['gained'],result['lost'])
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('VERIFIED',len(ref))

if __name__=='__main__':
    study()
