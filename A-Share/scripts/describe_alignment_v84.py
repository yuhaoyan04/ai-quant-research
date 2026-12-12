"""Resolve library defaults from the fitted objects, including loss-specific initialization."""
import json
from importlib.metadata import version
import joblib
from quant_research.strict_integrity import sha256,require
from train_alignment_v84 import B,CONTROL,task_id,save


def main():
    rows=[]
    for s in json.loads((B/'plan.json').read_text())['specs']:
        folder=CONTROL/f'fits/{s["label"]}__{s["cut"][:4]}__full__catboost__rank__median__tree' if s['variant84']=='control' else B/'fits'/task_id(dict(label=s['label'],cut=s['cut'],variant=s['variant84']))
        r=json.loads((folder/'receipt.json').read_text());require(sha256(folder/'model.joblib')==r['files']['model.joblib'],'Fitted object changed')
        model=joblib.load(folder/'model.joblib')
        rows.append(dict(variant=s['variant84'],label=s['label'],cut=s['cut'],receipt_sha256=sha256(folder/'receipt.json'),resolved_parameters=model.get_all_params()))
    save(B/'effective_model_parameters.json',dict(catboost_version=version('catboost'),source_sha256=sha256(__file__),rows=rows,
        initialization='Native loss defaults retained: RMSE boost_from_average=True; Huber=False. Loss contrast includes that initialization difference.',holdout_accessed=False))


if __name__=='__main__':main()
