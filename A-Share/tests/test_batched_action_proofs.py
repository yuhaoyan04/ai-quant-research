from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_batch_adapter_is_identical_to_original_early_return_and_event_proofs():
    from build_action_data_v54 import ORIGINAL,batched_connections
    primary=pd.DataFrame([dict(instrument_id='A',trade_date=pd.Timestamp('2020-06-02'),dividPlanDate='2020-05-20',dividCashPsBeforeTax=.5,dividStocksPs=.2,dividReserveToStockPs=0.)])
    supplemental=pd.DataFrame(columns=['instrument_id','effective_date','notice_date','source','cash','bonus','reserve','rights','rights_price'])
    f=pd.DataFrame([dict(instrument_id='A',trade_date=pd.Timestamp('2020-06-02'),previous_date=pd.Timestamp('2020-06-01'),previous_close=12.,pre_close=12.,reference_ratio=1.) for _ in range(50)])
    f.loc[1,['pre_close','reference_ratio']]=[(12-.5)/1.2,(12-.5)/1.2/12]
    f.loc[2,'previous_date']=pd.NaT
    f.loc[3,'previous_close']=np.nan
    f.loc[4,'previous_close']=0
    f.loc[5,'reference_ratio']=np.nan
    f.loc[6,'pre_close']=1.
    f.loc[6,'reference_ratio']=1/12
    tol=np.full(len(f),.010001)
    original,proof=ORIGINAL(f,primary,supplemental,tol,return_proof=True)
    batched,other=batched_connections(f,primary,supplemental,tol,return_proof=True)
    np.testing.assert_array_equal(original,batched)
    pd.testing.assert_frame_equal(proof,other)
    assert batched.sum()==1
