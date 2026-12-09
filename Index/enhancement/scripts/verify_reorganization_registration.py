"""Verify the eligible shareholder class, distribution schedule and aggregate registration for 000615."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import unicodedata

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.sources import digest


DOCUMENTS = {
    'plan': ('implementation.pdf','2025-12-23','1224892490','2025-117',
             '08600fa39c3f2cea495c8420df36cf1499d0fa667647279fb25e861fd2f305e9'),
    'registration': ('1224901146.pdf','2025-12-27','1224901146','2025-124',
                     'a4ce1b7bca71942b85659b3fe337e189a11cbd40df9fee18d785fa4df75a6486'),
}


def verify(source, packet, authorization, output):
    if output.exists():
        raise ValueError('Use a new registration evidence directory')
    validate_files(packet)
    policy=json.loads(authorization.read_text())
    facts={}
    originals={}
    for role,(name,published,article,notice,sha) in DOCUMENTS.items():
        authorized_quality_historical_rows('{"rows":[]}', ['rows'], published, published, policy)
        path=source/name
        if digest(path)!=sha:
            raise ValueError('Original issuer document hash differs')
        content=subprocess.check_output(['pdftotext','-layout','-f','1','-l','3' if role=='plan' else '1',str(path),'-']).decode()
        facts[role]=''.join(unicodedata.normalize('NFKC',content).split()).replace(',','')
        if '证券代码:000615证券简称:*ST美谷公告编号:'+notice not in facts[role]:
            raise ValueError('Issuer or notice identity differs')
        originals[role]=dict(url=f'https://static.cninfo.com.cn/finalpage/{published}/{article}.PDF',sha256=sha,notice=notice)
    plan=facts['plan']
    for term in ['后的514168296股为基数','和段亚娟外的全体股东每10股转增1股',
                 '本次权益分派股权登记日为:2025年12月26日除权除息日为:2025年12月29日',
                 '本次所转增股于2025年12月29日直接记入股东证券账户',
                 '按小数点后尾数由大到小排序依次向股东派发1股','由系统随机排序派发']:
        if term not in plan:
            raise ValueError('Eligible class, dates or implementation rounding rule differs')
    done=facts['registration']
    allocated=re.search(r'其他全体股东分配的股票(\d+)股直接登记在前述股东的股票账户中;其余股票(\d+)股已登记至管理人',done)
    total=re.search(r'转增的(\d+)股股票已全部完成转增',done)
    if not allocated or not total:
        raise ValueError('Missing completed class-level registration')
    holder,administrator=map(int,allocated.groups())
    prior=pd.read_csv(packet/'reorganization_holder_share_allocation.csv')
    case=prior.loc[(prior.instrument_id=='sz.000615') & (prior.trade_date=='2025-12-29')].squeeze(axis=0)
    plan_counts={x['shares'] for x in json.loads(case.old_holder_positive_allocation_json)}
    if plan_counts!={holder} or holder+administrator!=int(total[1]) or int(case.reported_total_new_shares)!=int(total[1]):
        raise ValueError('Completed registrations do not reconcile to plan')
    output.mkdir(parents=True)
    write(output/'summary.json',dict(instrument_id='sz.000615',trade_date='2025-12-29',record_date='2025-12-26',
        eligible_class_shares=514168296,eligible_per_ten_bonus_shares=1,eligible_holder_registered_shares=holder,
        administrator_registered_shares=administrator,total_registered_shares=int(total[1]),
        registration_confirmed_by_issuer_publication='2025-12-27',announced_account_credit_date='2025-12-29',
        fractional_share_rule='largest_remainders_random_ties_until_total_reached',
        named_account_delivery_proved=False,individual_rounding_outcome_proved=False,formal_trading_admission=False,
        new_backtests=0,new_fits=0,strategy_test_state='SEALED',source_documents=originals,
        authorization_sha256=digest(authorization),allocation_packet_manifest_sha256=digest(packet/'manifest.json')))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),files={'summary.json':digest(output/'summary.json')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['source','packet','authorization','output']:
        parser.add_argument('--'+name,required=True,type=Path)
    verify(**vars(parser.parse_args()))
