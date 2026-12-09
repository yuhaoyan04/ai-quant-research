"""Synthetic regressions separating direct reform shares from other value terms."""
import importlib.util
from pathlib import Path
from decimal import Decimal
import pytest

SCRIPT=Path(__file__).resolve().parents[2]/'enhancement/scripts/overlay_reform_holder_components_v15.py'
SPEC=importlib.util.spec_from_file_location('reform_components_v15',SCRIPT)
v15=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(v15)

def case(code):return next(x for x in v15.CASES if x['id']==code)

def test_600656_only_adds_two_direct_share_legs_not_asset_or_profit_equivalence():
    c=case('sh.600656')
    text='全体股东每10股转增2.3股。公司以现有流通股本82,045,583股为基数，向全体流通股股东每10股定向转增0.7股。执行表：流通股82,045,583 5,743,191。总体对价水平相当于流通股股东每10股获得不低于4.69股。实际控制人及第二大股东将其合计持有的方达环宇51%的股权无偿注入上市公司。'
    x=v15.parse(c,text)
    assert x['share']==Decimal('0.3') and x['per_ten']==Decimal('3.0')
    assert len(x['components'])==2 and '4.69' in x['comparison_only']
    assert 'not confirmed paid' in x['separate_nonshare_terms'][1]
    with pytest.raises(ValueError):v15.parse(c,text.replace('0.7股','7股'))

def test_600785_excludes_preceding_august_stock_transfer_and_keeps_put_right_separate():
    c=case('sh.600785')
    current='物美商业向全体流通股股东每10股免费派送10份认沽权利，行权价格为10.02元。股权分置改革方案实施股权登记日及实施日为2006年8月31日。公司股票复牌日：2006年9月1日；本次资本公积金转增股份亦在该日上市流通。2007年5月29日登记在册的全体无限售条件的流通股股东在认沽权利的行权日，即2007年5月31日以10.02元行权。'
    prior='公司以资本公积金按照10:2的比例向全体股东转增股份。股权登记日：2006年8月25日。除权日：2006年8月28日。转增股份将于2006年8月28日直接计入股东帐户。'
    x=v15.parse(c,current,prior)
    assert x['share']==0 and x['prior_share_action']['shares_per_ten']=='2'
    assert x['prior_share_action']['belongs_to_target_event'] is False
    assert x['separate_nonshare_terms'][0]['warrants_per_ten']=='10'
    with pytest.raises(ValueError):v15.parse(c,current,prior.replace('直接计入','延迟计入'))

def test_600867_keeps_actual_five_shares_separate_from_272_equivalent():
    c=case('sh.600867')
    text='流通股股东每10股将获付1股公司股份。非流通股股东共支付15,769,728股公司股份。现有流通股股本157,697,280股为基数。流通股股东每持有10股流通股将获得4股的转增股份。相当于流通股股东每10股将共计获付相当于2.72股的对价。'
    x=v15.parse(c,text)
    assert x['share']==Decimal('.5') and x['per_ten']==5
    assert [a['shares_per_ten'] for a in x['components']]==['1','4']
    assert '2.72' in x['comparison_only']
    with pytest.raises(ValueError):v15.parse(c,text.replace('获付1股','获付2股'))

def test_600608_uses_recipient_total_and_reserve_leg_not_payer_rate_or_asset_equivalent():
    c=case('sh.600608')
    text='流通股股东每持有10股流通股股票将获得4.65股股票。其它五家非流通股股东采用送股方式，每10股送出1.5股，共向流通股股东送出2,544,570股。二、流通股169,638,021。全体流通股股东每10股定向转增4.5股。探矿权评估价值为8485万元。相当于流通股股东每10股将共获付1.85股对价。'
    x=v15.parse(c,text)
    assert x['share']==Decimal('.465') and x['per_ten']==Decimal('4.65')
    assert x['payer_basis_shares_per_ten']=='1.5'
    assert x['components'][0]['shares_per_ten']=='0.15'
    assert '1.85' in x['comparison_only'] and 'not_per_account_stock' in x['separate_nonshare_terms'][0]
    with pytest.raises(ValueError):v15.parse(c,text.replace('4.65股','46.5股'))
