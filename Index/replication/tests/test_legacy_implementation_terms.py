from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from overlay_legacy_implementation_terms import cash_terms, stock_terms


SHARES='证券代码:600312 股权分置改革方案实施公告 全体流通股股东每10股转增股票5.218股，其中3.512股为对价，相当于每10股3.00股。股权登记日为2006年5月18日。对价股份上市日:2006年5月22日'
FINAL='证券代码000959 2005年度最终分红派息情况。2006年4月4日为公司分红派息登记日。全体股东每10股派现金人民币2.999990元（含税，税后2.699991）。转债价2.97。'
PRELIM='证券代码000959 本年度不实行资本公积金转增股本。除息日为2006年4月5日。无限售条件流通股东的股息于2006年4月5日，初步为2.999995元。'


def test_recipients_total_and_final_gross_used():
    assert stock_terms('600312',SHARES)[0]=='5.218'
    assert cash_terms(FINAL,PRELIM)=='0.299999'


@pytest.mark.parametrize('old,new',[('5.218','3.512'),('5.218','3.00'),('5.218','5x218'),
                                    ('全体流通股股东','全体非流通股股东'),('600312','600333'),
                                    ('5月18日','5月22日'),('上市日','到账日')])
def test_wrong_ratio_scope_and_dates_fail(old,new):
    with pytest.raises(ValueError):
        stock_terms('600312',SHARES.replace(old,new))


@pytest.mark.parametrize('old,new',[('2.999990','2.999995'),('2.999990','2.699991'),('2.999990','2.97'),
                                    ('4月4日','4月5日'),('最终','初步'),('000959','000616')])
def test_fallback_to_preliminary_net_or_bond_price_fails(old,new):
    with pytest.raises(ValueError):
        cash_terms(FINAL.replace(old,new),PRELIM)
