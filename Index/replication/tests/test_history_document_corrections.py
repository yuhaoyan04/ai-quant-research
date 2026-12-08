import pytest
from index_build.history_document_corrections import title_only_result_correction
from index_build.history_rights import historical_actual_rights_result


OLD = '''证券代码:002312 公告编号:2014-070
成都三泰电子实业股份有限公司
配股提示性公告
全部认购数量为72440237股，价格10.14元。'''
NEW = OLD.replace('2014-070','2014-072').replace('配股提示性公告','配股发行结果公告')
MEMO = '''证券代码:002312 公告编号:2014-071
成都三泰电子实业股份有限公司
公司于2014年10月23日在指定媒体披露了2014-070号《配股提示性公告》。
原披露公告名称：配股提示性公告。更正后为：配股发行结果公告。
除公告名称外，该公告其他内容不变。
更正后的2014-072号《配股发行结果公告》全文刊登在2014年10月24日。'''


def test_title_correction_proves_exact_body_equivalence_and_preserves_late_availability():
    result=title_only_result_correction(OLD,NEW,MEMO,'sz.002312')
    assert result['whole_remaining_body_identical']
    assert result['original_fact_publication_date']=='2014-10-23'
    assert result['corrected_document_publication_date']=='2014-10-24'
    assert result['original_cancelled_version_not_controlling']
    assert not result['contemporaneous_download_receipt_proved']


@pytest.mark.parametrize('old,new,memo',[
    (OLD,NEW.replace('72440237','72440238'),MEMO),
    (OLD,NEW.replace('10.14','10.15'),MEMO),
    (OLD,NEW.replace('成都','北京'),MEMO),
    (OLD,NEW,MEMO.replace('2014-070号','2014-069号')),
    (OLD,NEW,MEMO.replace('2014-072号','2014-073号')),
    (OLD,NEW,MEMO.replace('其他内容不变','同时修改数量')),
    (OLD,NEW,MEMO.replace('10月24日','10月23日')),
    (OLD,NEW,MEMO.replace('002312','002313')),
])
def test_title_equivalence_never_admits_numeric_identity_or_version_changes(old,new,memo):
    with pytest.raises(ValueError):title_only_result_correction(old,new,memo,'sz.002312')


RESULT='''配股发行结果公告
中国证券登记结算有限责任公司深圳分公司登记在册，按照每10股配售2股的比例。
发行价格为10.14元/股。
二、发行结果
公司无限售条件流通股股东持股总量为254347311股。
公司有限售条件流通股股东持股总量为115284072股。
公司无限售条件流通股股东有效认购数量为49463978股。
公司有限售条件流通股股东有效认购数量为22976259股。
截至股权登记日（2014年10月14日，R日）收市，三泰电子股东持股总量为369631383股，
截至认购缴款结束日（2014年10月21日，R+5日）有效认购数量为72440237股。
三、配股除权与上市
本公告刊登当日（2014年10月23日，R+7日）即为发行成功的除权基准日，
除权价格依据实际配股比例计算，相当于每10股配1.9597股。'''


def test_domestic_whole_holder_and_disjoint_class_issuance_must_reconcile():
    r=historical_actual_rights_result(RESULT,'2014-10-23')
    assert r['before_A_shares']=='369631383'
    assert r['actual_issued_A_shares']=='72440237'
    assert r['printed_reference_ratios']==['0.19597']
    assert r['offered_holder_ratio']=='0.2'
    assert not r['full_physical_account_admission']


@pytest.mark.parametrize('text',[
    RESULT.replace('369631383股','469631383股'),
    RESULT.replace('72440237股','72440238股'),
    RESULT.replace('22976259股','22976260股'),
    RESULT.replace('深圳分公司登记在册','香港登记在册'),
    RESULT.replace('10月23日','10月24日'),
])
def test_rights_never_substitutes_total_capital_nominal_offer_or_wrong_publication(text):
    with pytest.raises(ValueError):historical_actual_rights_result(text,'2014-10-23')
