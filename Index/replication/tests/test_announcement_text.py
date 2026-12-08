from index_build.announcement_text import announcement_html_text


def test_archived_html_removes_scripts_and_keeps_issuer_date_and_risk_notice():
    raw='<p>证券代码：000010</p><script>live_quote=9999</script><style>.quote{}</style><p>股票自2006年5月9日起实施风险警示&nbsp;。</p>'.encode()
    text=announcement_html_text(raw)
    assert '000010' in text and '2006年5月9日' in text
    assert 'live_quote' not in text and '.quote' not in text
def test_stock_status_scope_does_not_admit_bond_trustee_or_charter_reports():
    from index_build.announcement_text import status_notice_exclusion
    assert status_notice_exclusion('申万宏源证券关于中泰化学股票交易被实施其他风险警示的临时受托管理事务报告')
    assert status_notice_exclusion('保力新：公司章程修订案')
    assert status_notice_exclusion('关于撤销公司股票退市风险警示及其他风险警示的公告') is None
