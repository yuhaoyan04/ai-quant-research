from index_build.announcement_text import announcement_html_text


def test_archived_html_removes_scripts_and_keeps_issuer_date_and_risk_notice():
    raw='<p>证券代码：000010</p><script>live_quote=9999</script><style>.quote{}</style><p>股票自2006年5月9日起实施风险警示&nbsp;。</p>'.encode()
    text=announcement_html_text(raw)
    assert '000010' in text and '2006年5月9日' in text
    assert 'live_quote' not in text and '.quote' not in text
