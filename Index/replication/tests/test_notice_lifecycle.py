from index_build.announcement_text import notice_lifecycle


def test_official_title_cancellation_marker_differs_from_canceling_a_warning_request():
    assert notice_lifecycle('关于撤销风险警示的公告（已取消）')=='CANCELLED'
    assert notice_lifecycle('关于撤销风险警示的公告（更新后）')=='UPDATED'
    assert notice_lifecycle('关于取消申请撤销风险警示的公告')=='UNMARKED'
