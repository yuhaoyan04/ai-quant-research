import pytest
from index_build.pdf_security_identity import labelled_security_code


def fixture(code='600741',x='150',y='73.7'):
    return ('<html xmlns="http://www.w3.org/1999/xhtml"><body><page>'
        '<word xMin="90" xMax="138" yMin="73.7">证券代码</word>'
        '<word xMin="150.2" xMax="168.2" yMin="73.7">600</word>'
        '<word xMin="168.2" xMax="186.2" yMin="73.7">741</word>'
        f'<word xMin="{x}" xMax="186" yMin="{y}">{code}</word>'
        '</page></body></html>')


def test_geometric_label_recovers_real_word_without_fuzzy_digit_deduplication():
    assert labelled_security_code(fixture())=='600741'
    assert labelled_security_code(fixture('600742'))=='600742'


@pytest.mark.parametrize('text', [fixture('600741600741'),fixture(x='280'),fixture(y='99'),
    fixture().replace('证券代码','债券余额'),fixture().replace('</page>',
    '<word xMin="150" xMax="186" yMin="73.7">600742</word></page>')])
def test_unlabelled_far_away_other_line_or_multiple_issuer_codes_fail_closed(text):
    with pytest.raises(ValueError):labelled_security_code(text)
