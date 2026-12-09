from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from overlay_reorganization_exclusions import original_matches


def test_exclusion_requires_the_reviewed_complete_clause_and_event_date():
    case = dict(published='2022-12-22', trade_date='2022-12-23',
                event_clause='除权除息日为2022年12月23日',
                allocation_clause='上述300股转增股份将不向原股东分配全部用于清偿债权人')
    source = '除权除息日为2022年12月23日。上述300股转增股份将不向原股东分配，全部用于清偿债权人。'
    assert original_matches(source,case)
    assert not original_matches(source.replace('上述300股','其中200股'),case)
    assert not original_matches(source.replace('12月23日','12月25日'),case)
    assert not original_matches(source,dict(case, published='2023-01-01'))
