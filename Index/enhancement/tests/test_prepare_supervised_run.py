import json
import pytest
from index_build.sources import digest
from prepare_supervised_run import relocate


def test_relocation_preserves_economics_and_helper_content(tmp_path):
    helper = tmp_path / 'enhancement/scripts/example.py'
    helper.parent.mkdir(parents=True)
    helper.write_text('frozen source')
    protocol = dict(helper_pins={'/other/machine/Index/enhancement/scripts/example.py': digest(helper)},
                    budgets={'predicted_te': .0064}, alpha='unchanged', capital_cny=1e9)
    before = json.dumps(protocol, sort_keys=True)
    relocated = relocate(protocol, tmp_path)
    assert json.dumps(protocol, sort_keys=True) == before
    assert relocated['helper_pins'] == {str(helper): digest(helper)}
    assert {k: v for k, v in relocated.items() if k != 'helper_pins'} == {k: v for k, v in protocol.items() if k != 'helper_pins'}


def test_relocation_rejects_changed_frozen_helper(tmp_path):
    helper = tmp_path / 'helper.py'
    helper.write_text('changed source')
    with pytest.raises(ValueError, match='Pinned helper changed'):
        relocate({'helper_pins': {'/origin/Index/helper.py': '0' * 64}}, tmp_path)
