from index_build.newspaper_reference import unique_cent_matches


def test_identifies_unique_cent_and_rejects_non_unique_grid_or_wrong_prior_close():
    assert unique_cent_matches('12.63', '-17.99', '15.40')
    assert not unique_cent_matches('12.63', '-17.99', '23.97')
    assert not unique_cent_matches('1000.00', '0.00', '1000.00')
    assert not unique_cent_matches('12.63', '-17.99', '15.401')
