from geoai.evaluate import expected_calibration_error


def test_expected_calibration_error_is_zero_for_perfectly_calibrated_predictions():
    assert expected_calibration_error([0.5, 0.5], [True, False]) == 0

