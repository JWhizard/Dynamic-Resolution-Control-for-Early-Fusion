from experiments.record_camera_session import clock_summary


def test_clock_report_preserves_fallback_and_does_not_claim_synchronization():
    rows=[dict(camera_type='RGB',timestamp_ms=t,timestamp_source='HARDWARE') for t in [100,300,500]]
    rows += [dict(camera_type='THERMAL',timestamp_ms=t,timestamp_source='SYSTEM') for t in [110,310,310]]
    report=clock_summary(rows)
    assert report['streams']['RGB']['median_interval_ms']==200
    assert report['streams']['THERMAL']['nonincreasing_timestamps']==1
    assert report['timestamp_sources']['THERMAL']=={'SYSTEM':3}
    assert report['hardware_synchronization_verified'] is False
