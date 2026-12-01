import numpy as np
from experiments.import_native_camera import pair_times,calibration_maps,apply_maps,thermal_grayscale


def test_timestamp_pairs_are_unique_ordered_and_reject_large_skew():
    rows=lambda values:[dict(timestamp_ns=t) for t in values]
    pairs=pair_times(rows([0,200,400,600]),rows([10,210,490,610]),tolerance_ns=30)
    assert [(r['timestamp_ns'],t['timestamp_ns']) for r,t in pairs]==[(0,10),(200,210),(600,610)]


def test_identity_calibration_keeps_geometry_and_normalizes_thermal():
    rgb=np.arange(36,dtype=np.uint8).reshape(3,4,3);ir=np.arange(12,dtype=np.uint8).reshape(3,4)
    maps=calibration_maps((3,4),(3,4),dict(scale=1,theta=0,tx=0,ty=0))
    visible,thermal=apply_maps(rgb,ir,maps)
    assert np.array_equal(visible,rgb)
    assert thermal[0,0]==0 and thermal[-1,-1]==255


def test_translation_crops_only_the_overlap_and_preserves_rgb_location():
    rgb=np.arange(36,dtype=np.uint8).reshape(3,4,3);ir=np.arange(12,dtype=np.uint8).reshape(3,4)
    maps=calibration_maps((3,4),(3,4),dict(scale=1,theta=0,tx=1,ty=0))
    visible,thermal=apply_maps(rgb,ir,maps)
    assert np.array_equal(visible,rgb[:,1:])
    assert thermal.shape==(3,3)


def test_thermal_grayscale_uses_the_service_integer_coefficients():
    source=np.array([[[255,0,0],[0,255,0],[0,0,255],[42,42,42]]],dtype=np.uint8)
    assert thermal_grayscale(source).tolist()==[[28,149,76,42]]
