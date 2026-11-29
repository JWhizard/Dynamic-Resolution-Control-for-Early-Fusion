import numpy as np

from experiments.analyze_rgbt_development import evaluate, subset_evaluation, ap, operating_counts, pairwise_iou


def fixture():
    gt = dict(info={}, images=[dict(id=i,width=80,height=80) for i in [10,20,30]],
        categories=[dict(id=3,name='pedestrian')], annotations=[
            dict(id=i,image_id=i,category_id=3,bbox=[1,1,10,10],area=100,iscrowd=0) for i in [10,20,30]])
    predictions = [dict(image_id=10,category_id=3,bbox=[1,1,10,10],score=.9),
                   dict(image_id=20,category_id=3,bbox=[1,1,10,10],score=.25),
                   dict(image_id=20,category_id=3,bbox=[1,1,10,10],score=.24),
                   dict(image_id=30,category_id=3,bbox=[40,40,10,10],score=.8)]
    return gt,predictions


def test_nonprefix_sequence_subset_matches_independent_coco_evaluation():
    gt,predictions=fixture();ev=evaluate(gt,predictions)
    selected={20,30};subset=subset_evaluation(ev,selected)
    tiny=dict(gt,images=[i for i in gt['images'] if i['id'] in selected],
              annotations=[a for a in gt['annotations'] if a['image_id'] in selected])
    direct=evaluate(tiny,[p for p in predictions if p['image_id'] in selected])
    assert subset.params.imgIds==[20,30]
    assert np.allclose(subset.eval['precision'],direct.eval['precision'])
    assert ap(subset)==ap(direct)


def test_operating_counts_respect_one_to_one_matching_and_threshold_boundary():
    gt,predictions=fixture();ev=evaluate(gt,predictions,full=False)
    counts,matched=operating_counts(ev,gt['annotations'])
    assert counts[3][.25]['tp']==2
    assert counts[3][.25]['fp']==1
    assert counts[3][.001]['tp']==2
    assert counts[3][.001]['fp']==2  # duplicate does not recover a second person
    assert counts[3][.25]['recall']==2/3
    assert matched[20]['score']==.25
    assert matched[30]['score']==0


def test_iou_keeps_small_object_geometry_and_handles_no_predictions():
    result=pairwise_iou([[0,0,4,4]],[[1,0,4,4],[0,0,4,4]])
    assert np.allclose(result,[[.6,1]])
    assert pairwise_iou([[0,0,4,4]],[]).shape==(1,0)


def test_candidate_cap_sensitivity_can_find_a_low_ranked_true_positive():
    gt,_=fixture();gt=dict(gt,images=[gt['images'][0]],annotations=[gt['annotations'][0]])
    predictions=[dict(image_id=10,category_id=3,bbox=[40,40,10,10],score=.9) for _ in range(100)]
    predictions.append(dict(image_id=10,category_id=3,bbox=[1,1,10,10],score=.01))
    capped=evaluate(gt,predictions,full=False,categories=[3],max_dets=100)
    expanded=evaluate(gt,predictions,full=False,categories=[3],max_dets=300)
    assert operating_counts(capped,gt['annotations'])[0][3][.001]['tp']==0
    assert operating_counts(expanded,gt['annotations'])[0][3][.001]['tp']==1
