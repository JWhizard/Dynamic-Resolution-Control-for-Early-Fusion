from scripts.check_research_followup import next_action


def test_active_training_does_not_start_finalization():
    assert next_action({'research': {'stage': 'running'}, 'research_alive': True,
                        'controller': {'stage': 'waiting_for_dependency'},
                        'controller_alive': True}) == 'wait'


def test_training_done_but_controller_active_still_waits():
    assert next_action({'research': {'stage': 'completed'},
                        'controller': {'stage': 'running'},
                        'controller_alive': True}) == 'wait'


def test_both_completed_allow_review_and_freeze():
    assert next_action({'research': {'stage': 'completed'},
                        'controller': {'stage': 'completed'}}) == 'finalize'


def test_failure_or_dead_worker_is_investigated():
    for stage, alive in [('failed', True), ('dependency_failed', True), ('running', False)]:
        assert next_action({'research': {'stage': stage}, 'research_alive': alive,
                            'controller': {'stage': 'waiting_for_dependency'},
                            'controller_alive': True}) == 'investigate'


def test_missing_queue_does_not_unlock_holdout():
    assert next_action({}) == 'investigate'
