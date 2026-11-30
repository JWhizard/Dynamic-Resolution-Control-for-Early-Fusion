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


def test_existing_final_job_is_monitored_without_relaunch():
    assert next_action(dict(final_started=True,final={'stage':'running'},final_alive=True))=='wait'
    assert next_action(dict(final_started=True,final={'stage':'completed'},final_alive=False))=='finish_deliverables'
    assert next_action(dict(final_started=True,final={'stage':'running'},final_alive=False))=='investigate_final'
    assert next_action(dict(final_started=True,final={'stage':'failed'},final_alive=True))=='investigate_final'


def test_agent_failure_is_saved_and_reported_to_service(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    import pytest
    from scripts import check_research_followup as checker

    repo = tmp_path / 'repo'
    (repo / 'docs').mkdir(parents=True)
    (repo / 'docs/RESEARCH_AUTOMATION_INSTRUCTIONS.md').write_text('Scheduled work')
    state = tmp_path / 'state'
    snapshot = {'research': {'stage': 'completed'}, 'controller': {'stage': 'completed'}}

    def run(command, **kwargs):
        if command[0] == 'ssh':
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(snapshot))
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(checker.subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['check', '--repo', str(repo), '--state-dir', str(state)])
    with pytest.raises(SystemExit) as error:
        checker.main()
    assert error.value.code == 7
    assert json.loads((state / 'status.json').read_text())['agent_returncode'] == 7
