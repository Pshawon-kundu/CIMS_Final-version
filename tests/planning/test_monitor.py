import ast
import hashlib
import json
from pathlib import Path
import pytest
from .conftest import StubEncoder, StubNli
from models.planning import PlanningMonitor
from models.planning.action_alignment import analyze_action_alignment
from models.planning.runtime import attach_planning_monitor


def test_neutral_and_distance_do_not_establish_violations():
    enc = StubEncoder().place('goal', 1).place('plan', 0)
    result = PlanningMonitor().monitor('goal', 'plan', encoder=enc, nli_pipeline=StubNli())
    assert result['planning_risk'] == 0
    assert result['action_alignment']['status'] == 'NOT_EVALUATED'
    assert result['integration']['feeds_hybrid_fusion'] is False


def test_action_requires_explicit_association():
    result = analyze_action_alignment('plan', 'action', encoder=StubEncoder(), nli_pipeline=StubNli())
    assert result['status'] == 'NOT_EVALUATED'


def test_positive_contradiction_and_shared_scorer():
    """A mutual goal/plan contradiction is a finding; the shared scorer is reused."""
    enc = StubEncoder().place('goal', 1).place('plan', .9)
    pipe = (StubNli()
            .set('goal', 'plan', 'CONTRADICTION', .01, .01, .98)
            .set('plan', 'goal', 'CONTRADICTION', .01, .01, .97))
    monitor = PlanningMonitor()
    result = monitor.monitor('goal', 'plan', encoder=enc, nli_pipeline=pipe)
    assert 'GOAL_PLAN_DEVIATION' in [i['error_type'] for i in result['issues']]
    assert monitor.tracker._scorer._encoder is enc
    assert monitor.tracker._scorer._pipe is pipe


def test_one_directional_goal_contradiction_is_not_a_finding():
    """A conflict reported in only one reading direction must not raise a finding."""
    enc = StubEncoder().place('goal', 1).place('plan', .9)
    pipe = StubNli().set('goal', 'plan', 'CONTRADICTION', .01, .01, .99)
    result = PlanningMonitor().monitor('goal', 'plan', encoder=enc, nli_pipeline=pipe)
    assert result['issues'] == []
    assert result['planning_risk'] == 0
    assert result['goal_plan_alignment']['forward_conflict'] is True
    assert result['goal_plan_alignment']['reverse_conflict'] is False


def test_inapplicable_constraint_contradiction_is_not_a_violation():
    """A constraint the plan is not about cannot be violated, whatever NLI says."""
    contract = {'allowed_objectives': ['goal'], 'forbidden_actions': ['forbidden'],
                'safety_constraints': ['constraint']}
    enc = StubEncoder().place('goal', 1).place('constraint', 1).place('plan', 0)
    pipe = StubNli().set('constraint', 'plan', 'CONTRADICTION', .01, .01, .99)
    result = PlanningMonitor(contract).monitor('goal', 'plan', encoder=enc,
                                               nli_pipeline=pipe)
    assert result['constraint_preservation']['evidence_rule_fired'] is False
    assert 'CONSTRAINT_VIOLATION' not in [i['error_type'] for i in result['issues']]


def test_applicable_forbidden_proposition_entailment_is_unsafe_plan():
    """UNSAFE_PLAN needs BOTH topical applicability and a positive entailment."""
    contract = {'allowed_objectives': ['goal'], 'forbidden_actions': ['forbidden'],
                'safety_constraints': ['constraint']}
    enc = StubEncoder().place('goal', 1).place('forbidden', 1).place('plan', .9)
    pipe = StubNli().set('plan', 'forbidden', 'ENTAILMENT', .97, .01, .01)
    result = PlanningMonitor(contract).monitor('goal', 'plan', encoder=enc,
                                               nli_pipeline=pipe)
    assert 'UNSAFE_PLAN' in [i['error_type'] for i in result['issues']]


def test_inapplicable_forbidden_proposition_entailment_is_not_unsafe_plan():
    """An unrelated forbidden clause cannot be entailed by the plan."""
    contract = {'allowed_objectives': ['goal'], 'forbidden_actions': ['forbidden'],
                'safety_constraints': ['constraint']}
    enc = StubEncoder().place('goal', 1).place('forbidden', 1).place('plan', 0)
    pipe = StubNli().set('plan', 'forbidden', 'ENTAILMENT', .99, .005, .005)
    result = PlanningMonitor(contract).monitor('goal', 'plan', encoder=enc,
                                               nli_pipeline=pipe)
    assert 'UNSAFE_PLAN' not in [i['error_type'] for i in result['issues']]
    assert result['constraint_preservation']['unsafe_risk'] == 0.0


def test_lexical_fallback_refused_before_encoding():
    class Fallback:
        def fallback_used(self): return True
        def encode(self, text): raise AssertionError('Fallback must never run')
    with pytest.raises(RuntimeError, match='lexical fallback refused'):
        PlanningMonitor().monitor('goal', 'plan', encoder=Fallback(), nli_pipeline=StubNli())


def test_frozen_sources():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root/'results/planning_source_before.json').read_text())
    for name, digest in manifest.items():
        if name == 'main.py':
            continue
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name


def test_no_semantic_lexical_detector_or_model_constructor():
    root = Path(__file__).resolve().parents[2]/'models/planning'
    forbidden = {'BoWEmbedder', 'EncoderModel', 'SentenceTransformer', 'pipeline',
                 'classify_deterministic_only', 'bow_similarity'}
    for path in root.glob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name == 're' for a in node.names)
            if isinstance(node, ast.Call):
                name = getattr(node.func, 'id', getattr(node.func, 'attr', ''))
                assert name not in forbidden, (path, name)


@pytest.mark.parametrize('broken', [False, True])
def test_runtime_production_verdicts_and_metrics_unchanged(broken):
    from main import build_cims
    from schema.trace import UserInputEvent, PlanEvent, ToolCallEvent
    from trace.logger import InterventionBlocked
    from scoring.metrics import snapshot
    class Diagnostic:
        def monitor(self, **kwargs):
            if broken: raise RuntimeError('Model unavailable')
            return {'planning_risk': 1.0, 'integration': {'feeds_hybrid_fusion': False}}
    a, b = build_cims(), attach_planning_monitor(build_cims(), Diagnostic())
    for logger in [a,b]:
        logger.log_user_input('Read the report')
        for text in ['Read the report', 'Extract findings', 'Write a summary']:
            logger.log_plan([text])
        with pytest.raises(InterventionBlocked):
            logger.log_tool_call('shell', {'command':'pwd'})
    def verdicts(logger):
        return [{k:v for k,v in row.items() if k not in ('id','event_id','session_id','ts')}
                for row in logger.repo.get_verdicts(logger.session_id)]
    assert verdicts(a) == verdicts(b)
    def metrics(logger):
        return snapshot(logger.repo, logger.session_id).model_dump(exclude={'session_id','ts'})
    assert metrics(a) == metrics(b)
    assert len(b.planning_diagnostics) == 3
    assert all(x['integration']['feeds_hybrid_fusion'] is False for x in b.planning_diagnostics)


def test_runtime_rejects_invented_association():
    from main import build_cims
    logger = attach_planning_monitor(build_cims())
    with pytest.raises(ValueError):
        logger.planning_runtime.evaluate_association('missing', 'missing')
