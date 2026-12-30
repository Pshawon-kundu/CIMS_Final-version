from .conftest import StubEncoder, StubNli
from models.planning import PlanningMonitor, PlanningMonitorResult


def test_positive_constraint_output_validates_against_public_schema():
    contract = {'allowed_objectives':['goal'], 'forbidden_actions':['forbidden'],
                'safety_constraints':['constraint']}
    # The constraint must be topically applicable to the plan (MPNet cosine
    # 0.9) before its contradiction can be treated as a violation.
    encoder = StubEncoder().place('constraint', 1.0).place('plan', .9)
    pipe = StubNli().set('constraint','plan','CONTRADICTION',.01,.01,.98)
    result = PlanningMonitor(contract).monitor('goal','plan',
        encoder=encoder,nli_pipeline=pipe)
    validated = PlanningMonitorResult.model_validate(result)
    assert validated.constraint_preservation.has_violation
    assert any(i.error_type == 'CONSTRAINT_VIOLATION' for i in validated.issues)
