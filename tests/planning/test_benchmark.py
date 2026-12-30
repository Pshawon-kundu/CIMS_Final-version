import json
from pathlib import Path
from evaluation.planning_benchmark import audit


def test_family_split_and_audit_coverage():
    root = Path(__file__).resolve().parents[2]
    rows = json.loads((root/'data/planning_benchmark.json').read_text())
    result = audit(rows)
    assert result['families'] == {'development':9, 'test':9, 'adversarial':9}
    assert len(rows) == 54
    for split in ['development', 'test', 'adversarial']:
        assert len({r['category'] for r in rows if r['split']==split}) == 9
    for row in rows:
        assert bool(row['association']) == bool(row['action'])


def test_evaluation_freeze():
    import hashlib
    root = Path(__file__).resolve().parents[2]
    frozen = json.loads((root/'results/planning_evaluation_freeze.json').read_text())
    for name, digest in frozen.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest


def test_existing_main_functions_preserved():
    import ast
    import subprocess
    root = Path(__file__).resolve().parents[2]
    original = ast.parse(subprocess.check_output(['git','show','HEAD:main.py'], cwd=root, text=True))
    current = ast.parse((root/'main.py').read_text(encoding='utf-8'))
    functions = {n.name:ast.dump(n) for n in current.body if isinstance(n,ast.FunctionDef)}
    for node in original.body:
        if isinstance(node, ast.FunctionDef):
            assert ast.dump(node) == functions[node.name], node.name
