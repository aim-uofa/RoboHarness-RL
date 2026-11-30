"""Read-only completion integrity for benchmark results and replay rows."""
from pathlib import Path

from liteharness.orchestrator.evaluation.evidence_io import EvaluationError, _load


def admission_reasons(root: Path) -> list[str]:
    root = Path(root).resolve()
    try:
        _load(root / 'plan.json')
        result = _load(root / 'result.json')
        status = _load(root / 'status.json')
        reasons = []
        if (result.get('state') != 'completed' or status.get('state') != 'completed'
            or type(result.get('official_success')) is not bool
            or status.get('official_success') is not result['official_success']):
            reasons.append('completed_verdict_unverified')
        if result.get('auxiliary_failures'):
            reasons.append('auxiliary_failure_requires_review')
        run_id = result.get('run_id')
        if not isinstance(run_id, str) or not run_id.strip():
            reasons.append('run_id_missing')
        elif 'run_id' in status and status['run_id'] != run_id:
            reasons.append('run_id_mismatch')
        trace = root / 'agent-events.jsonl'
        if not trace.is_file() or trace.stat().st_size == 0:
            reasons.append('agent_events_missing_or_empty')
        evaluation_path = root / 'evaluation.json'
        if evaluation_path.exists() and _load(evaluation_path).get('status') != 'valid':
            reasons.append('evaluation_not_valid')
        return reasons
    except (EvaluationError, OSError, ValueError, TypeError):
        return ['evidence_missing_or_malformed']
