"""Carry pending model-authorized edits across completed material acquisition.

The original API report is immutable. A separately fingerprinted framework
execution authority projects its still-needed actions into the unchanged native
capacity executor. It is explicitly not a new model response. Source acquisition,
semantic authority and execution receipts retain separate identities.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

POLICY = 'visual-off-mixed-material-handoff-v1'
# Keep the legacy artifact policy ID so existing checkpoints remain readable.
LOCAL = {'adapt_script', 'acquire_and_adapt', 'reclassify_support', 'reroute_only'}
ACQUIRE = {'acquire_material', 'acquire_and_adapt'}
PROJECTION_ONLY = {'narration_text', 'narration_type',
                   'narration_visual_support_requirement', 'writer_editable_beat_id'}


class PendingMixedFeedbackRequiresDiagnosis(RuntimeError):
    pass


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fp(value):
    from auto_video.multi_source.editing.common import fingerprint
    return fingerprint(value)


def _valid(value):
    return isinstance(value, dict) and value.get('fingerprint') == _fp(
        {k: v for k, v in value.items() if k != 'fingerprint'})


def _save(path, value):
    from auto_video.multi_source.editing.common import write_json_atomic
    write_json_atomic(path, value)


def _now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def action_key(decision):
    return _fp(decision)


def pending_kind(report):
    actions = {d.get('action') for d in report.get('decisions', ())}
    return bool(actions.intersection(ACQUIRE) and
                (actions.intersection(LOCAL) or 'acquire_and_adapt' in actions))


def report_candidates(output):
    """Read authentic reports only; never synthesize a model report."""
    output = Path(output)
    paths = [output/'material_feedback_report.json']
    paths += sorted(output.glob('material_acquisition/round_*/material_feedback_authority.json'))
    paths += sorted((output/'mixed_feedback_handoff/registered').glob('*.json'))
    reports = {}
    for path in paths:
        if not path.is_file():
            continue
        value = _read(path)
        if _valid(value) and pending_kind(value):
            reports[value['fingerprint']] = (value, str(path), _sha(path))
    history = output/'material_feedback_history.json'
    if history.is_file():
        for value in _read(history).get('rounds', ()):
            if _valid(value) and pending_kind(value):
                reports[value['fingerprint']] = (value, str(history), _sha(history))
    return list(reports.values())


def register_reports(output):
    """Persist model decisions before an append can archive their context."""
    output = Path(output)
    for report, _path, _digest in report_candidates(output):
        path = output/'mixed_feedback_handoff/registered'/(report['fingerprint']+'.json')
        if not path.exists():
            _save(path, report)
        elif _read(path) != report:
            raise ValueError('immutable mixed material report changed')


def contract_fingerprint(row):
    from auto_video.multi_source.autonomous import pipeline as p
    native = {k: v for k, v in row.items() if k not in PROJECTION_ONLY}
    return p._material_beat_contract_fingerprint(p.NarrativeBeat.from_dict(native))


def _current_documents(output):
    from auto_video.multi_source.autonomous import pipeline as p
    output = Path(output)
    visuals = p.NarrativeBeatDocument.from_dict(_read(output/'visual_beats.json'))
    routes = p.BeatSourceRoutingPlan.from_dict(_read(output/'visual_beat_source_routing.json'))
    parents = p.NarrativeBeatDocument.from_dict(_read(output/'narrative_beats.json'))
    return ({b.beat_id: b.to_dict() for b in visuals.beats}, routes,
            {b.beat_id: b.to_dict() for b in parents.beats})


def _parent_id(decision):
    return str(decision.get('narration_unit_id') or decision.get('writer_editable_beat_id')
               or decision.get('beat_id') or '')


def _completed_added_sources(output, transaction):
    """Verify small typed observations, preserving verified media SHA bindings."""
    from auto_video.multi_source.real_production.ingestion import RealSourceIngestor
    output = Path(output)
    for source in transaction.get('added_sources', ()):
        sid = source['source_id']
        folder = output/'sources'/sid
        state = _read(folder/'stage_state.json')
        budget = _read(folder/'analysis_budget.json')
        progress = _read(folder/'analysis_progress.json')
        if (not _valid(state) or not _valid(budget)
                or budget.get('source_sha256') != source['sha256']
                or progress.get('source_id') != sid
                or progress.get('status') != 'completed'
                or not Path(source['source_path']).is_file()
                or not RealSourceIngestor._can_resume(folder/'stage_state.json',
                    input_fingerprint=state['input_fingerprint'], source_id=sid,
                    transcript_path=folder/'transcript.json',
                    catalog_path=folder/'shot_catalog.json',
                    semantic_path=folder/'semantic_shot_catalog.json')):
            raise ValueError('appended source observation is not complete: '+sid)


def verify_scope(report, visuals, routes, parents, *, statuses=None, expected=None):
    """A signed decision is not authority for changed narration or obligations."""
    statuses, expected = statuses or {}, expected or {}
    source_plan = report['decision_input']['current_plan']
    original_visuals = {v['beat_id']: v for v in source_plan.get('visual_beats', ())}
    original_parents = {v['beat_id']: v for v in source_plan['beats']}
    diagnostics = []
    for decision in report['decisions']:
        if decision['action'] not in LOCAL or statuses.get(action_key(decision)) in {
                'completed', 'resolved_by_fresh_capacity'}:
            continue
        sid, parent_id = decision['beat_id'], _parent_id(decision)
        if decision.get('adaptation_goal') == 'atomic_montage':
            diagnostics.append('atomic montage needs its existing specialized transaction')
        original = original_visuals.get(sid)
        if original is None or sid not in visuals or parent_id not in parents:
            diagnostics.append('deferred visual/parent identity missing: '+sid)
            continue
        if parents[parent_id]['text'] != original_parents[parent_id]['text']:
            diagnostics.append('deferred parent narration changed: '+parent_id)
        wanted = expected.get(sid, {}).get('contract_fingerprint') or contract_fingerprint(original)
        if contract_fingerprint(visuals[sid]) != wanted:
            diagnostics.append('deferred visual contract changed: '+sid)
        # Appending sources explicitly authorizes a locked routing refresh.
        # Route equality would incorrectly discard a still-valid typed local
        # decision for the same narration/obligation. The decision's unchanged
        # target IDs remain bound to the original request's exact source prefix;
        # native routing validation still owns their eventual admission.
        routes.require_route(sid)
    return diagnostics


def build_execution_authority(report, *, current_request_fingerprint, capacity_report,
                              pending_decisions, ownership, current_plan, transaction):
    """Program projection with its own fingerprint; original API JSON is intact."""
    from auto_video.multi_source.autonomous import pipeline as p
    if not _valid(report):
        raise ValueError('original mixed material report fingerprint invalid')
    original_by_key = {action_key(d): d for d in report['decisions']}
    for decision in pending_decisions:
        if (decision['action'] not in LOCAL
                or original_by_key.get(action_key(decision)) != decision):
            raise ValueError('execution action is not an unchanged signed local decision')
    body = copy.deepcopy(report)
    body.pop('fingerprint')
    body.update({
        'artifact_kind': 'framework_deferred_material_execution_authority',
        'execution_policy_version': POLICY,
        'execution_owner': 'native_framework_executor',
        'source_report_fingerprint': report['fingerprint'],
        'source_request_fingerprint': report['request_fingerprint'],
        'source_model_response': copy.deepcopy(report.get('model_response')),
        'actual_acquisition_report_fingerprint': transaction.get(
            'material_binding_authority', {}).get('material_feedback_report_fingerprint'),
        'source_append_transaction_fingerprint': transaction['fingerprint'],
        'request_fingerprint': current_request_fingerprint,
        'capacity_report_fingerprint': capacity_report['fingerprint'],
        'decisions': copy.deepcopy(pending_decisions),
        'narration_adaptation_decisions': p._project_material_feedback_to_narration_units(
            pending_decisions, ownership=ownership, current_plan=current_plan),
        # These describe this local execution batch, never the original model intent.
        'requires_supplement': False, 'supplement_queries': [],
        'manual_resolution_required': False,
        'new_material_decision_calls': 0,
    })
    body['fingerprint'] = _fp(body)
    if body['fingerprint'] == report['fingerprint']:
        raise ValueError('execution identity must differ from original API report')
    return body


def _state_path(output, report):
    return Path(output)/'mixed_feedback_handoff/entries'/(report['fingerprint']+'.json')


def _postconditions(agent, entry, authority):
    visuals, routes, parents = _current_documents(agent.output)
    original_parents = {v['beat_id']: v for v in entry['original_report']['decision_input']['current_plan']['beats']}
    for decision in authority['decisions']:
        sid, key = decision['beat_id'], action_key(decision)
        completed = False
        if decision['action'] in {'adapt_script', 'acquire_and_adapt'}:
            parent_id = _parent_id(decision)
            completed = parents[parent_id]['text'] != original_parents[parent_id]['text']
        elif decision['action'] == 'reclassify_support':
            completed = (visuals[sid]['visual_support_requirement'] == 'contextual_support_allowed'
                         and visuals[sid]['type'] == (decision.get('target_beat_type') or decision['type']))
        elif decision['action'] == 'reroute_only':
            completed = set(routes.require_route(sid).allowed_source_ids) == set(decision['target_source_ids'])
        if completed:
            entry['action_statuses'][key] = 'completed'
        else:
            entry['expected_contracts'][sid] = {
                'contract_fingerprint': contract_fingerprint(visuals[sid]),
                'allowed_source_ids': list(routes.require_route(sid).allowed_source_ids)}


def pending_authority(agent, capacity_report):
    """Return the next applicable pending batch; no models or media operations."""
    from auto_video.multi_source.autonomous import pipeline as p
    output = Path(agent.output)
    register_reports(output)
    transactions = []
    for path in output.glob('material_revisions/round_*/addition.transaction.json'):
        value = _read(path)
        if _valid(value) and value.get('request_fingerprint') == agent.request.fingerprint:
            transactions.append((value, path))
    if not transactions:
        return None
    transaction, txpath = max(transactions, key=lambda x: int(x[0]['sequence']))
    prior_request = _read(txpath.parent/'request.before.json')
    if (not _valid(prior_request)
            or prior_request['fingerprint'] != transaction['prior_request_fingerprint']
            or agent.request.to_dict()['sources'][:len(prior_request['sources'])]
                != prior_request['sources']):
        raise ValueError('source append changed the original source identity prefix')
    reports = [(r, path, digest) for r, path, digest in report_candidates(output)
               if r['request_fingerprint'] == transaction['prior_request_fingerprint']]
    if not reports:
        return None
    report, source_path, source_sha = max(reports,
        key=lambda x: int(x[0].get('decision_sequence', x[0]['round'])))
    path = _state_path(output, report)
    entry = _read(path) if path.exists() else {
        'policy': POLICY, 'original_report': report,
        'source_report_path': source_path, 'source_report_file_sha256': source_sha,
        'source_append_transaction_path': str(txpath),
        'source_append_transaction_fingerprint': transaction['fingerprint'],
        'actual_acquisition_report_fingerprint': transaction.get('material_binding_authority', {}).get('material_feedback_report_fingerprint'),
        'action_statuses': {}, 'expected_contracts': {}, 'executions': [],
    }
    if entry['original_report'] != report:
        raise ValueError('registered source report changed')
    for execution in entry['executions']:
        journal_path = output/'mixed_feedback_handoff/executions'/(execution+'.json')
        journal = _read(journal_path)
        native = next((r for r in agent._capacity_revisions
                       if r.get('revision') == journal.get('native_revision')
                       and r.get('capacity_report', {}).get('fingerprint')
                           == journal['execution_authority']['capacity_report_fingerprint']), None)
        if journal['status'] == 'executing' and native and native.get('status') == 'completed':
            _postconditions(agent, entry, journal['execution_authority'])
            journal.update(status='completed', reconciled_from_native_history=True)
            _save(journal_path, journal)
        elif journal['status'] in {'executing', 'native_failed'}:
            raise PendingMixedFeedbackRequiresDiagnosis(
                'deferred mixed execution needs native checkpoint recovery: '+execution)
    visuals, routes, parents = _current_documents(output)
    # All deferred operations already satisfied by current evidence need no edit.
    infeasible = set(capacity_report.get('infeasible_beat_ids', ()))
    for d in report['decisions']:
        if d['action'] in LOCAL and d['beat_id'] not in infeasible:
            entry['action_statuses'].setdefault(action_key(d), 'resolved_by_fresh_capacity')
    remaining = [d for d in report['decisions'] if d['action'] in LOCAL
                 and entry['action_statuses'].get(action_key(d)) not in {
                     'completed', 'resolved_by_fresh_capacity'}]
    if not remaining:
        entry.update(status='completed_or_resolved', updated_at=_now())
        _save(path, entry)
        return None
    diagnostics = verify_scope(report, visuals, routes, parents,
        statuses=entry['action_statuses'], expected=entry['expected_contracts'])
    acquisition_parents = {_parent_id(d) for d in report['decisions']
                           if d['action'] in ACQUIRE}
    shares_acquisition_parent = any(
        d['action'] in LOCAL and _parent_id(d) in acquisition_parents
        for d in remaining)
    if (shares_acquisition_parent and transaction.get('material_binding_authority', {}).get(
            'material_feedback_report_fingerprint') != report['fingerprint']):
        diagnostics.append('same-parent local edit lacks its exact completed acquisition authority')
    if report.get('decision_provider') != dict(agent.providers.material_feedback_provider.identity()):
        diagnostics.append('material decision provider changed')
    if (report.get('decision_policy_version') != p.MATERIAL_FEEDBACK_DECISION_POLICY_VERSION
            or report.get('maximum_rounds') != agent.material_feedback_max_rounds):
        diagnostics.append('material decision policy or budget changed')
    try:
        _completed_added_sources(output, transaction)
    except (OSError, ValueError, KeyError) as error:
        diagnostics.append(str(error))
    if diagnostics:
        entry.update(status='pending_requires_diagnosis', diagnostics=diagnostics,
                     updated_at=_now())
        _save(path, entry)
        raise PendingMixedFeedbackRequiresDiagnosis('; '.join(diagnostics))
    current_plan = agent._current_plan_provider_payload()
    visual_document, _ = agent._load_edit_visual_contract()
    ownership, _projection = p._material_feedback_visual_ownership(visual_document, current_plan)
    authority = build_execution_authority(report,
        current_request_fingerprint=agent.request.fingerprint,
        capacity_report=capacity_report, pending_decisions=remaining,
        ownership=ownership, current_plan=current_plan, transaction=transaction)
    entry.update(status='pending', updated_at=_now())
    _save(path, entry)
    return entry, authority


def install(output):
    """Install once per process; every agent resolves its own output dynamically."""
    from auto_video.multi_source.autonomous import pipeline as p
    output = Path(output).resolve()
    register_reports(output)
    cls = p.AutonomousMultiSourceAgent
    if getattr(cls, '_material_feedback_append_handoff', False):
        return True
    original_try = cls._try_edit_example_replacement
    original_perform = cls._perform_evidence_capacity_replan
    original_history = cls._write_capacity_repair_history
    original_failed = cls._material_feedback_authority_for_failed_capacity_revision

    def own(agent):
        return hasattr(agent, 'output') and hasattr(agent, 'request')

    def history(agent):
        output = Path(agent.output).resolve()
        active = getattr(agent, '_mixed_feedback_execution', None) if own(agent) else None
        if active and agent._capacity_revisions:
            row = agent._capacity_revisions[-1]
            path = output/'mixed_feedback_handoff/executions'/(active['fingerprint']+'.json')
            journal = _read(path)
            journal.update(native_revision=row['revision'],
                native_revision_path=row['revision_path'],
                native_capacity_report_fingerprint=row['capacity_report']['fingerprint'])
            _save(path, journal)
        return original_history(agent)

    def failed(agent):
        output = Path(agent.output).resolve()
        if own(agent) and agent._capacity_revisions:
            row = agent._capacity_revisions[-1]
            for path in (output/'mixed_feedback_handoff/executions').glob('*.json'):
                journal = _read(path)
                authority = journal['execution_authority']
                if (journal.get('native_revision') != row['revision']
                        or authority['request_fingerprint'] != agent.request.fingerprint
                        or authority['capacity_report_fingerprint'] != row['capacity_report']['fingerprint']):
                    continue
                if not _valid(authority):
                    raise ValueError('deferred execution authority integrity failed')
                return authority
        return original_failed(agent)

    def perform(agent, exc, capacity_report, **kwargs):
        output = Path(agent.output).resolve()
        authority = kwargs.get('material_feedback_report')
        if (not own(agent) or not isinstance(authority, dict)
                or authority.get('artifact_kind') != 'framework_deferred_material_execution_authority'):
            return original_perform(agent, exc, capacity_report, **kwargs)
        if (not _valid(authority)
                or authority['capacity_report_fingerprint'] != capacity_report['fingerprint']
                or authority['request_fingerprint'] != agent.request.fingerprint):
            raise ValueError('deferred execution capacity binding changed')
        path = output/'mixed_feedback_handoff/executions'/(authority['fingerprint']+'.json')
        journal = _read(path) if path.exists() else None
        if journal and not kwargs.get('recover_failed_revision'):
            raise PendingMixedFeedbackRequiresDiagnosis('deferred execution identity already consumed')
        if journal and journal['status'] == 'completed':
            raise PendingMixedFeedbackRequiresDiagnosis('completed deferred execution cannot be retried')
        if journal is None:
            journal = {'policy': POLICY, 'execution_authority': authority,
                       'started_at': _now(), 'status': 'executing'}
        else:
            journal.update(status='executing', native_recovery_at=_now())
        _save(path, journal)
        record_path = output/'mixed_feedback_handoff/entries'/(authority['source_report_fingerprint']+'.json')
        entry = _read(record_path)
        if authority['fingerprint'] not in entry['executions']:
            entry['executions'].append(authority['fingerprint'])
        _save(record_path, entry)
        agent._mixed_feedback_execution = authority
        try:
            result = original_perform(agent, exc, capacity_report, **kwargs)
        except Exception as error:
            journal = _read(path)
            journal.update(status='native_failed', error=f'{type(error).__name__}: {error}')
            _save(path, journal)
            raise
        else:
            _postconditions(agent, entry, authority)
            _save(record_path, entry)
            journal = _read(path)
            journal.update(status='completed', finished_at=_now())
            _save(path, journal)
            return result
        finally:
            agent._mixed_feedback_execution = None

    def try_edit(agent, capacity_report):
        if not own(agent):
            return original_try(agent, capacity_report)
        pending = pending_authority(agent, capacity_report)
        if pending is None:
            return original_try(agent, capacity_report)
        _entry, authority = pending
        # These are the exact native edit-loop gates located immediately after
        # its ordinary source-gap hook. This earlier handoff must obey them too.
        if p._successful_capacity_revision_count(agent._capacity_revisions) >= p.MAX_EVIDENCE_CAPACITY_REPAIRS:
            raise RuntimeError('evidence-capacity replanning exhausted its successful-revision budget')
        if len(agent._capacity_revisions) >= p.MAX_EVIDENCE_CAPACITY_HISTORY_ENTRIES:
            raise RuntimeError('evidence-capacity replanning exhausted its bounded history budget')
        agent._perform_evidence_capacity_replan(
            RuntimeError('pending signed material action after completed source append'),
            capacity_report, material_feedback_report=authority)
        return True

    cls._try_edit_example_replacement = try_edit
    cls._perform_evidence_capacity_replan = perform
    cls._write_capacity_repair_history = history
    cls._material_feedback_authority_for_failed_capacity_revision = failed
    cls._material_feedback_append_handoff = True
    return True
