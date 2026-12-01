"""Bounded, model-owned editorial recovery for planning and edit source gaps."""
from dataclasses import replace
from pathlib import Path
import re
import shutil
from typing import Mapping

from jsonschema import Draft202012Validator, ValidationError

from auto_video.multi_source.editing.common import fingerprint, load_json, write_json_atomic
from auto_video.narration_authority.authority import (
    AUTHORITY_SCHEMA_VERSION, NarrationAuthorityError, NarrationRevisionRequest,
    apply_local_patchset_with_rebased_units, bind_v1_authoring_narration_units,
    finalize_candidate, text_sha256, validate_bound_narration_units,
)
from auto_video.narration_authority.backend import canonical_from_text

POLICY = 'planning-source-gap-editorial-recovery-v1'
ANCHOR_POLICY = 'source-gap-scoped-api-anchor-updates-v1'


class PlanningGapRevisionBudgetExhausted(NarrationAuthorityError):
    """The local Writer budget is spent; other recovery budgets remain independent."""



def _infer_validated_json(backend, *, response_schema, domain_validator=None, **kwargs):
    # Keep the complete authority schema locally, but use the established
    # provider projection on the wire. Responses rejects uniqueItems.
    from .providers import _provider_compatible_schema

    wire_schema = _provider_compatible_schema(response_schema)

    def require_wire_properties(value):
        if isinstance(value, dict):
            if value.get('type') == 'object' and isinstance(value.get('properties'), dict):
                value['required'] = list(value['properties'])
            for child in value.values():
                require_wire_properties(child)
        elif isinstance(value, list):
            for child in value:
                require_wire_properties(child)

    # Strict Responses requires every property on the wire. The persisted
    # schema retains optional fields so older audited decisions remain valid.
    require_wire_properties(wire_schema)
    result = dict(backend.infer_json(
        **kwargs, response_schema=wire_schema))
    Draft202012Validator(response_schema).validate(result)
    if domain_validator is not None:
        domain_validator(result)
    return result


def _allowed_strings(values):
    values = list(dict.fromkeys(values))
    if values:
        return {'type': 'array', 'items': {'type': 'string', 'enum': values},
                'uniqueItems': True}
    # An empty enum is not a valid JSON Schema. Empty obligation sets allow
    # only the empty array; they must not accidentally permit invented IDs.
    return {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 0,
            'uniqueItems': True}


def _infer_editorial_decision(backend, *, directory, validator, **kwargs):
    """One bounded correction for an invalid editorial decision, before Writer."""
    previous = sorted(directory.glob('invalid_decision_*.json'))
    # A corrected local validator may accept an already model-authored result.
    # The caller's directory binds request, evidence, parent and provider; every
    # cached result must pass the current complete schema and domain checks.
    for path in reversed(previous):
        cached = load_json(path).get('decision')
        if not isinstance(cached, dict):
            continue
        try:
            Draft202012Validator(kwargs['response_schema']).validate(cached)
            validator(cached)
        except (NarrationAuthorityError, ValidationError):
            continue
        return cached
    prior_attempt = max((int(path.stem.rsplit('_', 1)[1]) for path in previous), default=0)
    feedback = None
    for attempt in range(1, 3):
        payload = dict(kwargs['user_payload'])
        if feedback is not None:
            payload['validation_feedback'] = feedback
        received = None

        def validate(result):
            nonlocal received
            received = result
            validator(result)

        try:
            return _infer_validated_json(backend, **{**kwargs, 'user_payload': payload},
                                        domain_validator=validate)
        except (NarrationAuthorityError, ValidationError) as error:
            feedback = str(error)[:1600]
            write_json_atomic(directory / f'invalid_decision_{prior_attempt + attempt:02d}.json',
                              {'decision': received, 'validation_error': feedback})
            if attempt == 2:
                raise


def _bounded_evidence_items(items, bound, *, adjacent_context=False):
    if len(items) <= bound:
        return list(items)
    indices = {round(i*(len(items)-1)/(bound-1)) for i in range(bound)}
    if adjacent_context:
        # Timestamped ASR splits an explanation across adjacent segments. Keep
        # the immediate neighbors of every sampled anchor so a report title
        # cannot be exposed without the figures explained in the next segment.
        indices = {j for i in indices for j in (i-1, i, i+1) if 0 <= j < len(items)}
    return [items[i] for i in sorted(indices)]


def _archive_rejected_local_revision(directory):
    pending_path = directory/'rejected_review_pending.json'
    if not pending_path.is_file():
        return
    pending = load_json(pending_path)
    archive = directory/('rejected_'+pending['writer_fingerprint'][:16])
    archive.mkdir(exist_ok=True)
    for name in ('decision.json', 'writer.json', 'review.json', 'authority.json'):
        source = directory/name
        target = archive/name
        if source.is_file():
            if target.is_file() and load_json(source) != load_json(target):
                raise NarrationAuthorityError('rejected source-gap checkpoint identity mismatch')
            if not target.is_file():
                shutil.copy2(source, target)
    # Persist feedback before clearing only unaccepted transaction checkpoints.
    # The original canonical authority has never been changed at this point.
    write_json_atomic(directory/'review_feedback.json',pending)
    for name in ('decision.json', 'writer.json', 'review.json', 'authority.json'):
        (directory/name).unlink(missing_ok=True)
    pending_path.unlink()


def _missing_retained_anchors(text, anchors):
    # Match the existing adaptive-script critic, including punctuation/spacing.
    normalize = lambda value: ''.join(c.casefold() for c in value if c.isalnum())
    normalized = normalize(text)
    return tuple(anchor for anchor in anchors if normalize(anchor) not in normalized)


def _record_anchor_rejection(directory, writer, decision, missing):
    review = {
        'user_requirements_preserved': False,
        'validation_scope': 'retained_script_anchors_only',
        'reason': 'Retain these unreleased script anchors in the bounded Writer replacement: '
                  + ', '.join(missing),
    }
    write_json_atomic(directory/'rejected_review_pending.json', {
        'validation_source': 'local_retained_anchor_check',
        'missing_retained_anchors': list(missing),
        'review': review, 'previous_decision': decision,
        'writer_fingerprint': writer['fingerprint'],
    })


def _retained_released_entities(units, decision):
    # Release concerns the missing example in the authorized units. The same
    # word may occur legitimately in an unchanged unit that Writer cannot edit.
    target_ids = set(decision['target_unit_ids'])
    target_text = '\n'.join(unit['text'] for unit in units if unit['unit_id'] in target_ids)
    return tuple(entity for entity in decision['released_entities']
                 if mentioned(entity, target_text))


def _record_example_rejection(directory, writer, decision, retained):
    write_json_atomic(directory/'rejected_review_pending.json', {
        'validation_source': 'local_released_example_check',
        'retained_released_entities': list(retained),
        'review': {
            'replacement_facts_supported': False,
            'validation_scope': 'released_examples_in_authorized_units_only',
            'reason': 'Remove the released unsupported example from the authorized replacement units: '
                      + ', '.join(retained)
                      + '. Preserve all non-target units byte-exactly; their wording is not prohibited.',
        },
        'previous_decision': decision, 'writer_fingerprint': writer['fingerprint'],
    })


def _evidence_rows(evidence, stage):
    rows = []
    for pack in evidence:
        for kind, items in [('verified_shot', pack.shots), ('transcript_segment', pack.segments)]:
            bound = 32 if kind == 'verified_shot' else 24
            items = _bounded_evidence_items(items, bound,
                adjacent_context=(kind == 'transcript_segment' and stage == 'plan'))
            for row in items:
                if row.get('qualified_id'):
                    rows.append({'evidence_id': row['qualified_id'], 'source_id': pack.source_id,
                                 'kind': kind, 'description': str(row.get('description', ''))[:1200],
                                 'text': str(row.get('text', ''))[:800], 'start': row.get('start'), 'end': row.get('end')})
    return rows


def restore_staged_planning_authority(provider, request, evidence, context, overrides):
    """Restore a reviewed, uncommitted Writer result before another fresh draft."""
    base_artifact = overrides.get('canonical_narration_base')
    if (not isinstance(base_artifact, Mapping) or overrides.get('canonical_narration_final')
            or not context.get('checkpoint_dir')):
        return None
    expected = {
        'policy': POLICY, 'request': request.fingerprint,
        'evidence': fingerprint(_evidence_rows(evidence, 'plan')),
        'provider': dict(provider.identity()), 'consumed_rounds': context['consumed_rounds'],
        'stage': 'plan',
    }
    matching = []
    for path in Path(context['checkpoint_dir']).glob('*/authority.json'):
        saved = load_json(path)
        if saved.get('fingerprint') != fingerprint({k:v for k,v in saved.items() if k!='fingerprint'}):
            raise NarrationAuthorityError('source-gap staged authority cache mismatch')
        identity = saved['input_identity']
        if any(identity.get(k) != value for k,value in expected.items()):
            continue
        result = saved['result']
        if result['canonical_narration_base'] != base_artifact:
            continue
        final = result['canonical_narration_final']
        effective_projection(canonical(base_artifact,request.language),final)
        effective_anchors(request, final)
        matching.append((result, identity))
    if len({r[0]['canonical_narration_final']['full_text_sha256'] for r in matching}) > 1:
        raise NarrationAuthorityError('multiple incompatible staged source-gap authorities')
    if not matching:
        return None
    result, identity = matching[0]
    final = result['canonical_narration_final']
    missing = _missing_retained_anchors(final['full_text'], effective_anchors(request, final))
    if missing:
        # Only this uncommitted transaction can be corrected. Keep its
        # Writer record in the same durable two-revision budget.
        if identity.get('parent_sha256') != base_artifact['full_text_sha256']:
            raise NarrationAuthorityError('invalid staged anchors require the exact revision parent')
        return repair(provider, request, evidence, identity['gaps'], context, overrides)
    return result


def mentioned(name, instruction):
    if re.search(r'[A-Za-z0-9]', name):
        # Chinese text directly adjacent to an English identity is not an
        # extension of that identity (e.g. "解释B1059的回收失败").
        return bool(re.search(r'(?<![A-Za-z0-9_])' + re.escape(name)
                              + r'(?![A-Za-z0-9_])', instruction, re.I))
    return name.casefold() in instruction.casefold()


def _updated_anchor_claims(anchors, updates, released=()):
    changes = {}
    for update in updates:
        anchor, replacement = update['anchor'], update['replacement_anchor']
        if anchor in changes or anchor not in anchors:
            raise NarrationAuthorityError('source-gap anchor update has no unique retained anchor')
        if replacement and not any(c.isalnum() for c in replacement):
            raise NarrationAuthorityError('source-gap replacement anchor has no searchable text')
        changes[anchor] = replacement
    return tuple(dict.fromkeys(changes.get(x, x) for x in anchors
                               if (x in changes or x not in released) and changes.get(x, x)))


def _validate_anchor_update_scope(anchor, parent, target_ids):
    positions, letters = [], []
    for index, character in enumerate(parent.full_text):
        if character.isalnum():
            folded = character.casefold()
            letters.extend(folded)
            positions.extend([index] * len(folded))
    normalized = ''.join(letters)
    needle = ''.join(c.casefold() for c in anchor if c.isalnum())
    start = normalized.find(needle) if needle else -1
    if start < 0:
        raise NarrationAuthorityError('source-gap anchor update lacks an exact parent occurrence')
    while start >= 0:
        left, right = positions[start], positions[start+len(needle)-1]+1
        owners = {unit['unit_id'] for unit in parent.narration_units
                  if unit['start'] < right and unit['end'] > left}
        if not owners or not owners <= set(target_ids):
            raise NarrationAuthorityError('source-gap anchor update escapes affected narration units')
        start = normalized.find(needle, start+1)


def effective_projection(base, current):
    """A changed obligation set requires a bound, explicit editorial decision."""
    if not isinstance(current, Mapping):
        return base
    proof = (current.get('generation_provenance') or {}).get('source_gap_requirement_projection')
    if proof is None:
        return base
    body = {k: v for k, v in proof.items() if k != 'fingerprint'}
    if (proof.get('fingerprint') != fingerprint(body) or proof.get('policy') != POLICY
            or proof.get('base_sha256') != base.full_text_sha256
            or proof.get('final_sha256') != current.get('full_text_sha256')
            or proof.get('final_sha256') != text_sha256(current.get('full_text', ''))
            or proof.get('required_claims') != current.get('required_claims')
            or proof.get('required_entities') != current.get('required_entities')):
        raise NarrationAuthorityError('source-gap requirement projection identity mismatch')
    return replace(base, required_claims=tuple(proof['required_claims']),
                   required_entities=tuple(proof['required_entities']))


def carry_projection(previous, final):
    proof = (previous.get('generation_provenance') or {}).get('source_gap_requirement_projection')
    if proof is not None:
        proof = {**proof, 'final_sha256': final['full_text_sha256'],
                 'required_claims': final['required_claims'], 'required_entities': final['required_entities']}
        proof.pop('fingerprint', None)
        proof['fingerprint'] = fingerprint(proof)
        final['generation_provenance']['source_gap_requirement_projection'] = proof


def effective_anchors(request, current):
    proof = (current.get('generation_provenance') or {}).get('source_gap_requirement_projection') if isinstance(current, Mapping) else None
    if proof is None:
        return tuple(request.script_anchor_claims)
    body = {k: v for k, v in proof.items() if k != 'fingerprint'}
    if (proof.get('fingerprint') != fingerprint(body)
            or proof.get('policy') != POLICY
            or proof.get('final_sha256') != current.get('full_text_sha256')
            or proof.get('final_sha256') != text_sha256(current.get('full_text', ''))):
        raise NarrationAuthorityError('source-gap anchor authority identity mismatch')
    released = set(proof.get('released_entities', ()))
    if any(mentioned(name, request.instruction) for name in released):
        raise NarrationAuthorityError('source-gap recovery cannot release a user-named entity')
    if 'script_anchor_claims' in proof:
        if proof.get('script_anchor_policy') != ANCHOR_POLICY:
            raise NarrationAuthorityError('unsupported source-gap projected anchor policy')
        anchors = proof['script_anchor_claims']
        if (not isinstance(anchors, list) or any(not isinstance(x, str) or not x for x in anchors)
                or len(set(anchors)) != len(anchors)):
            raise NarrationAuthorityError('source-gap projected anchor contract is invalid')
        history = proof.get('script_anchor_decisions') or []
        if (not history or history[-1]['after'] != anchors
                or history[-1]['decision_fingerprint'] != proof['decision_fingerprint']):
            raise NarrationAuthorityError('source-gap projected anchors lack their editorial decision')
        previous = None
        for step in history:
            updates = step['updates']
            if (previous is not None and step['before'] != previous) or any(
                    mentioned(update['anchor'], request.instruction) for update in updates):
                raise NarrationAuthorityError('source-gap projected anchor authority is inconsistent')
            if list(_updated_anchor_claims(step['before'], updates, step['released_entities'])) != step['after']:
                raise NarrationAuthorityError('source-gap projected anchors differ from the editorial decision')
            previous = step['after']
        if any(mentioned(x, request.instruction) and x not in anchors for x in request.script_anchor_claims):
            raise NarrationAuthorityError('source-gap anchor update removed a protected user anchor')
        return tuple(anchors)
    return tuple(x for x in request.script_anchor_claims if x not in released)


def canonical(artifact, language):
    units = artifact.get('narration_units')
    if units and 'narration_unit_id' in units[0]:
        units = bind_v1_authoring_narration_units(artifact['full_text'], units)
    value = canonical_from_text(artifact['full_text'], language=language,
        narration_id=artifact['narration_id'], required_claims=artifact.get('required_claims', ()),
        required_entities=artifact.get('required_entities', ()),
        chapter_structure=artifact.get('chapter_structure', ()),
        parent_artifact=artifact.get('parent_artifact', {}), narration_units=units)
    if value.full_text_sha256 != artifact['full_text_sha256']:
        raise NarrationAuthorityError('source-gap canonical parent hash mismatch')
    return value


def edit_example_gaps(request, current, visual_beats, capacity_report):
    """Map proven zero-capacity visual children to their exact Writer parents.

    Only API-selected identities qualify. Duration-only shortages and allocator
    contention retain their existing recovery paths.
    """
    if capacity_report.get('capacity_analysis_kind') == 'global_assignment_contention':
        return []
    units = validate_bound_narration_units(current['full_text'], current['narration_units'])
    by_parent = {f'beat_{i:04d}': unit for i, unit in enumerate(units, 1)}
    visuals = {row['beat_id']: row for row in visual_beats}
    infeasible = set(capacity_report.get('infeasible_beat_ids', ()))
    gaps = {}
    for row in capacity_report.get('beat_capacities', ()):
        visual_id = row['beat_id']
        if (visual_id not in infeasible or row.get('eligible_capacity') is None
                or float(row['eligible_capacity']) != 0.0
                or int(row.get('accepted_candidate_count') or 0) != 0):
            continue
        visual = visuals.get(visual_id)
        if visual is None:
            raise NarrationAuthorityError('edit source-gap visual ownership is missing')
        parent_id = str(visual.get('narration_unit_id') or visual_id)
        unit = by_parent.get(parent_id)
        if unit is None or str(visual.get('text', '')) not in unit['text']:
            raise NarrationAuthorityError('edit source-gap has no exact canonical parent')
        replaceable = [name for name in current.get('required_entities', ())
                       if mentioned(name, visual['text']) and not mentioned(name, request.instruction)]
        if not replaceable:
            continue
        gap = gaps.setdefault(parent_id, {'beat_id': parent_id, 'visual_beat_ids': [],
                                          'missing_examples': [], 'eligible_capacity': 0.0})
        gap['visual_beat_ids'].append(visual_id)
        gap['missing_examples'] = sorted(set(gap['missing_examples'] + replaceable))
    return list(gaps.values())


def validate_decision(decision, *, parent, request, target_ids, evidence_ids, acquisition_allowed,
                      anchor_claims=None):
    action = decision['action']
    if action == 'acquire_material' and not acquisition_allowed:
        raise NarrationAuthorityError('source-gap decision exceeds the material round limit')
    if action != 'adapt_script':
        return
    if not decision['user_requirements_preserved']:
        raise NarrationAuthorityError('source-gap decision does not preserve user requirements')
    if (not decision['target_unit_ids'] or not set(decision['target_unit_ids']) <= set(target_ids)
            or len(set(decision['target_unit_ids'])) != len(decision['target_unit_ids'])):
        raise NarrationAuthorityError('source-gap decision escapes affected narration units')
    old_ids = {x['fact_id'] for x in parent.required_claims}
    if not set(decision['replace_claim_ids']) <= old_ids:
        raise NarrationAuthorityError('source-gap decision replaces an unknown claim')
    released = decision['released_entities']
    if (not set(released) <= set(parent.required_entities)
            or any(mentioned(x, request.instruction) for x in released)):
        raise NarrationAuthorityError('source-gap decision releases a protected user entity')
    target_text = ''.join(x['text'] for x in parent.narration_units if x['unit_id'] in decision['target_unit_ids'])
    if any(not mentioned(x, target_text) for x in released):
        raise NarrationAuthorityError('source-gap decision releases an out-of-scope entity')
    for fact in parent.required_claims:
        if fact['fact_id'] in decision['replace_claim_ids'] and released:
            if not any(mentioned(x, fact['text']) for x in released):
                raise NarrationAuthorityError('source-gap decision replaces an unrelated claim')
    new_ids = [f['claim_id'] for f in decision['replacement_facts']]
    if (not new_ids or len(set(new_ids)) != len(new_ids) or set(new_ids) & old_ids):
        raise NarrationAuthorityError('source-gap replacement facts need distinct new IDs')
    for fact in decision['replacement_facts']:
        if not fact['evidence_ids'] or not set(fact['evidence_ids']) <= set(evidence_ids):
            raise NarrationAuthorityError('source-gap replacement fact lacks existing evidence')
    anchors = tuple(request.script_anchor_claims if anchor_claims is None else anchor_claims)
    updates = decision.get('anchor_updates', [])
    _updated_anchor_claims(anchors, updates, released)
    for update in updates:
        if mentioned(update['anchor'], request.instruction):
            raise NarrationAuthorityError('source-gap decision changes a protected user anchor')
        _validate_anchor_update_scope(update['anchor'], parent, decision['target_unit_ids'])


def repair(provider, request, evidence, gaps, context, overrides):
    """Return a staged canonical result; caller still runs every normal Plan gate."""
    from .providers import VISUAL_SUPPORT_JUDGMENT_PROMPT
    base_artifact = overrides.get('canonical_narration_base')
    if not isinstance(base_artifact, Mapping):
        return None
    base = canonical(base_artifact, request.language)
    pending = provider._last_narration_authority_result
    current_artifact = (pending or {}).get('canonical_narration_final') or overrides.get('canonical_narration_final') or base_artifact
    lineage = (pending or {}).get('narration_lineage') or overrides.get('narration_lineage')
    parent = canonical(current_artifact, request.language)
    current_anchors = effective_anchors(request, current_artifact)
    units = validate_bound_narration_units(parent.full_text, parent.narration_units)
    targets = []
    for gap in gaps:
        match = re.fullmatch(r'beat_(\d{4})', gap['beat_id'])
        if match is None or not 1 <= int(match[1]) <= len(units):
            raise NarrationAuthorityError('source-gap beat has no exact canonical unit mapping')
        targets.append(units[int(match[1]) - 1]['unit_id'])
    # Metadata is bounded candidate generation, never semantic acceptance.
    # Ordinary downstream VLM still sees actual frames.
    rows = _evidence_rows(evidence, context.get('stage', 'plan'))
    evidence_ids = [x['evidence_id'] for x in rows]
    identity = {'policy': POLICY, 'request': request.fingerprint,
                'parent_sha256': parent.full_text_sha256, 'gaps': list(gaps),
                'evidence': fingerprint(rows), 'provider': dict(provider.identity()),
                'consumed_rounds': context['consumed_rounds'],
                'stage': context.get('stage', 'plan')}
    from .visual_gap_context import GUIDANCE
    visual_context = context.get('visual_gap_context')
    if visual_context is not None and (
            visual_context.get('fingerprint') != fingerprint({
                k: v for k, v in visual_context.items() if k != 'fingerprint'})
            or visual_context.get('request_fingerprint') != request.fingerprint
            or visual_context.get('parent_full_text_sha256') != parent.full_text_sha256):
        raise NarrationAuthorityError('source-gap visual diagnostic identity mismatch')
    # A previously reviewed result remains reusable. A failed old decision,
    # however, must not masquerade as a decision made with these new diagnostics.
    original_key = fingerprint(identity)
    if (visual_context is not None and not (
            Path(context['checkpoint_dir']) / original_key / 'authority.json').is_file()):
        identity['visual_gap_context_fingerprint'] = visual_context['fingerprint']
    key = fingerprint(identity)
    directory = Path(context['checkpoint_dir']) / key
    directory.mkdir(parents=True, exist_ok=True)
    staged = directory / 'authority.json'
    if staged.is_file():
        saved = load_json(staged)
        if saved['input_identity'] != identity or saved['fingerprint'] != fingerprint({k:v for k,v in saved.items() if k!='fingerprint'}):
            raise NarrationAuthorityError('source-gap staged authority cache mismatch')
        final = saved['result']['canonical_narration_final']
        effective_projection(base, final)
        missing = _missing_retained_anchors(final['full_text'], effective_anchors(request, final))
        if not missing:
            return saved['result']
        writer_path = directory/'writer.json'
        if not writer_path.is_file():
            raise NarrationAuthorityError('invalid staged anchors have no auditable Writer checkpoint')
        writer = load_json(writer_path)
        if (writer.get('input_identity') != identity or writer.get('fingerprint') != fingerprint(
                {k:v for k,v in writer.items() if k!='fingerprint'})
                or writer.get('text') != final['full_text']):
            raise NarrationAuthorityError('invalid staged anchor Writer identity mismatch')
        _record_anchor_rejection(directory, writer, saved['decision'], missing)
    _archive_rejected_local_revision(directory)
    review_feedback = load_json(directory/'review_feedback.json') if (directory/'review_feedback.json').is_file() else None
    if len(list(Path(context['checkpoint_dir']).rglob('writer.json'))) >= 2 and not (directory/'writer.json').is_file():
        raise PlanningGapRevisionBudgetExhausted('planning source-gap local Writer revision limit exhausted')
    acquisition_allowed = context['consumed_rounds'] < request.material_feedback_max_rounds
    fact_schema = {'type': 'object', 'additionalProperties': False,
        'required': ['claim_id', 'claim', 'evidence_ids'], 'properties': {
            'claim_id': {'type':'string', 'minLength':1}, 'claim':{'type':'string','minLength':1},
            'evidence_ids': {**_allowed_strings(evidence_ids), 'minItems':1}}}
    properties = {
        'action': {'type':'string', 'enum': ['adapt_script', 'manual_resolution'] + (['acquire_material'] if acquisition_allowed else [])},
        'reason': {'type':'string','minLength':1}, 'user_requirements_preserved': {'type':'boolean'},
        'target_unit_ids': _allowed_strings(targets),
        'replace_claim_ids': _allowed_strings(x['fact_id'] for x in parent.required_claims),
        'released_entities': _allowed_strings(parent.required_entities),
        'replacement_facts': {'type':'array','items':fact_schema},
        'anchor_updates': {'type':'array','items':{'type':'object','additionalProperties':False,
            'required':['anchor','replacement_anchor','reason'],'properties':{
                'anchor':{'type':'string','enum':list(current_anchors)} if current_anchors else {'type':'string'},
                'replacement_anchor':{'type':'string','maxLength':256},
                'reason':{'type':'string','minLength':1}}}},
    }
    # Existing audited decisions predate this optional metadata authority.
    schema = {'type':'object','additionalProperties':False,
              'required':[k for k in properties if k!='anchor_updates'],'properties':properties}
    decision_path = directory / 'decision.json'
    if decision_path.is_file():
        decision = load_json(decision_path)
    else:
        decision = _infer_editorial_decision(provider.backend, directory=directory,
            validator=lambda result: validate_decision(result, parent=parent, request=request,
                target_ids=targets, evidence_ids=evidence_ids, acquisition_allowed=acquisition_allowed,
                anchor_claims=current_anchors),
            task='autonomous_planning_source_gap_editorial_decision',
            system_prompt=(
                'Decide how to resolve the listed missing-footage gaps after repeated acquisition. '
                'You own the acquire-versus-adapt decision, not narration prose. User instructions and the '
                'thesis are mandatory. An example selected by an earlier writing API is replaceable unless '
                'the user named or required it. Prefer a supported replacement example or a supported '
                'general formulation using EXISTING verified shots/transcripts; never pretend generic '
                'footage depicts a specific historical event. Preserve the argument, dates and report '
                'freshness requested by the user. Propose factual constraints, not replacement narration. '
                'For adapt_script, replacement_facts must contain at least one grounded factual constraint. '
                'Give every replacement fact a NEW claim_id distinct from all required_claims fact_id values. '
                'Do not reuse a replaced claim ID; identify old IDs only in replace_claim_ids. '
                'Only target affected canonical units. Release only the absent example identity, retain '
                'all other facts and units. With no material rounds remaining choose adaptation or manual '
                'resolution. Do not choose unrelated clips just to meet a download minimum. '
                'Script anchors are editable metadata, not immutable wording. Use anchor_updates to '
                'replace an affected anchor with wording consistent with the authorized revision, or '
                'an empty replacement_anchor to remove an optional anchor whose obligation is legitimately '
                'removed by this decision. Give a reason. Never change user-explicit requirements or '
                'anchors occurring in unaffected units. Do not drop obligations merely to evade validation. '
                'Return an empty anchor_updates array when existing anchors remain appropriate. '
                'Search-derived facts do not automatically require literal on-screen proof. '
                'Apply the existing visual-support judgment below; the ordinary routing API still '
                'authors each beat visual_support_requirement and downstream VLM checks that choice.\n'
                + VISUAL_SUPPORT_JUDGMENT_PROMPT
                + (GUIDANCE if visual_context is not None else '')),
            user_payload={'instruction':request.instruction,'style':request.style,'gaps':list(gaps),
                'stage':context.get('stage', 'plan'),
                'affected_units':[x for x in units if x['unit_id'] in targets],
                'required_claims':list(parent.required_claims),'required_entities':list(parent.required_entities),
                'current_script_anchor_claims':list(current_anchors),
                'consumed_material_rounds':context['consumed_rounds'],
                'maximum_material_rounds':request.material_feedback_max_rounds,
                'previous_rejected_revision_review':review_feedback,
                'existing_evidence':rows,
                **({'source_gap_visual_context': visual_context}
                   if visual_context is not None else {})}, response_schema=schema)
        Draft202012Validator(schema).validate(decision)
        validate_decision(decision,parent=parent,request=request,target_ids=targets,
                          evidence_ids=evidence_ids,acquisition_allowed=acquisition_allowed,
                          anchor_claims=current_anchors)
        write_json_atomic(decision_path, decision)
    Draft202012Validator(schema).validate(decision)
    validate_decision(decision,parent=parent,request=request,target_ids=targets,
                      evidence_ids=evidence_ids,acquisition_allowed=acquisition_allowed,
                      anchor_claims=current_anchors)
    if decision['action'] != 'adapt_script':
        if decision['action'] == 'manual_resolution':
            raise NarrationAuthorityError('planning source-gap requires manual resolution: '+decision['reason'])
        return None
    retained = tuple(x for x in parent.required_claims if x['fact_id'] not in decision['replace_claim_ids'])
    added = tuple({'fact_id':x['claim_id'],'text':x['claim'],'evidence_refs':x['evidence_ids'],
                   'evidence_status':'source_gap_existing_evidence','narration_role':'spoken_claim'}
                  for x in decision['replacement_facts'])
    entities = tuple(x for x in parent.required_entities if x not in decision['released_entities'])
    projected_base = replace(base, required_claims=retained+added, required_entities=entities)
    content = dict(overrides.get('narration_content_contract') or {})
    content.update(must_preserve_facts=list(retained+added),spoken_required_claims=list(retained+added),
                   post_analysis_script_anchor_claims=list(_updated_anchor_claims(
                       current_anchors, decision.get('anchor_updates', []), decision['released_entities'])),
                   source_gap_editorial_decision=decision)
    content['project']={**dict(content.get('project') or {}),'language':request.language}
    if review_feedback is not None:
        content['source_gap_revision_review_feedback'] = review_feedback['review']
    removed = tuple({'claim_id':x['fact_id'],'claim':x['text'],'evidence_ids':[]}
                    for x in parent.required_claims if x['fact_id'] in decision['replace_claim_ids'])
    revision = NarrationRevisionRequest(request_id='source_gap_'+key[:16],
        parent_narration_id=parent.narration_id,parent_full_text_sha256=parent.full_text_sha256,
        reason_kind='planning_source_gap_editorial_replacement',severity='high',scope='unit',
        target_chapter_ids=(),target_unit_ids=tuple(decision['target_unit_ids']),
        target_claim_ids=tuple(decision['replace_claim_ids']),
        evidence_ids=tuple(dict.fromkeys(x for f in decision['replacement_facts'] for x in f['evidence_ids'])),
        hard_constraints=('preserve_all_non_target_units_byte_exactly','preserve_user_instruction_and_thesis',
                          'retain_all_post_analysis_script_anchor_claims_in_complete_narration',
                          'replace_only_api_selected_missing_example','existing_visual_gates_unchanged'),
        duration_delta_required=0.,visual_capacity_issue=None,facts_to_preserve=(),facts_to_correct=(),
        facts_to_add=tuple(decision['replacement_facts']),facts_to_remove=removed,
        full_rewrite_requested=False,failed_local_repair_attempts=0,
        provenance={'planning_component':POLICY,'prompt_version':POLICY,'input_fingerprint':key,
                    'diagnostic_ids':[x['beat_id'] for x in gaps]})
    writer_checkpoint = directory/'writer.json'
    if writer_checkpoint.is_file():
        saved_writer = load_json(writer_checkpoint)
        if (saved_writer['input_identity'] != identity or saved_writer['fingerprint'] != fingerprint(
                {k:v for k,v in saved_writer.items() if k!='fingerprint'})
                or saved_writer['patches']['parent_full_text_sha256'] != parent.full_text_sha256
                or saved_writer['patches']['triggered_by_request_id'] != revision.request_id):
            raise NarrationAuthorityError('source-gap Writer checkpoint mismatch')
        patches = provider.narration_authority._parse_patchset(saved_writer['patches'],parent=parent,
            writer='Narration Writer',request_id=revision.request_id,scope='unit')
        text = saved_writer['text']
    else:
        patches, text = provider.narration_authority.write(parent=parent,request=revision,
            content_contract=content,evidence_pack=rows,target_duration_seconds=request.target_duration)
    rebound, new_units = apply_local_patchset_with_rebased_units(parent,patches,
        allowed_target_unit_ids=revision.target_unit_ids,valid_evidence_ids=evidence_ids)
    if rebound != text:
        raise NarrationAuthorityError('source-gap Writer patch transport mismatch')
    if not writer_checkpoint.is_file():
        saved_writer={'input_identity':identity,'patches':patches.to_dict(),'text':text,
                      'writer_attempt':1+len(list(Path(context['checkpoint_dir']).rglob('writer.json')))}
        saved_writer['fingerprint']=fingerprint(saved_writer)
        write_json_atomic(writer_checkpoint,saved_writer)
    retained_examples = _retained_released_entities(new_units, decision)
    if retained_examples:
        _record_example_rejection(directory, load_json(writer_checkpoint), decision, retained_examples)
        if len(list(Path(context['checkpoint_dir']).rglob('writer.json'))) < 2:
            return repair(provider, request, evidence, gaps, context, overrides)
        raise PlanningGapRevisionBudgetExhausted(
            'source-gap Writer retained the unsupported example after bounded revisions: '
            + ', '.join(retained_examples))
    missing = _missing_retained_anchors(text, content['post_analysis_script_anchor_claims'])
    if missing:
        _record_anchor_rejection(directory, load_json(writer_checkpoint), decision, missing)
        if len(list(Path(context['checkpoint_dir']).rglob('writer.json'))) < 2:
            return repair(provider, request, evidence, gaps, context, overrides)
        raise PlanningGapRevisionBudgetExhausted(
            'source-gap retained script anchors missing after bounded Writer revisions: ' + ', '.join(missing))
    support_rows=[x for x in rows if x['evidence_id'] in revision.evidence_ids]
    validation_schema={'type':'object','additionalProperties':False,
        'required':['user_requirements_preserved','replacement_facts_supported','argument_preserved','reason'],
        'properties':{**{k:{'type':'boolean'} for k in ['user_requirements_preserved','replacement_facts_supported','argument_preserved']},
                      'reason':{'type':'string','minLength':1}}}
    review=_infer_validated_json(provider.backend, task='autonomous_planning_source_gap_revision_review',
        system_prompt='Read-only review. Check that the local replacement preserves the user instruction and argument, '
                      'and that all replacement factual claims are supported by the cited existing evidence. '
                      'Reject false historical identity, invented details, loss of requested report freshness or thesis. '
                      'Assess global user requirements across the complete narration; do not require every '
                      'edited unit to independently satisfy the entire brief. Review introduced factual '
                      'claims against their evidence, without re-auditing unchanged claims against this '
                      'local evidence subset. Do not demand report-page footage where an accurately '
                      'attributed recorded discussion is sufficient. Search does not impose a stricter '
                      'visual standard. The routing API chooses the existing support grade, and downstream '
                      'VLM verifies it; this read-only review must not impose universal direct proof. '
                      'Also verify that the editorial anchor changes preserve user-required content, '
                      'the thesis and retained factual obligations; anchors may be reworded or removed '
                'with an authorized optional example, but never to conceal a lost requirement. '
                'released_entities removes old entity obligations; anchor_updates separately updates '
                'anchor metadata. An affected released entity may also have an anchor update to remove '
                'its anchor or replace it with the supported replacement concept. '
                      'Do not rewrite narration. Apply the existing support judgment:\n'
                      + VISUAL_SUPPORT_JUDGMENT_PROMPT,
        user_payload={'instruction':request.instruction,'original_units':[x for x in units if x['unit_id'] in revision.target_unit_ids],
                      'revised_units':[x for x in new_units if x['unit_id'] in revision.target_unit_ids],
                      'original_complete_narration':parent.full_text,
                      'revised_complete_narration':text,
                      'anchor_updates':decision.get('anchor_updates', []),
                      'previous_script_anchor_claims':list(current_anchors),
                      'revised_script_anchor_claims':content['post_analysis_script_anchor_claims'],
                      'replacement_facts':decision['replacement_facts'],'evidence':support_rows},
        response_schema=validation_schema)
    Draft202012Validator(validation_schema).validate(review)
    write_json_atomic(directory/'review.json',review)
    if not all(review[k] for k in ['user_requirements_preserved','replacement_facts_supported','argument_preserved']):
        write_json_atomic(directory/'rejected_review_pending.json', {
            'review':review, 'previous_decision':decision,
            'writer_fingerprint':load_json(writer_checkpoint)['fingerprint']})
        if len(list(Path(context['checkpoint_dir']).rglob('writer.json'))) < 2:
            return repair(provider, request, evidence, gaps, context, overrides)
        raise NarrationAuthorityError('source-gap revision review failed: '+review['reason'])
    revision_number = 1 + sum(str(x.get('version_id','')).startswith('writer_revision_')
        for x in (lineage or {}).get('versions',[]) if isinstance(x,Mapping))
    writer=canonical_from_text(text,language=request.language,narration_id=f'writer_revision_{revision_number:03d}',
        required_claims=projected_base.required_claims,required_entities=entities,narration_units=new_units)
    seal, final_text=provider.narration_authority.seal_writer_output(writer_parent=writer,request_id=revision.request_id)
    factuality=provider.narration_authority.accept_sol_authored_content(final=writer,content_contract=content,
        evidence_pack=rows,assurance_provider_fingerprint=fingerprint(provider.identity()))
    final,lineage,checks=finalize_candidate(base=projected_base,candidate_text=text,writer_patchset=patches,
        finalizer_patchset=seal,final_text=final_text,revision_request=revision,evidence_ids=evidence_ids,
        target_duration_seconds=request.target_duration,visual_beat_count=0,factuality_report=factuality,
        revision_parent=parent,existing_lineage=lineage,narration_units=new_units,language=request.language)
    final_dict=final.to_dict()
    previous_proof=(current_artifact.get('generation_provenance') or {}).get('source_gap_requirement_projection') or {}
    proof={'policy':POLICY,'base_sha256':base.full_text_sha256,'final_sha256':final.full_text_sha256,
           'request_fingerprint':request.fingerprint,'decision_fingerprint':fingerprint(decision),
           'replaced_claim_ids':sorted(set(previous_proof.get('replaced_claim_ids',[])+decision['replace_claim_ids'])),
           'released_entities':sorted(set(previous_proof.get('released_entities',[])+decision['released_entities'])),
           'required_claims':final_dict['required_claims'],'required_entities':final_dict['required_entities']}
    proof['script_anchor_claims'] = list(content['post_analysis_script_anchor_claims'])
    proof['script_anchor_policy'] = ANCHOR_POLICY
    proof['script_anchor_decisions'] = list(previous_proof.get('script_anchor_decisions', [])) + [{
        'decision_fingerprint':fingerprint(decision), 'before':list(current_anchors),
        'after':proof['script_anchor_claims'], 'updates':decision.get('anchor_updates', []),
        'released_entities':decision['released_entities'],
    }]
    proof['fingerprint']=fingerprint(proof)
    final_dict['generation_provenance']['source_gap_requirement_projection']=proof
    final_dict['fingerprint']=fingerprint(final_dict)
    result={'canonical_narration_base':dict(base_artifact),'planning_revision_request':revision.to_dict(),
        'writer_patchset':patches.to_dict(),'naturalness_patchset':seal.to_dict(),
        'canonical_narration_final':final_dict,'narration_lineage':lineage.to_dict(),'factuality_report':factuality,
        'duration_report':dict(checks['duration']),'audience_ready_report':dict(checks['audience_ready']),
        'segmentation_roundtrip':{'gate_passed':checks['segmentation_roundtrip'],'full_text_sha256':final.full_text_sha256,'unit_count':len(new_units)},
        'preservation_metrics':dict(checks['preservation']),'authority_schema_version':AUTHORITY_SCHEMA_VERSION}
    saved={'input_identity':identity,'decision':decision,'review':review,'result':result}
    saved['fingerprint']=fingerprint(saved)
    write_json_atomic(staged,saved)
    return result
