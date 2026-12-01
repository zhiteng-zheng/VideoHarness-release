"""Recognize audited YouTube acquisition and source-analysis recovery states."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from auto_video.multi_source.editing.common import fingerprint


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def is_interrupted_pre_selection_search_resume(output: Path) -> bool:
    """Recognize the same frozen draft while browser search is unfinished.

    The CLI already validates task parameters and research context before it
    reuses this draft. This gate lets the UI reach that existing resume path
    without inventing a completed search or a selected-source checkpoint.
    """
    acquisition = output/'web_acquisition'
    if any(path.exists() for path in (output/'request.json',
            acquisition/'youtube_candidate_selection.json',
            acquisition/'youtube_download_completeness.json')):
        return False
    draft_path, script_path = output/'initial_draft.json', output/'initial_script.txt'
    attempts_path = acquisition/'youtube_search_attempts.json'
    try:
        if any(not p.is_file() or p.is_symlink() for p in (draft_path, script_path, attempts_path)):
            return False
        draft = json.loads(draft_path.read_text(encoding='utf-8-sig'))
        attempts = json.loads(attempts_path.read_text(encoding='utf-8-sig'))
        if not isinstance(draft, dict) or not isinstance(attempts, dict):
            return False
        if (draft.get('schema_version') != '1.0.0'
                or draft.get('stage') != 'initial_draft'
                or draft.get('decision_owner') != 'backend_llm'
                or draft.get('fingerprint') != fingerprint({
                    k: v for k, v in draft.items() if k != 'fingerprint'})):
            return False
        model_input, response = draft['model_input'], draft['model_response']
        if (not isinstance(model_input, dict) or not isinstance(response, dict)
                or not str(model_input.get('instruction') or '').strip()
                or int(model_input.get('target_duration') or 0) <= 0
                or not str(model_input.get('language') or '').strip()
                or Path(draft['script_path']).resolve() != script_path.resolve()):
            return False
        text = script_path.read_text(encoding='utf-8-sig').strip()
        if not text or text != str(response.get('script') or '').strip():
            return False
        if (attempts.get('schema_version') not in {'1.0.0', '1.1.0'}
                or attempts.get('complete') is not False
                or not isinstance(attempts.get('attempts'), list)
                or not str(attempts.get('search_backend') or '').strip()):
            return False
        from auto_video.web_search.query_planner import normalize_youtube_search_query
        def queries(values):
            if not isinstance(values, list) or not all(isinstance(q, str) for q in values):
                return ()
            return tuple(dict.fromkeys(normalize_youtube_search_query(q) for q in values))
        original = queries(response.get('youtube_queries'))
        return bool(original and all(original) and queries(attempts.get('queries')) == original)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def audited_active_acquisition_selection(output: Path) -> tuple[str, ...]:
    """Replay model replacements without allowing a downloaded slot to change.

    The selection cache records the original decision until download closure.
    The overlap journal owns subsequent replacements; neither alone describes
    a partially acquired selection after a replacement call fails.
    """

    try:
        acquisition = output / 'web_acquisition'
        selection = json.loads((acquisition / 'youtube_candidate_selection.json').read_text())
        search = json.loads((acquisition / 'youtube_search_candidates.json').read_text())
        overlap = json.loads((output / 'source_analysis_overlap.json').read_text())
        if 'fingerprint' in overlap and overlap['fingerprint'] != fingerprint({
            key: value for key, value in overlap.items() if key != 'fingerprint'
        }):
            return ()
        known = {str(row['video_id']) for row in search.get('candidates', ())}
        expansion = acquisition / 'youtube_search_expansion.json'
        if expansion.is_file():
            known.update(str(row['video_id']) for row in json.loads(expansion.read_text()).get('candidates', ()))
        initial = tuple(str(value) for value in selection.get('selected_video_ids', ()))
        events = list(overlap.get('events', ()))
        first = next((row for row in events if row.get('event') == 'selection_ready'), {})
        if tuple(first.get('selected_video_ids', ())) != initial:
            receipt = json.loads((acquisition / 'partial_acquisition_resume.json').read_text())
            if receipt.get('fingerprint') != fingerprint({
                key: value for key, value in receipt.items() if key != 'fingerprint'
            }):
                return ()
            events = list(receipt['selection_history']) + events
        active: tuple[str, ...] = ()
        bound: dict[int, str] = {}
        for event in events:
            if event.get('event') in {'selection_ready', 'selection_replaced'}:
                proposed = tuple(str(value) for value in event.get('selected_video_ids', ()))
                if (not proposed or len(proposed) != len(initial)
                        or len(set(proposed)) != len(proposed) or not set(proposed) <= known):
                    return ()
                if not active and (event.get('event') != 'selection_ready' or proposed != initial):
                    return ()
                if any(proposed[index] != video_id for index, video_id in bound.items()):
                    return ()
                active = proposed
            elif event.get('event') == 'source_ready':
                index = int(str(event['source_id']).removeprefix('source_')) - 1
                if not active or not 0 <= index < len(active) or active[index] != event.get('video_id'):
                    return ()
                bound[index] = active[index]
        if active != tuple(str(value) for value in overlap.get('selected_video_ids', ())):
            return ()
        return active
    except (OSError, TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError):
        return ()


def audited_replaced_acquisition_video_ids(output: Path) -> tuple[str, ...]:
    """Keep previously rejected missing-slot choices out of the next pool."""

    active = audited_active_acquisition_selection(output)
    if not active:
        return ()
    try:
        overlap = json.loads((output / 'source_analysis_overlap.json').read_text())
        history = list(overlap.get('events', ()))
        receipt_path = output / 'web_acquisition' / 'partial_acquisition_resume.json'
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('fingerprint') != fingerprint({
                key: value for key, value in receipt.items() if key != 'fingerprint'
            }):
                return ()
            history = list(receipt.get('selection_history', ())) + history
        previous = {str(value) for row in history
                    if row.get('event') in {'selection_ready', 'selection_replaced'}
                    for value in row.get('selected_video_ids', ())}
        return tuple(sorted(previous - set(active)))
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        return ()


def is_interrupted_material_supplement_resume(
    output: Path,
    *,
    modified_after: datetime | None = None,
) -> bool:
    """Recognize an automatic material-supplement loop cut off by a restart."""

    try:
        manifest = json.loads(
            (output / 'agent_run_manifest.json').read_text(encoding='utf-8-sig')
        )
        if not isinstance(manifest, dict):
            return False
        if str(manifest.get('status') or '').casefold() not in {'blocked', 'failed'}:
            return False
        if 'MaterialSupplementRequired' not in str(manifest.get('error') or ''):
            return False
        overlaps = sorted(
            (output / 'material_acquisition').glob(
                'round_*/source_analysis_overlap.json'
            )
        )
        if not overlaps:
            return False
        overlap_path = overlaps[-1]
        if modified_after is not None:
            cutoff = modified_after
            if cutoff.tzinfo is None:
                cutoff = cutoff.replace(tzinfo=timezone.utc)
            checkpoint_time = datetime.fromtimestamp(
                overlap_path.stat().st_mtime, tz=timezone.utc
            )
            if checkpoint_time < cutoff.astimezone(timezone.utc):
                return False
        overlap = json.loads(overlap_path.read_text(encoding='utf-8-sig'))
        return bool(
            isinstance(overlap, dict)
            and overlap.get('supplemental') is True
            and str(overlap.get('status') or '').casefold() == 'running'
            and overlap.get('selected_video_ids')
            and overlap.get('final_request_fingerprint') is None
        )
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        return False


def is_interrupted_source_analysis_resume(output: Path) -> bool:
    """Accept a complete, matching download handoff with unfinished analysis."""

    if (output / 'request.json').exists():
        return False
    acquisition = output / 'web_acquisition'
    paths = (
        acquisition / 'youtube_download_completeness.json',
        acquisition / 'youtube_clipto_manifest.json',
        acquisition / 'youtube_candidate_selection.json',
        output / 'source_analysis_overlap.json',
    )
    try:
        completeness, _manifest, selection, overlap = (
            json.loads(path.read_text(encoding='utf-8-sig')) for path in paths
        )
        if not all(isinstance(row, dict) for row in (completeness, selection, overlap)):
            return False
        selected = tuple(
            str(value) for value in completeness.get('final_selected_video_ids', ())
            if str(value)
        )
        downloaded = tuple(
            str(value) for value in completeness.get('final_downloaded_video_ids', ())
            if str(value)
        )
        cached_selected = tuple(
            str(value) for value in selection.get('selected_video_ids', ())
            if str(value)
        )
        overlap_selected = tuple(
            str(value) for value in overlap.get('selected_video_ids', ())
            if str(value)
        )
        queued = {
            str(value) for value in overlap.get('queued_source_ids', ()) if str(value)
        }
        completed = {
            str(value) for value in overlap.get('completed_source_ids', ())
            if str(value)
        }
        matching_selection_event = any(
            isinstance(row, dict)
            and row.get('event') in {'selection_ready', 'selection_replaced'}
            and tuple(str(value) for value in row.get('selected_video_ids', ())) == selected
            for row in overlap.get('events', ())
        )
        return bool(
            completeness.get('complete') is True
            and selected
            and selected == downloaded == cached_selected == overlap_selected
            and int(completeness.get('target_download_count', 0)) == len(selected)
            and len(set(selected)) == len(selected)
            and len(queued) == len(selected)
            and completed < queued
            and matching_selection_event
        )
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        return False


def is_incomplete_pre_request_acquisition(output: Path) -> bool:
    """Accept a failed closure only when the journal preserves every bound slot.

    Normal production resume still verifies each frozen input's hash and budget.
    This recognizes its entry state without promoting an incomplete download.
    """
    if (output / 'request.json').exists():
        return False
    acquisition = output / 'web_acquisition'
    if (acquisition / 'youtube_clipto_manifest.json').exists():
        return False
    try:
        closure = json.loads((acquisition / 'youtube_download_completeness.json').read_text())
        selection = json.loads((acquisition / 'youtube_candidate_selection.json').read_text())
        attempts = json.loads((acquisition / 'youtube_search_attempts.json').read_text())
        overlap = json.loads((output / 'source_analysis_overlap.json').read_text())
        active = audited_active_acquisition_selection(output)
        downloaded = tuple(closure.get('final_downloaded_video_ids', ()))
        bindings = {str(row['source_id']): str(row['video_id'])
                    for row in overlap.get('events', ()) if row.get('event') == 'source_ready'}
        expected = {f'source_{i:03d}': video for i, video in enumerate(active, 1)
                    if video in downloaded}
        return bool(
            closure.get('complete') is False and active
            and tuple(closure.get('final_selected_video_ids', ())) == active
            and closure.get('target_download_count') == len(active)
            and closure.get('selection_cache_key') == selection.get('cache_key')
            and selection.get('cache_key')
            and attempts.get('complete') is True
            and len(set(downloaded)) == len(downloaded) < len(active)
            and set(downloaded) <= set(active)
            and bindings == expected
            and set(overlap.get('queued_source_ids', ())) == set(expected)
            and set(overlap.get('completed_source_ids', ())) <= set(expected)
            and overlap.get('final_request_fingerprint') is None
            and any(row.get('event') == 'acquisition_failed_after_partial_analysis'
                    for row in overlap.get('events', ()))
        )
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return False


def is_in_progress_pre_request_acquisition(output: Path) -> bool:
    """Recognize a frozen selection interrupted during download/analysis overlap."""

    if (output / 'request.json').exists():
        return False
    acquisition = output / 'web_acquisition'
    if is_incomplete_pre_request_acquisition(output):
        return True
    if (
        (acquisition / 'youtube_download_completeness.json').exists()
        or (acquisition / 'youtube_clipto_manifest.json').exists()
    ):
        return False
    try:
        attempts = json.loads(
            (acquisition / 'youtube_search_attempts.json').read_text(
                encoding='utf-8-sig'
            )
        )
        search = json.loads(
            (acquisition / 'youtube_search_candidates.json').read_text(
                encoding='utf-8-sig'
            )
        )
        selection = json.loads(
            (acquisition / 'youtube_candidate_selection.json').read_text(
                encoding='utf-8-sig'
            )
        )
        overlap = json.loads(
            (output / 'source_analysis_overlap.json').read_text(
                encoding='utf-8-sig'
            )
        )
        selected = audited_active_acquisition_selection(output)
        expected = tuple(f'source_{index:03d}' for index in range(1, len(selected) + 1))
        queued = tuple(
            str(value) for value in overlap.get('queued_source_ids', ()) if str(value)
        )
        completed = {
            str(value) for value in overlap.get('completed_source_ids', ()) if str(value)
        }
        candidates = {
            str(value.get('video_id'))
            for value in search.get('candidates', ())
            if isinstance(value, dict) and str(value.get('video_id') or '')
        }
        expansion_path = acquisition / 'youtube_search_expansion.json'
        if expansion_path.is_file():
            expansion = json.loads(expansion_path.read_text(encoding='utf-8-sig'))
            candidates.update(
                str(value.get('video_id'))
                for value in expansion.get('candidates', ())
                if isinstance(value, dict) and str(value.get('video_id') or '')
            )
        events = tuple(
            value for value in overlap.get('events', ()) if isinstance(value, dict)
        )
        source_ready = {
            str(value.get('source_id')): str(value.get('video_id'))
            for value in events
            if value.get('event') == 'source_ready'
            and value.get('source_id')
            and value.get('video_id')
        }
        expected_video_by_source = dict(zip(expected, selected, strict=True))
        return bool(
            attempts.get('complete') is True
            and selected
            and len(selected) == len(set(selected))
            and set(selected) <= candidates
            and tuple(str(value) for value in overlap.get('selected_video_ids', ()))
            == selected
            and overlap.get('final_request_fingerprint') is None
            and set(queued) <= set(expected)
            and completed <= set(queued)
            and all(
                source_ready.get(source_id) == expected_video_by_source[source_id]
                for source_id in queued
            )
            and bool(selected)
        )
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        return False


def is_failed_pre_request_acquisition_resume(output: Path) -> bool:
    """Recognize a failed acquisition after its exact selection was analyzed.

    Download closure can reject a winner after the streaming analysis callback
    has already completed.  In that state there is deliberately no completeness
    manifest yet, but the frozen selection and overlap audit are sufficient to
    continue the same acquisition without discarding completed source analyses.
    """

    if (output / 'request.json').exists():
        return False
    acquisition = output / 'web_acquisition'
    if is_incomplete_pre_request_acquisition(output):
        return True
    if (
        (acquisition / 'youtube_download_completeness.json').exists()
        or (acquisition / 'youtube_clipto_manifest.json').exists()
    ):
        return False
    paths = (
        acquisition / 'youtube_search_attempts.json',
        acquisition / 'youtube_search_candidates.json',
        acquisition / 'youtube_candidate_selection.json',
        output / 'source_analysis_overlap.json',
    )
    try:
        attempts, search, selection, overlap = (
            json.loads(path.read_text(encoding='utf-8-sig')) for path in paths
        )
        if not all(
            isinstance(row, dict) for row in (attempts, search, selection, overlap)
        ):
            return False
        selected = tuple(
            str(value) for value in selection.get('selected_video_ids', ()) if str(value)
        )
        overlap_selected = tuple(
            str(value) for value in overlap.get('selected_video_ids', ()) if str(value)
        )
        candidates = {
            str(row.get('video_id'))
            for row in search.get('candidates', ())
            if isinstance(row, dict) and str(row.get('video_id') or '')
        }
        queued = {
            str(value) for value in overlap.get('queued_source_ids', ()) if str(value)
        }
        completed = {
            str(value) for value in overlap.get('completed_source_ids', ()) if str(value)
        }
        events = overlap.get('events', ())
        selection_ready = any(
            isinstance(row, dict)
            and row.get('event') == 'selection_ready'
            and tuple(str(value) for value in row.get('selected_video_ids', ()))
            == selected
            for row in events
        )
        failed_after_analysis = any(
            isinstance(row, dict)
            and row.get('event') == 'acquisition_failed_after_partial_analysis'
            for row in events
        )
        expected_sources = {
            f"source_{index:03d}" for index in range(1, len(selected) + 1)
        }
        direct_audit = bool(
            attempts.get('complete') is True
            and selected
            and len(selected) == len(set(selected))
            and set(selected) <= candidates
            and overlap_selected == selected
            and queued == expected_sources
            and completed <= queued
            and overlap.get('final_request_fingerprint') is None
            and selection_ready
            and failed_after_analysis
        )
        return direct_audit or is_in_progress_pre_request_acquisition(output) or bool(
            completed_source_analysis_paths_after_failed_acquisition(output)
        )
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        return False


def _source_analysis_paths_after_failed_acquisition(
    output: Path,
    *,
    require_completed: bool,
) -> tuple[Path, ...]:
    """Return exact task-local inputs whose frozen source budgets verify."""

    if (output / 'request.json').exists():
        return ()
    acquisition = output / 'web_acquisition'
    try:
        attempts = json.loads(
            (acquisition / 'youtube_search_attempts.json').read_text(
                encoding='utf-8-sig'
            )
        )
        search = json.loads(
            (acquisition / 'youtube_search_candidates.json').read_text(
                encoding='utf-8-sig'
            )
        )
        selection = json.loads(
            (acquisition / 'youtube_candidate_selection.json').read_text(
                encoding='utf-8-sig'
            )
        )
        overlap = json.loads(
            (output / 'source_analysis_overlap.json').read_text(
                encoding='utf-8-sig'
            )
        )
        selected = tuple(
            str(value) for value in selection.get('selected_video_ids', ()) if str(value)
        )
        candidates = {
            str(row.get('video_id'))
            for row in search.get('candidates', ())
            if isinstance(row, dict) and str(row.get('video_id') or '')
        }
        events = overlap.get('events', ())
        failed = any(
            isinstance(row, dict)
            and row.get('event') in {
                'acquisition_failed_after_partial_analysis',
                'overlap_failed',
            }
            for row in events
        )
        selection_ready = any(
            isinstance(row, dict)
            and row.get('event') == 'selection_ready'
            and tuple(str(value) for value in row.get('selected_video_ids', ()))
            == selected
            for row in events
        )
        if not (
            isinstance(attempts, dict)
            and isinstance(search, dict)
            and isinstance(selection, dict)
            and isinstance(overlap, dict)
            and attempts.get('complete') is True
            and selected
            and len(selected) == len(set(selected))
            and set(selected) <= candidates
            and tuple(str(value) for value in overlap.get('selected_video_ids', ()))
            == selected
            and int(overlap.get('source_id_offset', 0)) == 0
            and overlap.get('final_request_fingerprint') is None
            and selection_ready
            and failed
        ):
            return ()
        source_ready = {
            str(row.get('source_id')): str(row.get('video_id'))
            for row in events
            if isinstance(row, dict)
            and row.get('event') == 'source_ready'
            and row.get('source_id')
            and row.get('video_id')
        }
        paths: list[Path] = []
        for ordinal, video_id in enumerate(selected, 1):
            source_id = f'source_{ordinal:03d}'
            if source_ready.get(source_id) != video_id:
                return ()
            inputs = tuple(
                path
                for path in (output / 'inputs').glob(f'{source_id}.*')
                if path.is_file()
            )
            if len(inputs) != 1:
                return ()
            source_path = inputs[0].resolve()
            source_hash = _sha256_file(source_path)
            source_dir = output / 'sources' / source_id
            budget = json.loads(
                (source_dir / 'analysis_budget.json').read_text(encoding='utf-8-sig')
            )
            budget_identity = {
                key: value for key, value in budget.items() if key != 'fingerprint'
            }
            if not (
                budget.get('fingerprint') == fingerprint(budget_identity)
                and budget.get('policy_version') == 'frozen-streaming-source-budget-v1'
                and budget.get('source_id') == source_id
                and budget.get('source_sha256') == source_hash
            ):
                return ()
            if require_completed:
                progress = json.loads(
                    (source_dir / 'analysis_progress.json').read_text(
                        encoding='utf-8-sig'
                    )
                )
                state = json.loads(
                    (source_dir / 'stage_state.json').read_text(encoding='utf-8-sig')
                )
                state_identity = {
                    key: value for key, value in state.items() if key != 'fingerprint'
                }
                if not (
                    progress.get('source_id') == source_id
                    and progress.get('status') == 'completed'
                    and state.get('source_id') == source_id
                    and state.get('fingerprint') == fingerprint(state_identity)
                ):
                    return ()
                artifact_names = {
                    'shot_catalog_sha256': 'shot_catalog.json',
                    'semantic_shot_catalog_sha256': 'semantic_shot_catalog.json',
                    'transcript_sha256': 'transcript.json',
                }
                artifacts = state.get('artifacts')
                if not isinstance(artifacts, dict):
                    return ()
                for key, name in artifact_names.items():
                    artifact = source_dir / name
                    if (
                        not artifact.is_file()
                        or artifacts.get(key) != _sha256_file(artifact)
                    ):
                        return ()
            paths.append(source_path)
        return tuple(paths)
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        return ()


def source_analysis_paths_after_failed_acquisition(
    output: Path,
) -> tuple[Path, ...]:
    """Return all exact task-local inputs, including unfinished checkpoints.

    Once every selected download has a signed frozen analysis budget, a failed
    overlap resume must reuse those bytes. Re-downloading the same video ID can
    yield a different rendition and cannot safely replace the frozen source.
    """

    return _source_analysis_paths_after_failed_acquisition(
        output,
        require_completed=False,
    )


def completed_source_analysis_paths_after_failed_acquisition(
    output: Path,
) -> tuple[Path, ...]:
    """Return exact task-local inputs only when every source checkpoint verifies."""

    return _source_analysis_paths_after_failed_acquisition(
        output,
        require_completed=True,
    )


def is_pre_download_initialization_failure(output: Path) -> bool:
    if (output / 'request.json').exists():
        return False
    acquisition = output / 'web_acquisition'
    if (acquisition / 'youtube_download_completeness.json').exists():
        return False
    try:
        def read(path):
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict):
                raise ValueError('Expected an audit object')
            return data
        overlap = read(output / 'source_analysis_overlap.json')
        search = read(acquisition / 'youtube_search_candidates.json')
        attempts = read(acquisition / 'youtube_search_attempts.json')
        selection = read(acquisition / 'youtube_candidate_selection.json')
        ids = selection.get('selected_video_ids', [])
        candidates = {row['video_id'] for row in search.get('candidates', [])}
        return bool(
            (output / 'initial_draft.json').is_file()
            and (output / 'initial_script.txt').is_file()
            and attempts.get('complete') is True
            and search.get('cache_key')
            and selection.get('search_cache_key') == search['cache_key']
            and ids and len(ids) == len(set(ids)) and set(ids) <= candidates
            and ids == overlap.get('selected_video_ids')
            and overlap.get('queued_source_ids') == []
            and overlap.get('completed_source_ids') == []
            and overlap.get('final_request_fingerprint') is None
            and any(row.get('event') == 'acquisition_failed_after_partial_analysis'
                    for row in overlap.get('events', []))
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
