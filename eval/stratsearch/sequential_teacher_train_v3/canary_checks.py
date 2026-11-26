"""Prepared offline repair. Pure checks: no simulator, subprocess, or filesystem access.
Act mapping verified at public HEAD ab06220cd7409e35e242113533a9b51448cc6303:
SimMain.cs:201 prints CurrentActIndex+1; teacher v1 records CurrentActIndex.
Complete death/trace parity is OPTIONAL and needs original-play recorder evidence.
This does not prove byte identity with a different live binary.
"""
import hashlib
import json
import re

class MissingParityEvidence(RuntimeError):
    pass

def _int(x, name, low=0, high=None):
    if type(x) is not int or x < low or (high is not None and x > high):
        raise AssertionError((name, x))
    return x

def _bool(x, name):
    if type(x) is not bool:
        raise AssertionError((name, x))
    return x

def _error(x):
    # Do NOT treat empty strings, 'None', or other unknown spellings as success.
    return None if x is None or x == '-' else x

def compare_terminal_summary(standard, teacher):
    ordinal = _int(standard['act'], 'play.act_ordinal_raw', 1, 3)
    index = _int(teacher['act'], 'teacher.CurrentActIndex_raw', 0, 2)
    s = dict(won=_bool(standard['won'], 'play.won'),
             floor=_int(standard['floor'], 'play.floor'),
             act_index=ordinal-1, steps=_int(standard['steps'], 'play.steps'),
             error=_error(standard['error']))
    t = dict(won=_bool(teacher['won_fact'], 'teacher.won_fact'),
             floor=_int(teacher['floor'], 'teacher.floor'), act_index=index,
             steps=_int(teacher['steps'], 'teacher.steps'), error=_error(teacher['error']))
    if s['error'] is not None or t['error'] is not None or s != t:
        raise AssertionError(dict(standard_normalized=s, teacher_normalized=t,
                                  play_act_ordinal_raw=ordinal, teacher_act_index_raw=index))
    if teacher['valid_terminal'] is not True or teacher['capped'] is not False:
        raise AssertionError('nonterminal/capped outcome cannot pass parity')
    if teacher['changed'] != 0:
        raise AssertionError('greedy canary must not intervene')
    dead = _bool(teacher['dead_fact'], 'teacher.dead_fact')
    if teacher['status'] == 'terminal_death':
        if t['won'] or not dead or teacher['y_win'] != 0:
            raise AssertionError('inconsistent actual death facts')
    elif teacher['status'] == 'terminal_win':
        # Do not infer !dead from won: retain exact death fact for explicit comparison.
        if not t['won'] or teacher['y_win'] != 1:
            raise AssertionError('inconsistent actual win facts')
    else:
        raise AssertionError('error/abort/timeout is not a valid terminal label')
    return dict(canonical=s, play_act_ordinal_raw=ordinal,
                teacher_act_index_raw=index, act_index=index, teacher_dead_fact=dead,
                mapping='play ordinal minus one vs teacher CurrentActIndex',
                full_parity_verified=False)

def decision_digest(events, *, teacher_legacy=False):
    """All policy callbacks, in order; includes observation and chosen/greedy action.
    Teacher v1 `act` is explicitly adapted from CurrentActIndex; the original-play
    recorder MUST emit the unambiguous `act_index` field. No format guessing.
    """
    if not isinstance(events, list) or not events:
        raise MissingParityEvidence('nonempty complete decision trace required')
    h = hashlib.sha256(b'sts2-decision-parity-v1\n')
    for i, e in enumerate(events):
        if _int(e['index'], 'decision.index') != i:
            raise AssertionError('missing/reordered/duplicated policy callback')
        typ = e['type']
        if not isinstance(typ, str) or not typ:
            raise AssertionError('decision type required')
        raw_hash = e['public_hash']
        if not isinstance(raw_hash, str) or not re.fullmatch(r'[0-9]+', raw_hash):
            raise AssertionError('explicit public observation FNV hash required')
        observation = str(_int(int(raw_hash), 'observation FNV64', 0, 2**64-1))
        act = _int(e['act' if teacher_legacy else 'act_index'], 'decision.act_index', 0, 2)
        greedy = _int(e['greedy'], 'decision.greedy')
        chosen = _int(e['chosen'], 'decision.chosen')
        if chosen != greedy:
            raise AssertionError('both baseline traces must be entirely frozen greedy')
        record = dict(index=i, type=typ, floor=_int(e['floor'], 'decision.floor'),
                      act_index=act, public_hash=observation, greedy=greedy, chosen=chosen)
        h.update((json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=True)+'\n').encode('ascii'))
    return dict(sha256=h.hexdigest(), count=len(events))

def compare_complete_parity(standard, teacher, proof, teacher_events, *,
                            seed, model_sha256, process_pid, stdout_sha256):
    result = compare_terminal_summary(standard, teacher)
    if not isinstance(proof, dict):
        raise MissingParityEvidence('original-play explicit death/full-trace recorder evidence missing')
    expected = dict(schema='standard-play-parity-v1', actual_canonical_seed=seed,
                    model_sha256=model_sha256, process_pid=process_pid,
                    stdout_sha256=stdout_sha256,
                    act_convention='one_based_ordinal', trace_act_convention='zero_based_index')
    if any(proof.get(k) != v for k, v in expected.items()):
        raise AssertionError('missing/wrong recorder provenance or explicit act contract')
    if _bool(proof['dead_fact'], 'original-play.dead_fact') != result['teacher_dead_fact']:
        raise AssertionError('actual terminal death facts differ')
    a = decision_digest(proof['events'])
    b = decision_digest(teacher_events, teacher_legacy=True)
    if a != b:
        raise AssertionError(dict(original_play_trace=a, teacher_trace=b))
    result.update(full_parity_verified=True, death_fact_verified=True, decision_trace=a)
    return result

def guarded_execution(body, cleanup_steps, emit, state):
    """DONE only after successful body AND cleanup; never masks primary error."""
    primary = None
    cleanup_errors = []
    try:
        body()
        state.update(status='SUCCEEDED', success=True)
    except BaseException as exc:
        primary = exc
        state.update(status='FAILED', success=False,
                     error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        for name, fn in cleanup_steps:
            try:
                fn()
            except Exception as exc:
                cleanup_errors.append(dict(stage=name, type=type(exc).__name__, error=str(exc)))
        if cleanup_errors:
            state.update(status='FAILED', success=False, cleanup_errors=cleanup_errors)
        # emit is the driver's atomic write. No old markers may exist at run entry.
        emit('EXIT_STATUS.json', dict(state))
        emit('DONE' if state.get('success') else 'FAILED', dict(state))
        if cleanup_errors and primary is None:
            raise RuntimeError('cleanup failed; success DONE was not written')
