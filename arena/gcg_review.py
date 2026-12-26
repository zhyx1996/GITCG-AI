"""Audit decoded player JSONL offline. Times are read times, not animation times."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .gcg_action_audit import VERBS, match_action
from .gcg_candidates import Rules, model_row, FACES
from .gcg_service import Board, sequence_evidence


def timestamps(path):
    result = {}
    clock = path.with_suffix('.times.jsonl')
    if clock.exists():
        for line in clock.read_bytes().splitlines():
            try:
                item = json.loads(line)
                result[item['end'], item['sha256']] = item['read_ms']
            except (ValueError, KeyError, TypeError):
                continue
    return result


def problems(view):
    for side in ('self', 'opponent'):
        rows = view[side]
        team = rows[0]['features']
        if side == 'self':
            if sum(team.get('dice_'+face, 0) for face in FACES) != team['dice_count']:
                yield 'dice_count'
            if sum(r['kind']=='hand_card' for r in rows) != team['hand_count']:
                yield 'hand_count'
        chars = [r['features'] for r in rows if r['kind']=='character']
        if sum(c.get('active', 0) for c in chars) > 1:
            yield side+'_multiple_active'
        for c in chars:
            for key in ('hp', 'energy'):
                if key in c and 'max_'+key in c and not 0 <= c[key] <= c['max_'+key]:
                    yield side+'_'+key


def audit(path, rules, video_ms=None):
    times = timestamps(path)
    board, prior, flags = Board(), None, set()
    stats, frames = Counter(), []
    segment = 0
    with path.open('rb') as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            ms = times.get((stream.tell(), hashlib.sha256(line).hexdigest()))
            frame = dict(line=i, read_ms=ms, issues=[])
            if ms is not None and video_ms is not None:
                frame['video_seconds'] = (ms-video_ms)/1000
            issues = frame['issues']
            frames.append(frame)
            try:
                event = json.loads(line)
                if 'duel' in event:
                    segment += 1
                    prior, flags = None, set()
                frame['segment'] = segment
                if prior:
                    gap = event['server_seq'] - board.seq
                    if gap <= 0:
                        issues.append('duplicate_or_out_of_order')
                        continue
                    if gap > 1:
                        evidence = frame['sequence_evidence'] = sequence_evidence(event, board.seq)
                        stats['challenge_numbers'] += len(evidence['challenge'])
                        stats['unresolved_numbers'] += evidence['unresolved']
                        if evidence['unresolved']:
                            issues.append('sequence_gap')
                        frame['skipped_numbers'] = gap-1
                    packs = [p for p in event['msg_pack_list']
                             if p.get('controller_id') == board.raw['viewer']
                             and p.get('action_type') in VERBS]
                    if packs and prior['phase']=='action':
                        if 'sequence_gap' in issues or len(packs)!=1 or not prior['global'].get('own_turn'):
                            stats['unaligned'] += len(packs)
                            issues.append('unaligned')
                            if gap > 1 and len(packs)==1 and prior['global'].get('own_turn'):
                                tentative = match_action(board, prior, packs[0])
                                frame['tentative'] = tentative
                                stats['gap_matches_'+str(tentative['matches'])] += 1
                        else:
                            a = frame['action'] = match_action(board, prior, packs[0])
                            status = ('unidentified' if not a['identifiable'] else
                                      'miss' if not a['matches'] else
                                      'ambiguous' if a['matches']>1 else 'unique')
                            stats[status] += 1
                            if status != 'unique':
                                issues.append(status)
                            if a['matches'] and a['payment_match'] is not None:
                                stats['payment_checked'] += 1
                                if not a['payment_match']:
                                    stats['payment_mismatch'] += 1
                                    issues.append('payment_mismatch')
                state = board.feed(event)
                prior = model_row(board, state, rules)
                view = state['visible']
                frame.update(seq=board.seq, phase=view['phase'], round=view['state']['round'],
                             visible=view, candidates=len(prior['legal_actions']))
                warnings = set(prior['_capture_meta']['warnings'])
                frame['new_warnings'] = sorted(warnings-flags)
                flags = warnings
                issues.extend(problems(view))
                stats['states'] += 1
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                issues.append('decode_error:'+type(exc).__name__)
                stats['errors'] += 1
                board, prior = Board(), None
    return dict(source=path.name, counts=dict(stats), segments=segment,
                review_lines=[f['line'] for f in frames if f['issues'] or f.get('new_warnings')],
                frames=frames)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--video-start-ms', type=int, help='Unix milliseconds at video start')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.video_start_ms is not None and len(args.files)!=1:
        parser.error('Use one recording per video start')
    with Rules() as rules:
        reports = [audit(p, rules, args.video_start_ms) for p in args.files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as out:
        json.dump(reports, out, ensure_ascii=False)
    for report in reports:
        print(report['source'], report['counts'], report['review_lines'][:20])
