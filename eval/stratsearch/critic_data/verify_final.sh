#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
unset COMPlus_JitNoInline DOTNET_JitNoInline COMPlus_JitMinOpts DOTNET_JitMinOpts
D=eval/stratsearch/critic_data
printf 'pid=%s started_hkt=%s\n' "$$" "$(date -Iseconds)" > "$D/VERIFY_RUNNING"
timeout -k 3 30 "$DN" "$SIM" stratplay --critic-data 1 --critic-contract-only 1 --critic-out "$D/label_contract_v1_1" --quiet > "$D/label_contract_v1_1.log" 2>&1
printf 'contract_exit=%s\n' "$?" > "$D/verify_status.txt"
SEED=$(python3 -c "import json;print(json.load(open('$D/manifest.json'))['seed_rows'][2]['seed'])")
timeout -k 3 90 "$DN" "$SIM" stratplay --critic-data 1 --critic-out "$D/label_semantics_replay" --critic-run-id replay_run002 --critic-seed "$SEED" --critic-split regression_only --model "$M" --ascension 10 --quiet > "$D/label_semantics_replay.log" 2>&1
printf 'replay_exit=%s\n' "$?" >> "$D/verify_status.txt"
python3 - <<'PY'
from pathlib import Path
import json,datetime
D=Path('eval/stratsearch/critic_data');old=D/'runs/run_002';new=D/'label_semantics_replay'
a=json.loads((old/'label.json').read_text());b=json.loads((new/'label.json').read_text());ma=[json.loads(l) for l in (old/'rows.meta.jsonl').read_text().splitlines()];mb=[json.loads(l) for l in (new/'rows.meta.jsonl').read_text().splitlines()]
checks=dict(unchanged_all_public_observations=[x['observation_hash'] for x in ma]==[x['observation_hash'] for x in mb],unchanged_all_chosen_actions=[x['action'] for x in ma]==[x['action'] for x in mb],unchanged_terminal_facts=all(a[k]==b[k] for k in ['seed','won_fact','dead_fact','over_fact','observed_floor','steps']),corrected_scripted_win_label=b['status']=='terminal_win' and b['y_win']==1,canonical_seed_matches=b['actual_canonical_seed']==b['seed'],terminal_room_is_victory=b['terminal_room_is_victory'] is True,csharp_label_contract_pass=json.loads((D/'label_contract_v1_1/label_unit_tests.json').read_text())['pass'])
result=dict(hkt=datetime.datetime.now().astimezone().isoformat(),checks=checks,all_pass=all(checks.values()),actual_terminal_room=b['terminal_room'],observations_compared=len(ma),additional_independent_training_runs=0,note='Same-seed real-policy replay validates labeling contract and collection noninterference; not an action-value experiment.')
(D/'final_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert result['all_pass']
PY
printf 'verification_exit=%s finished_hkt=%s\n' "$?" "$(date -Iseconds)" >> "$D/verify_status.txt"
printf 'finished_hkt=%s\n' "$(date -Iseconds)" > "$D/VERIFY_DONE"
echo end
