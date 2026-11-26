# Stage3 — public eligibility coverage, not full rollout sampling
Started2026-11-16 22:05 HKT. Laptop reachable and no old simulator/training process. All previous reports/backups retained; binary before_stage3 saved.

Audit: all16 stage2 unknown types depend on public owned cards/relics/potions, public HP/gold/act/floor/unlocks, or constantfalse. Followed CanEnchant, IsRemovable, IsTradable and their getters: card Keywords can call combat hooks, so refuse card-dependent support whenever deck cards have a CombatState. Outside combat those helpers read local public card keywords. Relic tradability reads publicly observable use/melt status and model rule constants; getters audited, no generator access. ZenWeaver threshold125 is constant public model data.

Global35 IsAllowed overrides found. Besides target16, three previously unencountered types (ByrdonisNest/MorphicGrove/WoodCarvings) are public. LuminousChoir remains the1 known hidden relic-availability/prune/refresh coupled predicate; do not evaluate it additionally on the parent. Other opaque/new conditions stay unknown.

New event-selection hook audit: LanternKey.ModifyNextEvent forces WarHistorianRepy in act3, despite its IsAllowed=false. A first-valid event-permutation sampler MUST refuse that override domain rather than mistake visible outcome for raw queue selection. Full search stays disabled.

Plan: pinned-assembly safe support for public predicates; official-method truth comparisons only in isolated timed fork children; real observer on/off trace regression; then bounded rejection sampling of event permutations from PUBLIC ledger only, as a separately defined component with explicit uniform-permutation prior. Never feed true queue/cursor/predicate-child hidden outputs into sampling.

## Additional publicly required queue transition
RunManager marks every primary Event room visited, including non-queue Neow/Ancient entries. Therefore ordinary event cursor does NOT generally start0 at the first regular reveal: each publicly recognized non-queue primary Event visit advances it once. Ledger now records this derived public rule (never reads eventsVisited). Unknown visit/restoration contexts reject. Private child-only cursor/order snapshots will independently test this model; sampler input remains public.jsonl ONLY. Stage2's artificial cursor0 oracle was a specified fixture, not a correct assumption for real run initialization.

Tutorial modifications audit: RunManager.ShouldApplyTutorialModifications returnsfalse in simulator TestMode unless ForceDiscoveryOrderModifications is explicitly enabled. Standard task environment uses this path; event prior is still declared an ideal uniform-permutation component prior, not whole finite-seed posterior.
