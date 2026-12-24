---
name: probe-gi-diagnostics
description: Diagnoses TortureRed Probe GI lighting from a picked surface using MCP tools. Use when a pick looks too bright, too dark, leaking, or different from neighbors, ReSTIR GI, or the path tracer, or when identifying, relocating, restoring, or saving GI probe offsets.
---

# Probe GI diagnostics

Investigate a Probe GI artifact from the stored pick. Use the live `torturered` MCP tools. Do not guess from screenshots, camera pose, or unimplemented tools.

The user starts after baking and folding finish and keeps geometry and lighting stable. Camera movement does not move the pick. Picking works in raster mode only.

Read [reference.md](reference.md) for tool fields, rejection reasons, and decision rules.

## Workflow

Copy this checklist and keep looping until the cause, the probe findings, and the next action are all supported by MCP evidence.

```
- [ ] Confirm grid and pick
- [ ] Trace receiver lighting
- [ ] Identify every problematic cage probe
- [ ] Search replacements only for flagged probes
- [ ] Apply only when authorized
- [ ] Validate, then keep, revise, or restore
- [ ] Report per probe
```

### 1. Confirm grid and pick

1. Call `get_gi_probe_grid`. If the grid is missing, stop and say so.
2. Call `get_gi_receiver`. If `NOT_FOUND`, ask for a Shift+left-click on the surface in raster mode. Do not invent a pick.
3. Use the stored `world_position`, `world_normal`, and `view_direction`. Ignore the current camera.

### 2. Trace receiver lighting

1. Call `get_gi_receiver_weights`. Read all eight rows, including rejected corners.
2. Call `get_gi_probe_directional_irradiance` for every contributing probe, with `include_sky_bins` false unless a bin breakdown is needed. Omit `normal` so the pick normal is used.
3. Reconstruct the pick from normalized weights times each probe's `sky_ambient_lum`, `sky_bounce_lum`, and `sun_bounce_lum`. Separate those three sources before discussing the final clamp.
4. Distinguish two visibility questions:
   - Probe-to-receiver: `backface`, `chebyshev`, `reject_reason`.
   - Probe-to-sky: `sky_vis_open_mean` and `sky_ambient`.
5. Chebyshev answers whether the receiver can see the probe. It does not answer whether the receiver can see the sky.
6. The production fetch averages probe sky bins with cage weights. A receiver can inherit sky ambient that the surface does not have. Treat that as a sky-visibility interpolation issue, not as proof that a healthy probe is misplaced.
7. Check `vis_check` and `tier_name` before interpreting fallback. `chebyshev` is the production tier when support remains.

If a tool is missing from the MCP list, say so and continue with the tools that exist. Do not call `get_gi_visibility`, `get_gi_probe_neighborhood`, `evaluate_gi_receiver_variants`, `compare_gi_region`, or `scan_gi_region`.

### 3. Identify problematic probes before searching

Join every weight row to `get_gi_probe_geometry` by probe ID. For each of the eight corners record:

- raw `trilinear`
- `normalized_weight`
- `reject_reason`
- `stored_valid` versus `replay_valid`
- `backface_count` versus `dead_backface_threshold`
- current `offset`
- `min_clearance_m` relative to spacing

Flag a probe when it has useful raw trilinear weight, is rejected or invalid, and a small move could recover support. High raw weight means lost interpolation support, not guaranteed contribution.

Keep the complete findings list even if no replacement is found. Do not drop a high-priority probe because another probe has a nicer trial.

Distinguish:

- Actionable placement: invalid or nearly buried, low clearance, high raw weight, small nudge likely to recover support.
- Legitimate rejection: behind the surface (`backface`), or buried on the wrong side of a floor or wall.
- Healthy contributor: valid, adequate clearance, visible to the receiver. Do not relocate it just because the pick is bright.

### 4. Search replacements separately

For each flagged probe, call `evaluate_gi_probe_offsets` with the current baseline and bounded absolute lattice offsets. Offsets are meters from the lattice point, not deltas from the current position. Stay inside `offset_limit_m`.

Search order:

1. Both signs of the axes suggested by clearance and the nearby blocker.
2. Smaller steps around promising positions.
3. Combinations only after single-axis trials.

Compare classification margin, clearance, displacement, `segment_hit` orientation, receiver visibility and facing, and sky exposure. Investigate a backface exit separately from a move through a wall. A valid candidate can still be on the wrong side of a surface.

`evaluate_gi_probe_offsets` estimates sky with 16 rays. Passing classification or seeing zero sky in those 16 rays does not prove a good replacement. If sky exposure matters, mark it uncertain or gather denser evidence before recommending the move.

Report the best supported candidate and the rejected alternatives, or explain why the search is unresolved.

### 5. Apply only when authorized

Diagnosis and candidate search are read-only. Do not call `set_gi_probe_offset`, `restore_gi_probe_offsets`, or `save_gi_probe_offsets` unless the user asks to apply, keep looping, restore, or save.

When authorized:

1. Move one probe at a time with `set_gi_probe_offset`.
2. After the set returns, validate with `get_gi_probe_geometry` and `get_gi_receiver_weights`. Also re-read `get_gi_receiver` and the contributing probes' directional irradiance.
3. Keep the offset if the probe becomes valid and recovers meaningful interpolation weight, and the pick's lighting change is explained by that recovered support.
4. Restore that probe if it stays invalid, recovers no useful weight, or the move creates a worse leak.
5. Reassess the remaining cage. Continue with the next flagged probe only if the reasoning is still incomplete.
6. Stop relocating when remaining issues are sky-visibility interpolation, legitimate behind-surface rejection, or healthy probes.

A dimmer pick alone is not success. Recovered support plus an explained lighting change is the first-milestone success test. Neighborhood replay and path-tracer comparison are not available yet; do not pretend they ran.

`save_gi_probe_offsets` requires `confirm: true`. Save only after the user explicitly approves keeping the live offsets.

### 6. Report

Separate, for each probe:

- placement priority
- candidate status
- verified lighting outcome

Preserve unresolved high-priority findings. Recommend keep, revise, or revert from measured changes. State whether the pick's brightness comes from lost support, a healthy but sky-exposed contributor, or receiver sky-visibility interpolation.

## Report structure

```markdown
## Pick
position, normal, irradiance_lum, dominant sources

## Cage
accepted probes and weights; rejected probes and reasons

## Findings
every flagged probe, even if no replacement exists

## Recommendation
move, do not move, or remaining interpolation issue

## After any authorized move
before/after validity, weight, irradiance, keep or restore
```

## Examples

**Lost support.** A pick is bright because two cage probes with high raw weight are invalid. Geometry shows 9/32 backfaces and about 2 cm clearance. Flag both. Search each one. Prefer a small nudge that restores validity and receiver visibility without adding sky exposure. If the user authorizes the move, validate with geometry and weights.

**Healthy but sky-exposed probes.** The contributing probes are valid, have adequate clearance, and see the receiver. The surface itself has no sky. Do not relocate those probes to chase darkness. Report sky-visibility interpolation as the remaining issue.

**Missing pick.** `get_gi_receiver` returns `NOT_FOUND`. Ask for Shift+left-click. Do not diagnose from the current cursor.
