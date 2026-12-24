# Probe GI diagnostics reference

Field names and decision rules for the shipped MCP tools. Use this after [SKILL.md](SKILL.md).

## Shipped tools

| Tool | Mutates | Use |
| --- | --- | --- |
| `get_gi_probe_grid` | no | spacing, dims, offset limit, unsaved offsets |
| `get_gi_receiver` | no | stored pick and production GI at that surface |
| `get_gi_receiver_weights` | no | eight cage rows from the production fetch |
| `get_gi_probe_geometry` | no | classification replay and six-axis clearance |
| `get_gi_probe_directional_irradiance` | no | sky bounce, sun bounce, sky ambient at a normal |
| `get_gi_probe_irradiance` | no | folded probe lighting |
| `get_gi_probes_near_camera` | no | nearby probe IDs when no pick cage is enough |
| `evaluate_gi_probe_offsets` | no | hypothetical offsets; does not move the live probe |
| `set_gi_probe_offset` | yes | store offset, rebake one probe, request fold |
| `restore_gi_probe_offsets` | yes | restore offsets from before the first MCP set |
| `save_gi_probe_offsets` | yes | write the layout file; requires `confirm: true` |

Not shipped: `get_gi_state`, `get_gi_visibility`, `get_gi_probe_neighborhood`, `get_gi_probe_transport`, `evaluate_gi_receiver_variants`, `compare_gi_region`, `scan_gi_region`.

## Coordinates

- World positions are meters.
- `offset` is the displacement from `lattice_position`. World position is lattice plus offset.
- `evaluate_gi_probe_offsets` and `set_gi_probe_offset` take absolute lattice offsets, not deltas from the current offset.
- Offsets longer than `0.45 * spacing` are rejected. They are not clamped.
- The receiver fetch uses a biased position for the cage cell and Chebyshev distance. Backface uses the unpushed pick position.

## Classification

- 32 stable rays.
- Dead when `backface_count >= 8` (`dead_backface_threshold`).
- `stored_valid` is the baked meta bit. `replay_valid` is the diagnostic replay. They should match.
- `min_clearance_m` is the smallest sampled axial clearance, not a full sphere distance.

## Receiver weights

`reject_reason` values:

- `accepted` — selected weight is positive
- `invalid` — probe failed classification
- `backface` — probe is behind the receiver tangent plane
- `chebyshev` — moments reject the probe-to-receiver path
- `zero_trilinear` — visibility check is off and trilinear weight is zero

`trilinear` is the raw cage weight. `normalized_weight` is the production share after rejection and renormalization. A high `trilinear` with `normalized_weight` 0 is lost support.

`tier_name`:

- `chebyshev` — production weighted fetch
- `backface` — fallback when every Chebyshev weight died
- `trilinear` — last fallback, or visibility check disabled

## Directional lighting

Evaluate at the pick normal unless comparing a different surface.

- `sky_ambient` — direct sky through the probe's 16 visibility bins
- `sky_bounce` — baked sky bounce SH
- `sun_bounce` — baked sun bounce SH
- `sky_vis_open_mean` — mean of the 16 probe sky bins

Receiver irradiance is the weighted blend of contributing probes. Reconstruct source shares from normalized weights times each probe's source luminance.

## Offset evaluation

Each candidate reports classification, clearance, optional `segment_hit`, 16-ray `sky_open_fraction`, and, when a pick exists, `receiver_distance_m`, `receiver_facing`, and `receiver_visible`.

Rules:

- A clear receiver segment is not a prediction of rebaked Chebyshev weight.
- `segment_hit_backface` true means the move crossed a backface, often leaving a thin volume.
- 16 sky rays are a coarse estimate. Zero open samples can miss a real aperture.
- Candidate lighting is unknown until a rebake.

## Mutation

`set_gi_probe_offset` stores the offset, rebakes that probe, and requests a fold. The change stays in memory. `unsaved_offsets` becomes true.

`restore_gi_probe_offsets` returns probes to the offsets they had before the first MCP set since the last bake, load, or save. Omit `probe_indices` to restore every MCP-mutated probe.

`save_gi_probe_offsets` writes the authored layout. Call it only after explicit user approval, with `confirm: true`.

## Decision rules

Flag for placement search when all of these hold:

- the probe is in the pick cage
- raw `trilinear` is useful
- the probe is invalid, or clearance is small relative to spacing
- a small move could put it in open space on the receiver's side

Do not flag solely because:

- the probe is behind the surface
- the probe is valid and already contributes
- the pick is brighter than a neighbor

After an authorized move, keep it when:

- geometry reports valid with a better backface margin
- receiver weights show recovered interpolation weight
- the pick lighting change matches that recovered support

Restore it when the probe stays invalid, gains no useful weight, or the move adds a worse leak.

If healthy probes still feed sky ambient onto a surface with no sky, stop relocating and report the interpolation issue.
