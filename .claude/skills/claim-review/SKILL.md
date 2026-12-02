---
name: claim-review
description: Independent falsification pass over a calibration report or analysis before its conclusions are stated. Use after writing or revising a report under docs/calibration/experiments, or before attributing a discrepancy to hardware (lens, MLA, assembly).
---

Review the report or analysis named in the arguments as an outsider who wants to break it. Work from the files, not from the author's summary. Read `AGENTS.md` (sections "下结论之前" and "观测量能说明什么") and `docs/calibration/errata.md` first.

For every conclusion in the headline and the bold lead sentences:

1. Name the observable it rests on and its order: zeroth moment (brightness, share, modulation), first moment (position, disparity slope), or shape (width, profile).
2. Say whether an observable of that order can support the conclusion at all. A zeroth moment cannot support a statement about where light comes from in the pupil.
3. Write at least two other mechanisms that give the same reading. Always consider: un-focused light through the un-chromed part of the MLA cell, MLA-sensor gap, sampling (integer rounding, lattice phase, interpolation), black level and clipping, saturation, camera thermal state, unrecorded exposure/aperture/focus, and a sample that is not the whole batch.
4. For each alternative, find the measurement in the report that separates it from the stated mechanism, and check the number yourself from the JSON or by re-running the cited command. If no such measurement exists, the conclusion must be reworded as "consistent with" and moved to the open items.
5. Check scope: which other camera, report or script relies on the same premise? List them.
6. Check names: titles, bullet leads, JSON keys and figure titles must state what was measured, not a cause.

Report as a short list: conclusion, verdict (holds / holds with reworded scope / not supported), the separating measurement or its absence, and the exact text to change. Do not edit files; the author applies the changes.
