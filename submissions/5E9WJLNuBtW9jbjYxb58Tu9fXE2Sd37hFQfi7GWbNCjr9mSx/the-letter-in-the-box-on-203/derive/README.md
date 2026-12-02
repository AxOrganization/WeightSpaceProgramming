# derive/

Every file here is this entry's own code; it calls the toolkit (`wsp.*`) as shipped and copies no other entry's code.
The upload sequence in `deliver.py` (dry run, payload, `axonry-check`, upload) follows the driver of the finished
`0009599139-0015`. The scripts were written for a longer method in which the unit was its second part: their comments
call it "part 2", and `c1_build.py rebuild` is never called here (METHOD.md, the note at the top).

| file | step |
|---|---|
| `run.py` | the driver: every step in order, the clock, resumable (`--status`); the toolkit copied once if its checkout is read-only |
| `gates.json` | every number the run decides with, fixed before any reading |
| `c2b_common.py` | shared: lettered options, how an answer ends, the box opening |
| `pool.py` | fresh puzzles of every kind, the shipped problems, the case's sets; `--topup`: the top-up |
| `diag.py` | the diagnosis of the letter in the box on the start's answers; the top-up plan |
| `c1_probe.py` | the unit's teacher-forced reads (MLP inputs, layer outputs) at box openings and other positions |
| `c1_build.py` | the unit: cross-fit, layer, unit, write vector, held-out continuation test |
| `deliver.py` | the delivery rule and the upload |
