# What other VIctory forks found about CPU time (survey of 30 Nov 2026)

Why: on the 3080 PC (Ryzen 7 5800X, 32 GB) the open world runs at 9 to 16 fps on the
Series S profile, and the card works about 2 ms of a frame. The CPU is the limit:

- the layer's thread that prepares the card's work: 50 ms a frame (median; 59 before the
  default 4 MiB windows came back), 80+ in heavy scenes;
- the title's page-mapping calls (`XMemMapPhysicalPages`, its scatter form, the queue's
  `CopyPageMappingsBatchX`): 689 s in a 45-minute run, 0.2 to 553 ms each. A mapping waits
  for the process's address-space lock, which every protection change of the layer's write
  guards takes too (about 100,000 a second in the world, by the engine's own notes);
- write faults: 536 a frame opened under the guards' shared lock, 4.75 ms waiting for it.

## Forks read

| Fork | Base | What it reports | Useful here |
|---|---|---|---|
| KyleS98/VIctory-Neo | trustno1-coder/VIctory-NVIDIA | 30.7 to 38.9 fps in the cell (Series S, 9950X3D + 3090 Ti) from thread work; open world not measured | **yes**: list threads by core count; store beside the guards; a release queue per list thread; its measurements of the mapping lock |
| trustno1-coder/VIctory-NVIDIA | Marvisak + forks | 26 to 30 fps (Series X, DLSS, RTX 5070) | the switches Neo turned on (`VICTORY_FAULT_UNLOCKED` is only in that tree) |
| vinioliveiras/Flawless-VIctory | cool_fox | 13 to 20 fps indoors, 6 to 10 in a street chase | confirms the open world costs far more CPU than the prison |
| kylepelham/El1xr | AnyXboxX (another layer) | 24 fps open world at 1440p (9950X3D + 5090), 15.7 to 21.2 ms preparing | not portable (different code) |
| DoubleGhosty/cool_fox | CGBJ | "renderer ports": each removes per-frame CPU work | ports 6 and 7 are already on here |
| Marsietiss/Mangrove | - | median ms at matched draw counts | method, not a change |

## Taken into the built-in run (1 Dec)

- `VICTORY_THIN_THREADS` = a quarter of the logical processors, 2 to 8 (4 on a 5800X).
  Neo, on a six-core stand-in: frames over 50 ms 406 and 355 with eight threads, 207 and 187
  with three, the same frame rate.
- `VICTORY_STORE_BESIDE=1`: a store that faults into a guarded block is done beside the
  guard and the block stays read-only: fewer protection changes in the lock the mapping
  calls wait for. On in VIctory-NVIDIA (by Neo's notes).
- `VICTORY_MAP_RUNS=1`, `VICTORY_MAP_SAME=1`: the GPU's page-mapping copies map a run of
  pages as one view and pass over pages that show their page already (before: an unmap and
  a map per 64 KiB page; 13 % of the title's main thread while walking, by an earlier
  profile in this tree). Cost: a later change of one page inside a run maps the rest again.

To compare with the run of 30 Nov: the frame line's "preparing", the stall line's
"title's mapping calls", the watch line's "faults opened under the shared lock".

## Left for later

- `VICTORY_FAULT_UNLOCKED` (VIctory-NVIDIA's `watch.rs`): a fault asks about its one page,
  not a region of hundreds of MB (17 to 3 ms a frame of the title's threads in Neo). A port.
- A release queue per list thread (Neo: 3.3 of 22 ms a frame each lost to one lock).
- The guards' protection changes made with the lock not held, or once for a submission's
  ranges; the buffer views nothing reads left out of the heap pass (Neo's item 30: known,
  not small).
