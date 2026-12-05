# repro/pareto-jhb: TensorRT-LLM of the GB300 NVL72 atrium Pareto points (OCI JHB)

This branch and the `repro/pareto-jhb/trtllm-*` tags pin the TensorRT-LLM code of the Muse Spark Open AgentX Pareto
points run on OCI JHB GB300 NVL72 from 2026-12-02 to 2026-12-05 (103 pushed runs and 3 runs in flight at the time of
writing). The full reproduction guide, the point and payload tables, the payload manifests and the tools are on the DSB
branch `repro/pareto-jhb`, folder `agentx/musespark/gb300_atrium_tot/repro/` (`REPRO.md`, `points.tsv`, `payloads.tsv`,
`payloads/<id>/`, `tools/build_payload.sh`).

## How the points used this code

No point ran this branch's tree. Every point ran one image, checkpoint-1130
(`muse-spark-gb300-dep-1130-8bd9379dc7-9945cae.sqsh`, sha256 `ce201a90c001afaf90e8f987180b77840bd6e0f02b47e7e05bc29ba8926ff6c4`:
TensorRT-LLM `0ea4b748b2` + the 14 Python files of `8bd9379dc7`), with per-point payloads bind-mounted read-only over
its `site-packages`. A payload is a content-addressed directory of files from one commit; each recipe checks the
mounted files and the gen target directory against those commits before the client starts (Proof of code), and
`tools/build_payload.sh` rebuilds a payload from its tag and runs the same checks.

## The branch

`repro/pareto-jhb` = `739412e86d` (the gen payload line, pack3) + `git merge --no-ff f8ec682ed3` (the DEP4 ctx line:
context admission, no static EPLB, online EPLB, ctx lever packs, land wait, one-KV-head head split) + `git merge --no-ff
bb77cf1841` (decode CUDA graph capture error mode; its one file is already byte-identical in 739412e86d). The two
lines are path-disjoint over their merge base `8bd9379dc7`; both merges had no conflict, and every path either line
changes has that line's content in the merged tree. Nothing was rebased or squashed: every commit keeps its author
and Signed-off-by lines. The branch keeps the history of 20 of the 24 payload source commits; the other four change
paths the branch also changes and are pinned by their tags only (`b05fd86a0e`, `d127399857`, `d1900cec5f`, `6e6412072d`).

## Tags

| tag | commit | in the branch | records (pushed + pending) |
|---|---|---|---|
| `repro/pareto-jhb/trtllm-base-0ea4b748b2` | `0ea4b748b2` | yes | every run (the base image) |
| `repro/pareto-jhb/trtllm-image-8bd9379dc7` | `8bd9379dc7` | yes | every run (the 14 baked Python files) |
| `repro/pareto-jhb/trtllm-atrium-265a4fec1f-26e26be089` | `265a4fec1f` | yes | 1 pushed |
| `repro/pareto-jhb/trtllm-atrium-27ad509451-3585d13069` | `27ad509451` | yes | 6 pushed |
| `repro/pareto-jhb/trtllm-atrium-4962e2ec53-d477e4b82d` | `4962e2ec53` | yes | 91 pushed + 3 pending |
| `repro/pareto-jhb/trtllm-atrium-6948501037-963ce1e669` | `6948501037` | yes | 6 pushed |
| `repro/pareto-jhb/trtllm-atrium-739412e86d-9486b8b4b6` | `739412e86d` | yes | 1 pushed + 3 pending |
| `repro/pareto-jhb/trtllm-atrium-866c1430d0-29ae738bb5` | `866c1430d0` | yes | 3 pushed |
| `repro/pareto-jhb/trtllm-atrium-ad5b9d3daf-4f7dda26e7` | `ad5b9d3daf` | yes | 1 pushed |
| `repro/pareto-jhb/trtllm-atrium-b05fd86a0e-8bd6f80de4` | `b05fd86a0e` | no (tag only) | 4 pushed |
| `repro/pareto-jhb/trtllm-atrium-bb77cf1841-4590c01fd6` | `bb77cf1841` | yes | 18 pushed + 1 pending |
| `repro/pareto-jhb/trtllm-atrium-bc333a23ff-f001056f2d` | `bc333a23ff` | yes | 8 pushed |
| `repro/pareto-jhb/trtllm-atrium-ca29078583-939d8a938b` | `ca29078583` | yes | 30 pushed |
| `repro/pareto-jhb/trtllm-atrium-caa04773a3-22077f86da` | `caa04773a3` | yes | 3 pushed |
| `repro/pareto-jhb/trtllm-atrium-e8c743283f-0fe5d7f039` | `e8c743283f` | yes | 15 pushed |
| `repro/pareto-jhb/trtllm-atrium-ec550d31cd-d0d090831a` | `ec550d31cd` | yes | 9 pushed |
| `repro/pareto-jhb/trtllm-atrium-f5d02ddde8-14a939c00d` | `f5d02ddde8` | yes | 1 pushed |
| `repro/pareto-jhb/trtllm-atrium-f7e73c7656-359f94a804` | `f7e73c7656` | yes | 6 pushed |
| `repro/pareto-jhb/trtllm-ctxlw-ce325793d4` | `ce325793d4` | yes | 5 pushed |
| `repro/pareto-jhb/trtllm-ctxpack-bedaee8701` | `bedaee8701` | yes | 12 pushed + 3 pending |
| `repro/pareto-jhb/trtllm-ctxpack-f6475665d3` | `f6475665d3` | yes | 3 pushed |
| `repro/pareto-jhb/trtllm-hs1kf-f8ec682ed3` | `f8ec682ed3` | yes | 5 pushed + 3 pending |
| `repro/pareto-jhb/trtllm-oeplb-4e270f9f23` | `4e270f9f23` | yes | 60 pushed + 3 pending |
| `repro/pareto-jhb/trtllm-tw4-d127399857-a15d46ddf8` | `d127399857` | no (tag only) | 3 pushed |
| `repro/pareto-jhb/trtllm-tw4-d1900cec5f-2ba96c217b` | `d1900cec5f` | no (tag only) | 2 pushed |
| `repro/pareto-jhb/trtllm-twin-6e6412072d-1989ef88f9` | `6e6412072d` | no (tag only) | 2 pushed |

## Points and the payload tags they mount

`x` = p90 interactivity (tokens/s/user), `y` = wall-clock tokens/s/GPU, both as scored by the DSB folder's
`tools/ptscore.py`. Payload `<id>` is tag `repro/pareto-jhb/trtllm-<id>`; the atrium package of each point comes
from the atrium repository (tags `repro/pareto-jhb/atrium-base-356ba0b`, `repro/pareto-jhb/atrium-hostfix-068d97a2`).

| point | Slurm job | x | y | TensorRT-LLM payloads |
|---|---|---|---|---|
| `d16p3c480` | 2548364 | 119.0 | 92,273 | (image only) |
| `d16p4c756` | 2548359 | 94.5 | 111,836 | (image only) |
| `t8b4p1g3c96` | 2548382 | 442.2 | 23,524 | (image only) |
| `t8b1p1g4c52i2` | 2548478 | 717.3 | 10,822 | (image only) |
| `d16p3c570` | 2550540 | 107.8 | 105,303 | (image only) |
| `d16p2c360` | 2550547 | 138.9 | 82,902 | (image only) |
| `t8b16p2g3c230i17` | 2551697 | 231.4 | 47,044 | (image only) |
| `t8b4p1g3c96i5` | 2552108 | 441.2 | 23,533 | (image only) |
| `d16p2c300` | 2554361 | 146.3 | 72,877 | (image only) |
| `t8b16p2g3c260i17h` | 2554855 | 226.1 | 48,470 | (image only) |
| `t8b8p1g3c150h` | 2554885 | 312.0 | 33,360 | (image only) |
| `d16p3c600x` | 2555215 | 107.4 | 106,985 | `atrium-4962e2ec53-d477e4b82d` |
| `d16p2c400x` | 2555219 | 136.5 | 88,630 | `atrium-4962e2ec53-d477e4b82d` |
| `t8b4p1g4c128x` | 2555227 | 445.7 | 22,790 | `atrium-4962e2ec53-d477e4b82d` |
| `t8b2p1g5c88i3` | 2558848 | 522.6 | 14,499 | (image only) |
| `t8b31p2g2c280i32x` | 2559869 | 181.9 | 65,763 | `atrium-4962e2ec53-d477e4b82d` |
| `t8b16p2g3c260i17xf` | 2560321 | 256.9 | 53,023 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b8p2g5c260i9xf` | 2560322 | 358.3 | 37,414 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b2p1g5c88i3xf` | 2560167 | 570.0 | 14,819 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b16p2g3c260i17xf` | 2563513 | 256.7 | 52,704 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b24p2g2c245i25xf` | 2565274 | 205.8 | 58,676 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b4p1g3c90i5xf` | 2565275 | 472.6 | 23,310 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b31p2g2c280i32xf` | 2565278 | 181.9 | 65,765 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b16p2g3c280i17xf` | 2565676 | 253.1 | 53,384 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b2p1g5c96i3xf` | 2565678 | 565.0 | 15,336 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b8p2g4c240i9xf` | 2565650 | 346.8 | 39,848 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b4p1g3c100i5xf` | 2567492 | 471.5 | 24,592 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b16p2g3c280i17xfp` | 2567538 | 259.8 | 53,946 | `atrium-4962e2ec53-d477e4b82d`, `atrium-f7e73c7656-359f94a804` |
| `t8b31p2g2c280i32xfn` | 2573432 | 185.6 | 63,602 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b31p2g2c266i32xfn` | 2573434 | 183.5 | 66,095 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `d16p2c400xn` | 2573436 | 135.1 | 88,448 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b4p1g3c100i5xfn` | 2573455 | 471.5 | 24,562 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b4p1g3c95i5xfn` | 2573475 | 472.0 | 23,747 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `d16p2c380xn` | 2573445 | 135.7 | 85,382 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b16p2g3c280i17xfpn` | 2573486 | 259.3 | 54,009 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `atrium-f7e73c7656-359f94a804` |
| `t8b16p2g3c266i17xfpn` | 2573493 | 261.4 | 54,064 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `atrium-f7e73c7656-359f94a804` |
| `t8b8p2g4c240i9xfn` | 2573519 | 347.0 | 39,868 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b8p2g4c228i9xfn` | 2573553 | 349.1 | 38,856 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b31p2g2c266i32xftn` | 2579882 | 187.5 | 67,057 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b24p2g2c245i25xftn` | 2579881 | 208.9 | 59,763 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `d16p3c600xn` | 2580421 | 105.0 | 106,673 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b4p1g3c100i5xfnod` | 2583595 | 471.7 | 24,582 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b31p2g2c280i32xftnod` | 2583587 | 184.1 | 66,617 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b31p2g2c296i32xftnod` | 2583594 | 185.4 | 65,916 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b24p2g2c245i25xftnod` | 2583592 | 208.8 | 59,950 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b16p2g3c266i17xfpnod` | 2583590 | 262.7 | 54,207 | `atrium-4962e2ec53-d477e4b82d`, `atrium-f7e73c7656-359f94a804`, `oeplb-4e270f9f23` |
| `t8b8p2g4c240i9xfnod` | 2583606 | 347.0 | 40,002 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b24p2g2c245i25xfptwnod` | 2587954 | 207.8 | 59,846 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `twin-6e6412072d-1989ef88f9` |
| `t8b31p2g2c266i32xfptwnod` | 2587956 | 185.9 | 67,159 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `twin-6e6412072d-1989ef88f9` |
| `t8b4p1g3c100i5xfnodl` | 2591287 | 469.0 | 24,604 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b31p2g2c266i32xftrnodl` | 2591283 | 183.0 | 66,894 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b24p2g2c245i25xftrnodl` | 2591276 | 205.7 | 58,853 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b16p2g3c266i17xfprnodl` | 2591272 | 257.4 | 54,403 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-f7e73c7656-359f94a804`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b8p2g4c240i9xfrnodl` | 2591285 | 329.1 | 38,237 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t4b31p4g6c600i32xnod` | 2592077 | 133.3 | 82,868 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d1900cec5f-2ba96c217b` |
| `t4b31p4g6c560i32xnod` | 2592076 | 136.8 | 79,065 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d1900cec5f-2ba96c217b` |
| `t8b8p1g3c170i9xfnod` | 2602338 | 354.4 | 38,401 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpnod` | 2602345 | 263.0 | 54,995 | `atrium-4962e2ec53-d477e4b82d`, `atrium-f7e73c7656-359f94a804`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpanod` | 2602495 | 263.6 | 55,047 | `atrium-265a4fec1f-26e26be089`, `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23` |
| `t8b4p1g5c169i5xfnod` | 2602352 | 476.6 | 25,344 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b24p3g4c440i25xfpautnod` | 2605094 | 218.9 | 61,083 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-caa04773a3-22077f86da`, `oeplb-4e270f9f23` |
| `t4q4b31p2g4c330i32xnod` | 2606829 | 151.2 | 78,857 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d127399857-a15d46ddf8` |
| `t8b31p3g4c510i32xfpautnod` | 2605097 | 196.0 | 67,500 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-caa04773a3-22077f86da`, `oeplb-4e270f9f23` |
| `t8b31p3g4c510i32xfpauetnod` | 2608479 | 194.7 | 67,306 | `atrium-4962e2ec53-d477e4b82d`, `atrium-866c1430d0-29ae738bb5`, `atrium-bb77cf1841-4590c01fd6`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaenod` | 2608478 | 265.1 | 55,044 | `atrium-4962e2ec53-d477e4b82d`, `atrium-866c1430d0-29ae738bb5`, `oeplb-4e270f9f23` |
| `t8b24p3g4c490i25xfpautnod` | 2608880 | 213.3 | 63,572 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-caa04773a3-22077f86da`, `oeplb-4e270f9f23` |
| `t4q4b24p2g4c330i25xnod` | 2610470 | 155.1 | 78,160 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d127399857-a15d46ddf8` |
| `t4q4b20p2g4c315i21xnod` | 2610467 | 165.7 | 73,625 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d127399857-a15d46ddf8` |
| `t8b24p3g4c490i25xfpauqtnod` | 2608937 | 216.1 | 64,031 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `atrium-bb77cf1841-4590c01fd6`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqetnod` | 2612375 | 191.4 | 71,945 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ad5b9d3daf-4f7dda26e7`, `atrium-bb77cf1841-4590c01fd6`, `oeplb-4e270f9f23` |
| `t8b6p1g3c141i7xfpauqnod` | 2615196 | 396.6 | 31,782 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b14p1g2c158i15xfpauqnod` | 2615191 | 283.2 | 49,408 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqeztnod` | 2617171 | 194.0 | 72,030 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-f5d02ddde8-14a939c00d`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaecnod` | 2617904 | 264.1 | 55,379 | `atrium-4962e2ec53-d477e4b82d`, `atrium-866c1430d0-29ae738bb5`, `ctxpack-f6475665d3`, `oeplb-4e270f9f23` |
| `t8b14p2g3c264i15xfpauqnod` | 2617862 | 275.4 | 52,218 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b6p2g5c256i7xfpauqnod` | 2617863 | 392.3 | 35,516 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekcnod` | 2620716 | 269.2 | 55,910 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `ctxpack-f6475665d3`, `oeplb-4e270f9f23` |
| `t8b24p3g4c490i25xfpauqktnod` | 2620717 | 221.6 | 65,128 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqezktnod` | 2620714 | 200.4 | 73,092 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekmnod` | 2621598 | 270.7 | 56,420 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b8p2g4c240i9xfpauqknod` | 2623846 | 361.1 | 40,898 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b14p2g3c264i15xfpauqknod` | 2624165 | 283.2 | 53,355 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b8p2g5c300i9xfpauqknod` | 2623848 | 362.9 | 41,511 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b14p2g3c264i15xfpauqkvnod` | 2624620 | 285.8 | 53,801 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `oeplb-4e270f9f23` |
| `t8b6p2g5c256i7xfpauqkgnod` | 2624627 | 404.6 | 36,262 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekvcnod` | 2624622 | 273.5 | 55,924 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-f6475665d3`, `oeplb-4e270f9f23` |
| `t8b2p1g3c57i3xfpauqknod` | 2627485 | 562.8 | 15,900 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekvmnod` | 2625589 | 272.5 | 56,815 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b2p1g3c57i3xfpauqnod` | 2627488 | 564.6 | 15,857 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b6p2g5c280i7xfpauqkgnod` | 2627492 | 402.7 | 36,228 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `oeplb-4e270f9f23` |
| `t8b2p1g5c110i3xfpauqknod` | 2627714 | 567.8 | 16,483 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b6p2g6c338i7xfpauqkgmnod` | 2628856 | 403.6 | 36,371 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b14p3g6c571i15xfpauqekvmnod` | 2632703 | 282.5 | 55,427 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqezkstmnod` | 2635634 | 202.1 | 73,783 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `d16p4c756xmn` | 2636992 | 91.5 | 113,302 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `ctxpack-bedaee8701` |
| `t8b2p1g5c110i3xfpauqkjnod` | 2639237 | 574.4 | 16,580 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqezksytmnod` | 2640031 | 202.9 | 73,715 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b16p2g4c417i17xfpaekvyhnod` | 2644445 | 273.3 | 58,156 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b2p1g5c110i3xfpauqkj2nod` | 2645771 | 582.5 | 16,656 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23` |
| `t8b16p2g4c417i17xfpaekvyb0hnod` | 2646886 | 273.5 | 58,157 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `d16p3c540xhn` | 2647380 | 110.0 | 101,690 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3` |
| `t8b8p2g5c336i9xfpauqkyhnod` | 2650298 | 362.8 | 42,262 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b4p2g7c288i5xfpauqekp3afs0hnod` | 2652548 | 460.3 | 29,029 | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b24p3g5c590i25xfpauqezkyp3afts0hnod` | 2653101 | - | - | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `atrium-bb77cf1841-4590c01fd6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b6p2g6c326i7xfpauqekgyp3afs0hnod` | 2653114 | - | - | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b8p2g5c334i9xfpauqekyp3afs0hnod` | 2653083 | - | - | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
