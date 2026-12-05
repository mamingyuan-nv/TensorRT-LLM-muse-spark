# repro/pareto-jhb: TensorRT-LLM of the GB300 NVL72 atrium Pareto points (OCI JHB)

This branch and the `repro/pareto-jhb/trtllm-*` tags pin the TensorRT-LLM code of the Muse Spark Open AgentX Pareto
points run on OCI JHB GB300 NVL72 from 2026-12-02 to 2026-12-05 (106 pushed runs). The full reproduction guide, the
point and payload tables, the payload manifests and the tools are on the DSB branch `repro/pareto-jhb`, folder
`agentx/musespark/gb300_atrium_tot/repro/` (`REPRO.md`, `points.tsv`, `payloads.tsv`, `payloads/<id>/`,
`tools/build_payload.sh`).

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

| tag | commit | in the branch | pushed records |
|---|---|---|---|
| `repro/pareto-jhb/trtllm-base-0ea4b748b2` | `0ea4b748b2` | yes | every run (the base image) |
| `repro/pareto-jhb/trtllm-image-8bd9379dc7` | `8bd9379dc7` | yes | every run (the 14 baked Python files) |
| `repro/pareto-jhb/trtllm-atrium-265a4fec1f-26e26be089` | `265a4fec1f` | yes | 1 pushed |
| `repro/pareto-jhb/trtllm-atrium-27ad509451-3585d13069` | `27ad509451` | yes | 6 pushed |
| `repro/pareto-jhb/trtllm-atrium-4962e2ec53-d477e4b82d` | `4962e2ec53` | yes | 94 pushed |
| `repro/pareto-jhb/trtllm-atrium-6948501037-963ce1e669` | `6948501037` | yes | 6 pushed |
| `repro/pareto-jhb/trtllm-atrium-739412e86d-9486b8b4b6` | `739412e86d` | yes | 4 pushed |
| `repro/pareto-jhb/trtllm-atrium-866c1430d0-29ae738bb5` | `866c1430d0` | yes | 3 pushed |
| `repro/pareto-jhb/trtllm-atrium-ad5b9d3daf-4f7dda26e7` | `ad5b9d3daf` | yes | 1 pushed |
| `repro/pareto-jhb/trtllm-atrium-b05fd86a0e-8bd6f80de4` | `b05fd86a0e` | no (tag only) | 4 pushed |
| `repro/pareto-jhb/trtllm-atrium-bb77cf1841-4590c01fd6` | `bb77cf1841` | yes | 19 pushed |
| `repro/pareto-jhb/trtllm-atrium-bc333a23ff-f001056f2d` | `bc333a23ff` | yes | 8 pushed |
| `repro/pareto-jhb/trtllm-atrium-ca29078583-939d8a938b` | `ca29078583` | yes | 30 pushed |
| `repro/pareto-jhb/trtllm-atrium-caa04773a3-22077f86da` | `caa04773a3` | yes | 3 pushed |
| `repro/pareto-jhb/trtllm-atrium-e8c743283f-0fe5d7f039` | `e8c743283f` | yes | 15 pushed |
| `repro/pareto-jhb/trtllm-atrium-ec550d31cd-d0d090831a` | `ec550d31cd` | yes | 9 pushed |
| `repro/pareto-jhb/trtllm-atrium-f5d02ddde8-14a939c00d` | `f5d02ddde8` | yes | 1 pushed |
| `repro/pareto-jhb/trtllm-atrium-f7e73c7656-359f94a804` | `f7e73c7656` | yes | 6 pushed |
| `repro/pareto-jhb/trtllm-ctxlw-ce325793d4` | `ce325793d4` | yes | 5 pushed |
| `repro/pareto-jhb/trtllm-ctxpack-bedaee8701` | `bedaee8701` | yes | 15 pushed |
| `repro/pareto-jhb/trtllm-ctxpack-f6475665d3` | `f6475665d3` | yes | 3 pushed |
| `repro/pareto-jhb/trtllm-hs1kf-f8ec682ed3` | `f8ec682ed3` | yes | 8 pushed |
| `repro/pareto-jhb/trtllm-oeplb-4e270f9f23` | `4e270f9f23` | yes | 63 pushed |
| `repro/pareto-jhb/trtllm-tw4-d127399857-a15d46ddf8` | `d127399857` | no (tag only) | 3 pushed |
| `repro/pareto-jhb/trtllm-tw4-d1900cec5f-2ba96c217b` | `d1900cec5f` | no (tag only) | 2 pushed |
| `repro/pareto-jhb/trtllm-twin-6e6412072d-1989ef88f9` | `6e6412072d` | no (tag only) | 2 pushed |

## Points and the payload tags they mount

`x` = p90 interactivity (tokens/s/user), `y` = wall-clock tokens/s/GPU, both as scored by the DSB folder's
`tools/ptscore.py`. Payload `<id>` is tag `repro/pareto-jhb/trtllm-<id>`; the atrium package of each point comes
from the atrium repository (tags `repro/pareto-jhb/atrium-base-356ba0b`, `repro/pareto-jhb/atrium-hostfix-068d97a2`).

| point | Slurm job | IBPL upload(s) | x | y | TensorRT-LLM payloads |
|---|---|---|---|---|---|
| `d16p3c480` | 2548364 | 5ad7c762-7ba6-4ae4-9eae-1c74cff6f495 | 119.0 | 92,273 | (image only) |
| `d16p4c756` | 2548359 | 369ea8dd-e6b7-4482-a5a7-f1b1a79b657c | 94.5 | 111,836 | (image only) |
| `t8b4p1g3c96` | 2548382 | fb8e02b0-71b9-4407-beee-fefc9f102795 | 442.2 | 23,524 | (image only) |
| `t8b1p1g4c52i2` | 2548478 | 03218cc8-82ca-4409-a777-28cc198167a8 | 717.3 | 10,822 | (image only) |
| `d16p3c570` | 2550540 | b746b599-bad4-4872-9fc6-b4886bde2ac0 | 107.8 | 105,303 | (image only) |
| `d16p2c360` | 2550547 | bc6f0eee-0d3f-470d-87c2-64fe71f16a21 | 138.9 | 82,902 | (image only) |
| `t8b16p2g3c230i17` | 2551697 | faa72495-5cda-4033-858a-c3f06bc8db2c | 231.4 | 47,044 | (image only) |
| `t8b4p1g3c96i5` | 2552108 | 1581078d-f326-4a66-a7ae-b9870c4c63e3 | 441.2 | 23,533 | (image only) |
| `d16p2c300` | 2554361 | c8d50827-f62f-44e1-b414-9828907f336e | 146.3 | 72,877 | (image only) |
| `t8b16p2g3c260i17h` | 2554855 | 0dd96b11-ab4f-4cbb-b65b-1e9458a9d83a | 226.1 | 48,470 | (image only) |
| `t8b8p1g3c150h` | 2554885 | 5b6decae-4bf4-4061-a193-d7313f4eb4dc | 312.0 | 33,360 | (image only) |
| `d16p3c600x` | 2555215 | 55660446-3c6d-4e30-a3a9-196042ec33c5 | 107.4 | 106,985 | `atrium-4962e2ec53-d477e4b82d` |
| `d16p2c400x` | 2555219 | ea837312-c014-48c5-8736-c0a3894b53b0 | 136.5 | 88,630 | `atrium-4962e2ec53-d477e4b82d` |
| `t8b4p1g4c128x` | 2555227 | f2100780-891a-46d3-9195-de6d6e43ac38 | 445.7 | 22,790 | `atrium-4962e2ec53-d477e4b82d` |
| `t8b2p1g5c88i3` | 2558848 | 90d6b5a4-6273-4d43-af0e-6ed065bce933 | 522.6 | 14,499 | (image only) |
| `t8b31p2g2c280i32x` | 2559869 | 784421c6-54eb-4256-8903-620d4e103f3f | 181.9 | 65,763 | `atrium-4962e2ec53-d477e4b82d` |
| `t8b16p2g3c260i17xf` | 2560321 | 44ceb49f-5159-4efd-9b19-3dbdf36748cf | 256.9 | 53,023 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b8p2g5c260i9xf` | 2560322 | f2458b48-1c38-433e-af74-77ddd0605d34 | 358.3 | 37,414 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b2p1g5c88i3xf` | 2560167 | 137f62a7-fc3c-4824-a0ef-29dded09da0e | 570.0 | 14,819 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b16p2g3c260i17xf` | 2563513 | 6dfd059b-abf4-4397-bd1e-e04d2c3c3643 | 256.7 | 52,704 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b24p2g2c245i25xf` | 2565274 | 867774c6-dfde-4c79-b854-c52017d45fb0 | 205.8 | 58,676 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b4p1g3c90i5xf` | 2565275 | 6b1ac583-44e5-482b-9ffd-dba5b4d5c2f6 | 472.6 | 23,310 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b31p2g2c280i32xf` | 2565278 | b3e6a125-1ab2-4a7d-b38f-dbfdcce595d7 | 181.9 | 65,765 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b16p2g3c280i17xf` | 2565676 | 3ea2520c-04f3-4328-b2e7-d6198bcfce9a | 253.1 | 53,384 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b2p1g5c96i3xf` | 2565678 | 8ca03346-1778-45a8-9b57-9afa7812f78e | 565.0 | 15,336 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b8p2g4c240i9xf` | 2565650 | 81364f71-b329-4371-9bae-51e042508e6f | 346.8 | 39,848 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b4p1g3c100i5xf` | 2567492 | 756a7662-4dc9-403a-b8a6-f3c077172f7a | 471.5 | 24,592 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b` |
| `t8b16p2g3c280i17xfp` | 2567538 | 4fb69c0a-5c66-49ad-8393-16bfa0300201 | 259.8 | 53,946 | `atrium-4962e2ec53-d477e4b82d`, `atrium-f7e73c7656-359f94a804` |
| `t8b31p2g2c280i32xfn` | 2573432 | 47e33516-4879-49e6-a633-79b471374215, 5d821cb2-6d07-40c5-92ce-6d0e57f0ebea | 185.6 | 63,602 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b31p2g2c266i32xfn` | 2573434 | 3fa60a35-4982-4803-93ae-919b65b42e80, 0de52af7-23a5-4f06-835e-b12ed2ad4ce1 | 183.5 | 66,095 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `d16p2c400xn` | 2573436 | 8d995c77-b294-42d1-b4b2-de1abaa35e6f, 9c6b1df1-e804-4e5f-a8e0-fb47d881f068 | 135.1 | 88,448 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b4p1g3c100i5xfn` | 2573455 | b1c470cc-cdb4-4059-afa7-16d3895cb8a4, 064e185d-3afc-4249-a311-1c57160ab592 | 471.5 | 24,562 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b4p1g3c95i5xfn` | 2573475 | 10e31f22-5b0c-422b-8f4c-cfa015425ff8, 991538de-f318-4730-9a12-11907cf196fe | 472.0 | 23,747 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `d16p2c380xn` | 2573445 | 849c28f4-5a17-4c75-ae15-240a3519210e | 135.7 | 85,382 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b16p2g3c280i17xfpn` | 2573486 | 1cbb3e4a-c032-42e5-9528-fdc7bd737a50 | 259.3 | 54,009 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `atrium-f7e73c7656-359f94a804` |
| `t8b16p2g3c266i17xfpn` | 2573493 | a629de01-7f74-41b1-9a19-e98548e37a1e | 261.4 | 54,064 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `atrium-f7e73c7656-359f94a804` |
| `t8b8p2g4c240i9xfn` | 2573519 | 54992257-5bf2-431b-b119-5c7846ccc78b | 347.0 | 39,868 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b8p2g4c228i9xfn` | 2573553 | 9c08f283-4daa-4248-8e29-9d45ba470b85 | 349.1 | 38,856 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b31p2g2c266i32xftn` | 2579882 | 272467c0-34ba-4d87-9bc6-3a555a7a1410 | 187.5 | 67,057 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b24p2g2c245i25xftn` | 2579881 | c6f34d25-2ba7-4a1d-8f38-8ebd74195394 | 208.9 | 59,763 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `atrium-e8c743283f-0fe5d7f039` |
| `d16p3c600xn` | 2580421 | 49096377-8723-41fe-a253-e8075aeffc8f | 105.0 | 106,673 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039` |
| `t8b4p1g3c100i5xfnod` | 2583595 | 4d35f495-ed40-4871-b5ab-28bfe674e2b2 | 471.7 | 24,582 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b31p2g2c280i32xftnod` | 2583587 | d419f91a-6a76-40b6-8d6b-aece4235b7a7 | 184.1 | 66,617 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b31p2g2c296i32xftnod` | 2583594 | d3bc69e7-f215-4618-880f-83fdbb82cfa7 | 185.4 | 65,916 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b24p2g2c245i25xftnod` | 2583592 | 74f8d355-9046-4a8a-bc3e-d59375538176 | 208.8 | 59,950 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b16p2g3c266i17xfpnod` | 2583590 | 91688a00-9845-4183-8478-7a8511518cf6 | 262.7 | 54,207 | `atrium-4962e2ec53-d477e4b82d`, `atrium-f7e73c7656-359f94a804`, `oeplb-4e270f9f23` |
| `t8b8p2g4c240i9xfnod` | 2583606 | 518316f8-a4ae-44be-9cb9-ae09769b5690 | 347.0 | 40,002 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b24p2g2c245i25xfptwnod` | 2587954 | 0f0318b5-5169-4e02-875d-275a3e37d4c2 | 207.8 | 59,846 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `twin-6e6412072d-1989ef88f9` |
| `t8b31p2g2c266i32xfptwnod` | 2587956 | 5ffc1a54-d702-4f4c-ac5f-4b25f003277a | 185.9 | 67,159 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `twin-6e6412072d-1989ef88f9` |
| `t8b4p1g3c100i5xfnodl` | 2591287 | 2c411064-8043-4bd5-9f4f-7d220093a845 | 469.0 | 24,604 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b31p2g2c266i32xftrnodl` | 2591283 | 11fe6e92-6bdd-4807-a8da-831454c6ce31 | 183.0 | 66,894 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b24p2g2c245i25xftrnodl` | 2591276 | 562947de-41b5-496a-aa89-ae4abd6f1833 | 205.7 | 58,853 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b16p2g3c266i17xfprnodl` | 2591272 | 52f57782-a740-4792-935a-122120b3c145 | 257.4 | 54,403 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-f7e73c7656-359f94a804`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t8b8p2g4c240i9xfrnodl` | 2591285 | 2b911e80-3bbb-41d9-9b23-b8f04ac61e2f | 329.1 | 38,237 | `atrium-4962e2ec53-d477e4b82d`, `atrium-b05fd86a0e-8bd6f80de4`, `atrium-ca29078583-939d8a938b`, `ctxlw-ce325793d4`, `oeplb-4e270f9f23` |
| `t4b31p4g6c600i32xnod` | 2592077 | 48872763-31a7-4151-aa19-524c5814c94a | 133.3 | 82,868 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d1900cec5f-2ba96c217b` |
| `t4b31p4g6c560i32xnod` | 2592076 | 896b7c72-b44e-4775-bd4f-d8cbd7ca77b2 | 136.8 | 79,065 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d1900cec5f-2ba96c217b` |
| `t8b8p1g3c170i9xfnod` | 2602338 | a1ae055b-d87a-4695-b01a-0171f857fe45 | 354.4 | 38,401 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpnod` | 2602345 | 254c67b8-f186-47b4-b984-414bd0983a14 | 263.0 | 54,995 | `atrium-4962e2ec53-d477e4b82d`, `atrium-f7e73c7656-359f94a804`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpanod` | 2602495 | e7e1a8a8-c943-4d78-a93a-3de467bd2366 | 263.6 | 55,047 | `atrium-265a4fec1f-26e26be089`, `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23` |
| `t8b4p1g5c169i5xfnod` | 2602352 | 62fb599b-e5b2-426d-95db-d63c7a83a00b | 476.6 | 25,344 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ca29078583-939d8a938b`, `oeplb-4e270f9f23` |
| `t8b24p3g4c440i25xfpautnod` | 2605094 | 522504a2-8879-4d9a-8283-52cb3eb3888b | 218.9 | 61,083 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-caa04773a3-22077f86da`, `oeplb-4e270f9f23` |
| `t4q4b31p2g4c330i32xnod` | 2606829 | aaf6c244-7cd6-489b-93a4-6bfbd02972e1 | 151.2 | 78,857 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d127399857-a15d46ddf8` |
| `t8b31p3g4c510i32xfpautnod` | 2605097 | c315fb3c-324d-412c-a990-ed14871c7a02 | 196.0 | 67,500 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-caa04773a3-22077f86da`, `oeplb-4e270f9f23` |
| `t8b31p3g4c510i32xfpauetnod` | 2608479 | a14de57e-5f7e-43ac-8f75-6c1af2baa2ef | 194.7 | 67,306 | `atrium-4962e2ec53-d477e4b82d`, `atrium-866c1430d0-29ae738bb5`, `atrium-bb77cf1841-4590c01fd6`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaenod` | 2608478 | 40bc7dd1-5128-4639-bb9b-c62b4a9a452f | 265.1 | 55,044 | `atrium-4962e2ec53-d477e4b82d`, `atrium-866c1430d0-29ae738bb5`, `oeplb-4e270f9f23` |
| `t8b24p3g4c490i25xfpautnod` | 2608880 | 16b8b1a1-a24f-420c-8e7b-b74b02ed4641 | 213.3 | 63,572 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-caa04773a3-22077f86da`, `oeplb-4e270f9f23` |
| `t4q4b24p2g4c330i25xnod` | 2610470 | f1a0a173-d276-4f73-b251-d1b8f9826a6f | 155.1 | 78,160 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d127399857-a15d46ddf8` |
| `t4q4b20p2g4c315i21xnod` | 2610467 | 6157e781-0007-4a88-bb91-de82594a25d3 | 165.7 | 73,625 | `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23`, `tw4-d127399857-a15d46ddf8` |
| `t8b24p3g4c490i25xfpauqtnod` | 2608937 | 3ad7ee58-8dc1-4b63-9465-d82691fbd7e6 | 216.1 | 64,031 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `atrium-bb77cf1841-4590c01fd6`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqetnod` | 2612375 | 5bd83a51-4937-4306-90d5-02911eb5efd1 | 191.4 | 71,945 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ad5b9d3daf-4f7dda26e7`, `atrium-bb77cf1841-4590c01fd6`, `oeplb-4e270f9f23` |
| `t8b6p1g3c141i7xfpauqnod` | 2615196 | f27afe73-19f2-4d90-98e5-3c2a916be0ac | 396.6 | 31,782 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b14p1g2c158i15xfpauqnod` | 2615191 | 24388b75-9814-4efc-9d4c-e3c35c163e2a | 283.2 | 49,408 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqeztnod` | 2617171 | 36844e37-45e6-4d70-ad85-81541e6216d1 | 194.0 | 72,030 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-f5d02ddde8-14a939c00d`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaecnod` | 2617904 | f54493bd-0b77-41d7-a414-0001710e4e73 | 264.1 | 55,379 | `atrium-4962e2ec53-d477e4b82d`, `atrium-866c1430d0-29ae738bb5`, `ctxpack-f6475665d3`, `oeplb-4e270f9f23` |
| `t8b14p2g3c264i15xfpauqnod` | 2617862 | 325c2811-f859-4046-9be6-cb9ab6380f2d | 275.4 | 52,218 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b6p2g5c256i7xfpauqnod` | 2617863 | a4298038-aa6d-44ae-98f2-b2ebc433e05d | 392.3 | 35,516 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekcnod` | 2620716 | c0ff51f4-c0f0-42ae-a593-f13b383862ed | 269.2 | 55,910 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `ctxpack-f6475665d3`, `oeplb-4e270f9f23` |
| `t8b24p3g4c490i25xfpauqktnod` | 2620717 | dc9994f5-2c3d-41d7-9757-3b392bb9281c | 221.6 | 65,128 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqezktnod` | 2620714 | ed283214-509e-4a34-b253-edd232d5875b | 200.4 | 73,092 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekmnod` | 2621598 | 45d2a113-620a-475e-a2d7-96f834fe45e6 | 270.7 | 56,420 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b8p2g4c240i9xfpauqknod` | 2623846 | b0742741-aa7f-4e4c-84d1-279b4864af97 | 361.1 | 40,898 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b14p2g3c264i15xfpauqknod` | 2624165 | 3e76887e-adbf-4e15-b84c-49ac7ed5204d | 283.2 | 53,355 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b8p2g5c300i9xfpauqknod` | 2623848 | 0ddb9eb6-44aa-4e80-9b28-4981dea4261b | 362.9 | 41,511 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b14p2g3c264i15xfpauqkvnod` | 2624620 | 5d55c3b8-2587-4fdf-93c2-fa43a82033e1 | 285.8 | 53,801 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `oeplb-4e270f9f23` |
| `t8b6p2g5c256i7xfpauqkgnod` | 2624627 | 5f038673-f003-4267-9977-5987376391f3 | 404.6 | 36,262 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekvcnod` | 2624622 | 014afc62-4ef9-4318-87ba-3875a41433ba | 273.5 | 55,924 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-f6475665d3`, `oeplb-4e270f9f23` |
| `t8b2p1g3c57i3xfpauqknod` | 2627485 | 3b9890db-676b-4688-aa11-31ff4676cd2f | 562.8 | 15,900 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b16p2g4c380i17xfpaekvmnod` | 2625589 | c41a7112-e66f-4875-b0d0-abf955e51194 | 272.5 | 56,815 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b2p1g3c57i3xfpauqnod` | 2627488 | 048e5ef6-ae95-4014-a572-aa98cedbf183 | 564.6 | 15,857 | `atrium-4962e2ec53-d477e4b82d`, `atrium-6948501037-963ce1e669`, `oeplb-4e270f9f23` |
| `t8b6p2g5c280i7xfpauqkgnod` | 2627492 | feeaf4d1-8c03-4f97-80f4-265ce9b1fb89 | 402.7 | 36,228 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `oeplb-4e270f9f23` |
| `t8b2p1g5c110i3xfpauqknod` | 2627714 | 39edb90d-09d9-40dd-9a34-5b37686816a9 | 567.8 | 16,483 | `atrium-4962e2ec53-d477e4b82d`, `atrium-ec550d31cd-d0d090831a`, `oeplb-4e270f9f23` |
| `t8b6p2g6c338i7xfpauqkgmnod` | 2628856 | 74e31fc8-1333-44d7-be46-428422b2a870 | 403.6 | 36,371 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b14p3g6c571i15xfpauqekvmnod` | 2632703 | 31472877-21f3-4b86-94d8-d66c317d89b9 | 282.5 | 55,427 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqezkstmnod` | 2635634 | b576d605-9f11-4f40-a297-9cbda94e989b | 202.1 | 73,783 | `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `atrium-bc333a23ff-f001056f2d`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `d16p4c756xmn` | 2636992 | 0ffdef6c-6885-4f08-bfd6-1e0c61fee221 | 91.5 | 113,302 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `ctxpack-bedaee8701` |
| `t8b2p1g5c110i3xfpauqkjnod` | 2639237 | 3d3b2656-f82d-47a1-bcf0-a2e24eb2fffb | 574.4 | 16,580 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23` |
| `t8b31p3g4c560i32xfpauqezksytmnod` | 2640031 | 6abaeef0-2320-435a-ba8a-a39fe628c1ac | 202.9 | 73,715 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `atrium-bb77cf1841-4590c01fd6`, `ctxpack-bedaee8701`, `oeplb-4e270f9f23` |
| `t8b16p2g4c417i17xfpaekvyhnod` | 2644445 | 23b6135e-7b81-410a-af7c-01829d5297a5 | 273.3 | 58,156 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b2p1g5c110i3xfpauqkj2nod` | 2645771 | 3f12939a-feba-4202-ab81-98db144c97c3 | 582.5 | 16,656 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `oeplb-4e270f9f23` |
| `t8b16p2g4c417i17xfpaekvyb0hnod` | 2646886 | d4c28df1-54cd-4c7f-a45a-cf2ac1c5d4dc | 273.5 | 58,157 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `d16p3c540xhn` | 2647380 | 3a4c56b0-0abd-4fd0-bf16-a3a7610995c0 | 110.0 | 101,690 | `atrium-4962e2ec53-d477e4b82d`, `atrium-e8c743283f-0fe5d7f039`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3` |
| `t8b8p2g5c336i9xfpauqkyhnod` | 2650298 | 0b237a87-a15d-44f4-875a-189cfc735fba | 362.8 | 42,262 | `atrium-27ad509451-3585d13069`, `atrium-4962e2ec53-d477e4b82d`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b4p2g7c288i5xfpauqekp3afs0hnod` | 2652548 | 6897640f-44ec-4d65-9040-fa5f7216a85d | 460.3 | 29,029 | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b24p3g5c590i25xfpauqezkyp3afts0hnod` | 2653101 | 49dda5dd-e251-4c79-9c55-58e9356381c9 | 228.3 | 66,327 | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `atrium-bb77cf1841-4590c01fd6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b6p2g6c326i7xfpauqekgyp3afs0hnod` | 2653114 | d8ce8e99-e548-41bb-9239-1b4916de0704 | 406.6 | 36,616 | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
| `t8b8p2g5c334i9xfpauqekyp3afs0hnod` | 2653083 | 0334bc55-df57-41ea-8dfc-2606cde6f77d | 361.5 | 42,110 | `atrium-4962e2ec53-d477e4b82d`, `atrium-739412e86d-9486b8b4b6`, `ctxpack-bedaee8701`, `hs1kf-f8ec682ed3`, `oeplb-4e270f9f23` |
