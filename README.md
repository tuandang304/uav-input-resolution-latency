# Mean latency budgets hide slow frames: per-image input resolution for UAV object detection

Code and numerical results for the paper by Dang Thanh Tuan, Phan Anh Minh, Nguyen Thien Thanh, Huynh Thanh Viet and Nguyen Van Chien. VisDrone and UAVDT images, checkpoint weights and raw detections are not included.

Run `python check.py` with NumPy 2.4.2 to verify the exported table against the saved bootstrap draws. This checks the aggregation only. It does not retrain YOLO or score new predictions.

The results array in paired.npz has axes for checkpoint seeds (42, 137, 2027), policy (fixed, adaptive), sample (full, omit 9999938, omit 9999952, omit both, then 500 paired bootstrap draws), and metrics in labels order. Each weights row specifies multiplicities in prefixes order. The 100 ms threshold was exploratory. The fixed policy never uses 896. The timing columns report milliseconds. The group CSV uses fractions, and the estimates CSV reports percentages and AP points.

The source folders preserve the original scripts for inspection. Training precedes validation timing, five-fold calibration, direct test-dev timing, and paired uncertainty analysis. Each folder includes a revision and run identifier. The scripts depend on the original runner environment variables, machine-specific paths, stored predictions and checkpoint layout. The archive excludes imagery, checkpoint weights and raw detections. The source data are available at https://www.kaggle.com/datasets/hassanmojab/visdrone-det/versions/1.

The accuracy metric uses a custom ignore rule. The 95% intervals reflect variation across filename groups conditional on the three checkpoints. They do not include uncertainty from refitting the threshold, training fresh models or timing another device.

## Exploratory controls

The complement directory stores the planned assignments and timing subsample. Do not pool these sample times with the primary run. In allocation/scores-*.npy the dimensions are subset (same order as the first four paired samples), schedule (routed, 100 global, 100 within-prefix), and metric (masked AP, small AP in points). Global schedules match counts only on the full split. The within-prefix schedules preserve counts under each group exclusion.

In sensitivity/sensitivity.npz the actual and random arrays follow checkpoint, draw, metric order. Each draw uses one fresh within-prefix allocation shared across checkpoints and repeated copies of a prefix. The percentile range includes both group and allocation variation. It is not a confidence interval for a mean effect. Source scripts are archived for inspection. Only check.py is designed to run without the original project data.

## Independent DET audit

Run ff06032f-663c-4045-a38c-566ded0d1a4a. The det-audit matrices have axes schedule (fixed, routed, then 100 within-prefix permutations), class (1 to 10), and IoU (0.50 to 0.95). Suffix 0 denotes the full test-dev split and 1 omits both dominant prefixes. Weights count images containing each class after filtering. The toolkit label denotes an independent Python replication of https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/005445782213e20cb91bc50a597db3dd949e749a, without MATLAB equivalence certification. The macro label denotes equal class weighting.

## Filename block check

Run d8a07acd-b9cf-4062-926b-2e486df0ac08. The blocks directory contains the design and scores for 100 shuffles preserving high-resolution counts in blocks of up to ten sorted names per prefix. The score axes are full or reduced sample, original or shuffled schedule, and masked or small AP. The two thumbnail MSE figures per subset are mean adjacent-pair error and expected error for distinct pairs from the same prefix with matching prefix weights. They describe image similarity only. Recomputing distances requires the original images.

## Reading the archived logs

The sensitivity script inherited an introductory config line about 100 schedules. That describes the allocation inputs. Its design line and saved arrays identify the 500 joint draws. Both median fields are differences relative to a within-prefix random schedule, not fixed 768. Test-dev inference retained up to 1000 detections. The 300-detection comparison was a validation sensitivity check. The independent DET audit caps detections at 500 after ignore-region filtering.

## Second stage

The second-stage directory holds the fixed-input sweep, the 16:9 inputs, the learned selectors, RT-DETRv2-S, UAVDT and the Jetson sessions. Each folder has the source at the commit that ran, the run identifier and the saved results. In timing-<seed>-<mode>.npz the data array has axes image, policy and the entries of columns. Mode ap uses confidence 0.001 and 1000 detections, deploy uses 0.25 and 300. Sessions 1 to 3 give the averages in the paper. Session 4 repeats the 13 policies and adds the gain selector.

The analysis directory holds the scripts for the figures, the group budgets, the queue simulation and the Jetson intervals. They read the original folder layout under the home directory and are archived for inspection. Images, labels, weights and raw detections are excluded.

| Folder | Run | Commit |
| --- | --- | --- |
| rtdetr-mixed-42 | bb11a206-7840-470e-9db6-1c23db6e5254 | 7c28282 |
| rtdetr-mixed-137 | 390c975e-1ed9-4c70-a386-49284d0e5ace | 77090bb |
| rtdetr-mixed-2027 | 069acc8f-7865-4b40-a82d-2a161413086d | 75671e9 |
| rtdetr-frozen-rule | 6c575fae-9cee-4fce-9ec0-6cc249b83bb0 | 03fc330 |
| capped-rule | e1f9ab03-4a18-47dc-a81f-b8b153bf899e | 31c61f4 |
| uavdt-playback-jetson | 46865633-95f9-485c-91bc-476e1d044622 | 6c88e9a |
| laptop-repeat-not-used | ff9c7edb-57bf-4890-880f-4fce7b507a08 | 77b3f9e |
| fixed-800-832 | 27c524d4-1ed6-48a6-b966-1edb568c0eff | 5dc2379 |
| fixed-864-and-wide | ec94e339-5082-49b0-bb99-c6a4d5e8c268 | 9a132c6 |
| wide-static | 9a90789f-3cea-491f-bab8-f3787b8f84ed | 1d4c4d6 |
| wide-544x960 | 0616b3c2-4a7e-4bea-9d91-47512dde8fcd | 8e9b258 |
| fixed-rule-oracle | 69493f0e-f545-40e2-8b93-d37646906749 | 8bed2c8 |
| rule-oracle-wide | 5a13b306-8ac1-4377-a991-95996c7a54f5 | b476f75 |
| equal-pixels | 5f07c268-a0c5-479c-9fbb-334089568d2e | 85af667 |
| multi-scale-test | e21be0dc-8225-443c-b2b5-fe1624539b84 | f98c02e |
| adascale-training | 9721eb7f-c21a-4171-bd6a-4e4495678b94 | 82be8cb |
| learned-test | 1a6269fd-5cc7-4b87-b1ea-9a5f539950b9 | 48d1a2e |
| gain-training | e57e7769-bb93-4620-be83-41cee4081958 | 6960067 |
| gain-test | 9957ff4e-b9fa-4f67-b711-4c6a9439137d | c80d0b9 |
| rtdetr-square | 35ce39d6-8991-4c14-aee3-68e45fa2077d | 2af381f |
| rtdetr-mixed | 1edd43f0-fe1c-4af1-afba-9b599885c414 | e819a99 |
| uavdt-method-check | db6403a5-f2cc-4e85-a657-6b272f1df01b | e7dd03c |
| uavdt-test | 91e01199-4f25-4f71-94b8-1345e1cdb85e | d10143a |
| jetson-fp16-ap | 3c504cbb-8fa3-4906-bc5d-a1bf84130f83 | 49aadd1 |
| jetson-gain-ap | 3758ef43-24e2-4c05-a70c-935ace59b4bc | e7b84da |
| jetson-session-1 | 8c9c5883-7efa-4a72-80ed-71501bc33a69 | 2bd27ba |
| jetson-session-2 | 8fc09a19-a8a7-4c41-9e71-28f0f63f7553 | 2bd27ba |
| jetson-session-3 | 8f4080b3-b607-439e-b404-697d14b794fb | 2bd27ba |
| jetson-session-4 | 2e45fda3-f8e7-4c70-aa0f-34f331eb0921 | aa34245 |
| time-based-selection | a548c34e-46f1-43c1-9aa3-e1cd7b589317 | 01cdc10 |

## Selection by remaining time

second-stage/time-based-selection holds the simulation on the VisDrone video validation sequences. jetson_score.py recorded the call times (trace-<seed>.npz) and the boxes. stream.py is the simulator and the wider sweep (st-<seed>.txt), ceil.py gives the values without load and sequence intervals (ce-<seed>.txt), and table.py gives the table of the supplement (tb-<seed>.txt, one JSON line per load with AP and the percentage of scored frames whose own boxes were ready). The recorded boxes and the annotations are not included, so the simulation cannot be rerun from this folder alone. The traces also hold test-dev times; no test-dev video frame was scored.

## License

The code is released under the GNU Affero General Public License v3.0 (see LICENSE). VisDrone and UAVDT remain under the terms of their owners.
