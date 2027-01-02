# Autonomous improvement log

Window: from 2027-01-01 13:35 UTC until 2027-01-02 18:00 UTC (or 95% of the weekly Claude limit). Each item: measure first, change, measure again, commit.

## Queue (most valuable first)
6. Usability: clear Hebrew messages (real cause on detector failure), short how-to, save/export a result picture, phone layout of video/live
7. Pitch calibration: confident-but-wrong cases (re-searching with players' feet tried: satisfies the metric but the lines are still wrong on 3/3, not adopted; needs line annotations to work on properly)
8. Video analysis speed (working width 1200 saves 20% and costs accuracy; 900 costs a lot: kept 1600 for video)
9. Score honesty in the UI: optimism of pass values (definition kept as the user chose it)

## Done
- Still page: a "check the lines" note on confident fits that explain few of the lines (wrong 16 of 39 such, against 9 of 230 others; much weaker on clips not used to pick it).
- A picture the browser cannot open (corrupt, HEIC) now says so; before, nothing happened.
- Manual calibration with 5 points warns when the clicks contradict each other (synthetic camera: a swapped or misplaced point is caught about 80-100% of the time; clicks within 6 px raise it 0-6% of the time). The 4-point options cannot be checked this way.
- Manual calibration has a midfield option (centre circle + halfway line, 5 clicks); before, every option needed a penalty area, and wide midfield views are where automatic calibration fails most.
- Tried: promoting unsure calibrations that pass the height check. Rejected (0 of 7 right on new clips). Confident fits are still wrong by more than 5 m about 1 time in 12 on unused clips.
- Still pictures: the automatic pitch calibration is checked against the height of the detected people and redone with them as a guide (stage0/calib_check_results.txt). On new clips, confidently-wrong fits 3 -> 1 of 70 frames; on the development clips 14 -> 6 of 100. Video analysis uses it too (camera samples over 5 m wrong 15 -> 11 of 210); so does live mode (one 49 m-wrong recommendation removed, one good one lost, on 6 clips).
- server.py starts with plain Python (numpy was needed just to serve the pages); short Hebrew guide app/GUIDE_HE.md.
- Hebrew text: numbers with "xG" no longer come out scrambled inside right-to-left sentences.
- The detector models are kept in the browser database: no second 101 MB download, also for a page opened from a file (checked).
- Carrier after one tap with the larger detector: 71 -> 79 right of 91.
- Video page: the larger detector too, default on a computer (same best option 73/91 against 52/91; 4 s clip 57 -> 90 s). Live keeps the small one.
- Picture page: larger person detector by default on a computer (same best option 48/69 against 34/63; people missed 20% -> 8%); 101 MB once, kept in cache storage; untick for the small one; phones keep the small one.
- Video page: controls are locked while the clip is analysed or the ball followed (they could move or replace the video mid-read).
- Screenshot: measured end to end (stage0/still_test_results.txt); an unsure pitch fit (usually far off) now warns above the scores and does not mark everything by itself.
- Video: ghost players halved (177 -> 78) by holding a lost track 0.3 s instead of 0.6; evaluator fixed for camera re-fits (same best option 52/91, lost over 10 points 0).
- Video/live camera tracking no longer drifts onto wrong lines unnoticed: fits more than 5 m off 65 -> 23 of 660 samples, more frames show nothing instead (stage0/camera_test_results.txt).
- Image page suggests and marks the carrier when the ball is clearly at someone's feet (30% of pictures with a carrier, 16/17 right; also 8% of free-ball frames); one tap on another player redoes it.
- Video page finds the ball with no tap: 70% right on clips not used to tune it (20% wrong, 10% none); tap still overrides (stage0/ball_test_results.txt).
- Filming a TV (phone camera): calibration right on 4/16 simulated photos; new screen straightening (4 taps) on all three pages gives 10/16 (stage0/tv_test_results.txt).
- Licensing checked (reports/licensing_notes.md): the StatsBomb open-data agreement forbids commercial exploitation of the data or analysis derived from it. TELL THE USER.
- Video page: ball tracking reads frames by playing instead of seeking (48 -> 28 s for a 6 s clip through the server, same accuracy). A tip to use python app/server.py when opened from a file (analysis 120 -> 60 s).
- Ball carrier from one tap, measured on 13 clips: right 43 of 56 moments, wrong 3, none 10 (stage0/eval_carrier.js).
- When no option clears the threshold outside the attacking third, the three pages say that this is normal there.
- Centre-circle views are now calibrated (ellipse + halfway line + touchline). Before, they were taken for a penalty area with high confidence (about 50 m off); now 0.1-0.5 m on 20 of 22 centre frames, the other two marked unsure. Box views unchanged (120 annotated frames identical). Video and live no longer accept an unsure first fit. Found by the new end-to-end check (stage0/eval_decision.js).
- The image and video pages now state that pass values are optimistic (predicted value of attacking-third decisions 31% above realised under this pass definition, 8% under the old one).
- Team classification: new colour descriptor, kits pooled over the clip/match. Held out: 94.9% -> 95.9% right team, officials given a team 61% -> 39%. No change on the two video clips (tracking swaps dominate there).
- Attack direction: fitted evidence score instead of one rule (held-out single frames 71% -> 75-76%; with accumulation, 93% right where it decides, 29/35 sequences).
- Players: wrong calibration no longer deletes them (dev 79 -> 83.4% found). Small far players unchanged (more tiles / lower threshold did not pay).
- Goalkeeper: new rule; held out 9/24 -> 16/24 found, wrong 4 -> 2.
- Image page: 3-step header, calibration folded away when detection is sure, table above the experimental box, rank numbers beside receivers.
- Browser smoke test in tests/ (pages load, image page scores from taps).
- Verdict floor in the UI raised to 0.08 xG (product choice, was 0.03/0.05 and fired on about half of decisions). Research code unchanged. TELL THE USER.
- When the players contradict the automatic calibration the image page now says so and opens the calibration controls. Video tracking settings swept: no meaningful gain.
- Save-picture button and rank numbers in video. Live page: fast/accurate detection choice.
- Check: with the new keeper rule the keeper on clip SNGS-116 is labelled 14/15 samples (was 0/15).
- Trained a small ball detector (430 kB, own training) and added it to the video tracker: 70/74/65% -> 77/79/73% on three unseen clips, taps 21 -> 14. Open: it overfits (more data or augmentation), not used in live mode; weights are trained on SoccerNet frames, whose licence for commercial use is unverified (stage 6).
- Second ball training (120 min, augmentation): better on single pictures (40% vs 35%, top-5 57% vs 49%) but not in the tracker (taps 16-17 vs 14). Not adopted.
- Failure messages in Hebrew with the likely cause (unplayable video file, blocked download, camera refused, screen share on a phone, memory); browser test added.
- Centre fit may anchor on the near touchline when the far one is hidden by the boards (clip 132: five frames recovered). Valid calibration set unchanged (85%) and test set (rerun later) also unchanged.
- End-to-end check, 13 clips, carrier and attack direction given (about 56 moments with a carrier, many in midfield where all options score alike): same best option on about 35, following the video's advice lost more than 10 points twice. Too few moments with a clearly best option (5) to conclude about those.
