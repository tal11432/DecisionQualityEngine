# Autonomous improvement log

Window: from 2027-01-01 13:35 UTC until 2027-01-02 18:00 UTC (or 95% of the weekly Claude limit). Each item: measure first, change, measure again, commit.

## Queue (most valuable first)
2. Attack direction: re-measure with the better teams; abstain rather than flip
3. Player detection: misses of small far players; officials counted as players
4. Goalkeeper detection in single images
5. End-to-end browser smoke tests kept in the repo (image, video, live)
6. Usability: clear Hebrew messages (real cause on detector failure), short how-to, save/export a result picture, phone layout of video/live
7. Pitch calibration: confident-but-wrong cases
8. Video analysis speed
9. Score honesty in the UI: "clearly better" floor, optimism of pass values

## Done
- Team classification: new colour descriptor, kits pooled over the clip/match. Held out: 94.9% -> 95.9% right team, officials given a team 61% -> 39%. No change on the two video clips (tracking swaps dominate there).
