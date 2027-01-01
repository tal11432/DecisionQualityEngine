# App roadmap

Working instructions for the next improvements of the Decision Score app. The five stages are the user's list (2027-01-01). Lines marked **(proposed)** are Claude's additions and can be changed or dropped.

## Working rules

- Do one stage at a time, in order. Do not change the tool until the user says to start a stage.
- A stage is done when its checks pass and the user has tried it.
- Manual marking must keep working after every stage. Automation proposes, the user can correct.
- Images and video stay on the user's device.
- The score models do not change in these stages.
- **(proposed)** Report measured accuracy for each stage, including where it fails.

## Stage 0 (proposed): test material and hosting

- Collect 20-30 broadcast screenshots (different stadiums, cameras, both goal sides, day and night) and 3-5 short clips (10-30 s).
- Mark the true pitch corners, players, ball and ball carrier once, by hand. All later accuracy numbers are measured against these.
- Keep the broadcast material out of anything published.
- Decide where the app is hosted. Automatic detection is blocked on the private artifact page, and a phone camera needs an HTTPS site.

## Stage 1: automatic detection of the penalty area, six-yard box and goal

**Status (2027-01-01):** built (`static/pitch.js`). Held-out annotated frames: 51 of 60 within 1 m; 50 of the 52 marked confident are within 1 m. Waiting for the user to try it on their own screenshots. Stage 0 was done with public SoccerNet calibration frames (pitch lines only, no players or ball).

**Goal.** Calibrate without clicking.

- Mask the grass, then extract white line pixels (this removes crowd and advertising boards).
- Canny edge detection and Hough transform to find lines; intersect them for candidate corners.
- Decide which line is which by testing candidate assignments against the real pitch dimensions and keeping the one that explains most white pixels. This step, not the line finding, is the hard part.
- Goal posts and crossbar as an extra anchor.
- If unsure, show the detected points as draggable handles so the user only aligns them. Manual calibration from zero is the last resort.
- **(proposed)** If classic vision is not good enough on the test set, try a pitch-keypoint model.

**Done when (proposed):** on the test screenshots, at least 80% need no correction or only small drags; pitch position error near the goal is about 1 m or less; a wrong fit is reported as uncertain, not presented as correct.

## Stage 2: automatic detection of players, ball and teams

**Status (2027-01-01):** players, teams and goalkeeper built (`static/squad.js`); the ball is not detected (a general and a football model found it in about a fifth of test frames), so the user taps the carrier. Held-out frames: 81% of players and keepers found, team labels right 84% given the carrier, keeper found 7 of 16. Below the targets written here.

**Goal.** One click (or none) from screenshot to options.

- Detect all people in the whole frame (the current YOLOX-S works only around a click). Tile the frame so far players are large enough.
- Detect the ball. The player with the ball at their feet is the carrier.
- Shirt colour clustering: same colour as the carrier = teammate, other colour = opponent.
- Goalkeeper: a shirt colour unlike everyone else **and** close to the goal (so he is not confused with the referee). Ignore referee and assistants.
- The user can fix any label with one tap.
- Risk: the ball is a few pixels wide in broadcast frames and the general model will often miss it. Fallback: the user taps the ball or the carrier. A dedicated ball model may be needed.
- Risk: similar shirt colours, shadows, overlapping players.

**Done when (proposed):** at least 95% of visible players found, team label right for at least 95% of found players, carrier right on at least 85% of test screenshots.

## Stage 3: analysis of an uploaded video

**Status:** first version in `static/video.html`. The tracking is the weak part: a tapped player is still followed 2 s later in only 50-57% of cases on two test clips. The ball is tracked from one tap (89% / 69% of frames right on two clips) and the carrier derived from it; no automatic ball detection.

**Goal.** Upload a clip; each frame shows the carrier's best decision, including the pass into space.

- A button shows or hides the best option during playback.
- Pausing shows the same table as for an image: all options above the threshold; clicking one draws it on the frame.
- The camera moves, so calibration must be tracked from frame to frame.
- Track players and ball across frames; smooth the result so the shown option does not flicker.
- While the ball travels between players there is no carrier: show nothing.
- Assumption for this stage: a single attack toward one goal, one continuous camera shot.
- Speed: detection takes far too long to run on every frame in the browser today. Analyse first with a progress bar, then play back in sync. Use every Nth frame plus tracking, and try WebGPU.
- **(proposed)** Velocities become available from tracking; use them later for the pass into space, which currently assumes everyone starts standing.
- Note: the score was validated on single decision moments, not on every frame of a video.

**Done when (proposed):** a 20 s clip is analysed in under 2 minutes on a laptop, and the overlay follows the players without visible jumps on the test clips.

## Stage 4: real time (live broadcast or phone camera)

**Status:** first version in `static/live.html` + `static/live-engine.js`. Camera cuts and non-play frames are already handled (part of stage 5). No automatic ball detection, so a tap is needed after every cut.

**Overlay on a broadcast (the user wants the design to allow it):** a web page cannot draw over another app or a TV. Possible routes: (a) show a captured tab or window inside our page with the drawings (built; protected streams usually capture as black); (b) a browser extension that draws over a web video player, reusing `live-engine.js` (not built; protected streams would not let it read the picture); (c) a phone camera pointed at the TV, with the drawings on the phone (built as the camera source, not tried on a TV).

**Goal.** Overlay the best option on a live match or on the phone camera view.

- Same show/hide button while running.
- Phone recordings are saved with their results, so replaying one behaves like an uploaded video (stage 3).
- Feasibility first: measure frames per second on the user's phone before building the interface.
- Limits to check: phone browsers cannot capture another app's screen; protected streams capture as black; camera access needs HTTPS; pointing a phone at a TV adds a second perspective distortion; battery and heat.
- A native app may be needed for some of this.

**Done when (proposed):** the shown option is at most about 1 s behind the action on the user's device.

## Stage 5: direction changes and real broadcast footage

**Status:** first version. Shots, non-play pictures and a manual direction button work on test sequences (crowd and close-up were simulated by enlarging real frames; no real advertisement or replay was tried). Automatic attack direction is unreliable and needs better team classification. Replays are not recognised.

**Goal.** Remove the single-attack assumption of stages 3 and 4.

- Detect which team has the ball and which goal it attacks. The visible goal is not always the attacked one: a team can have the ball in front of its own goal.
- Follow changes of possession and direction.
- Detect camera cuts, close-ups, crowd shots, replays, graphics and advertisements; show nothing on them.
- Calibrate again after every cut.

**Done when (proposed):** no overlay on non-play frames in the test clips, and direction is right after each change of possession.

## Stage 6: distribution and marketing (added by the user; not started)

Licensing first: see `reports/licensing_notes.md` (the StatsBomb open-data agreement forbids commercial use without their consent).

**StatsBomb (the user's note):** the open-data page says: "If you publish, share or distribute any research, analysis or insights based on this data, please state the data source as StatsBomb and use our logo, available in our Media Pack." So: credit line + logo in the tool. The full licence PDF has not been read; commercial use is unconfirmed. The user is willing to share revenue with StatsBomb.

- A product name.
- How to distribute it (public site, installable web app, app stores).
- How to earn from it: the user's current idea is advertising, later perhaps a subscription if it catches on.
- To settle first, because they can block commercial use: the licence of the data the scoring models were fitted on (StatsBomb open data), the licences of the detector weights and of anything else shipped, and the rights to broadcast footage that users analyse.

## Open questions for the user

1. Which matters more: laptop or phone?
2. Is publishing the app as a public site acceptable?
3. Can you supply the test screenshots and clips of stage 0?

Note for stage 6: the ball detector (static/ball_net.*) is trained on SoccerNet broadcast frames. Whether such weights may be used commercially has to be checked, like the StatsBomb terms.
