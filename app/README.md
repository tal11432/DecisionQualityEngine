# Decision Score app

**Static site (no server, no install):** open `app/static/index.html` in a browser, or publish the folder `app/static/` as is (for example GitHub Pages: Settings -> Pages -> deploy from a branch -> folder). Everything is computed in the browser by `engine.js`; the screenshot and the marks never leave the page.

Upload a screenshot (optional), choose which part of the pitch it shows or calibrate the perspective from known pitch corners (4-5 clicks), and mark the ball carrier, teammates, opponents and the opposing keeper (drag to move, right-click to delete). Choose whether the attacked goal is on the right or the left of the picture. The app scores every option it can see (a shot from x >= 60 and ground passes of 3-40 m to the marked teammates) and lists up to 10 above the score threshold; click rows in the table to draw them on the image.

## Automatic calibration (roadmap stage 1)
`static/pitch.js` calibrates a broadcast frame by itself: grass mask, thin bright line pixels, Hough lines, search over which line is which, refinement, goal posts as tie-breaker. Handles appear for correction; manual calibration remains available. A view of the centre circle (no penalty area) is calibrated from the circle, the halfway line and a touchline; the attack is then taken to go right unless set otherwise (before 2027-01 such views were fitted as a goal end, about 50 m wrong).

Evaluation: annotated SoccerNet calibration frames that show a penalty area (`stage0/fetch_testset.py`, for local testing only, not committed), `stage0/to_rgba.py` then `node stage0/eval_pitch.js <dir> out.json`. The error is the distance in metres from annotated line points to the corresponding template line; a frame passes when the median is at most 1 m.

On the still-picture page the result is also checked against the people found: the calibration implies a camera, and that camera says how tall a standing person must look. If the boxes do not fit, the calibration is redone with them as a guide, or marked as not to be trusted (`stage0/calib_check_results.txt`).

## Automatic player detection (roadmap stage 2)
`static/squad.js`: tiled YOLOX-S over the whole frame, shirt-and-shorts colour clustering into two teams, keeper = odd kit inside the penalty area. The user taps the ball carrier; officials and unclear people are left out. Needs the model download (works from a local run or a hosted site, not inside the private claude.ai page). On a computer the picture page uses the larger YOLOX-M (101 MB, the authors' release 0.1.1rc0, Apache-2.0, kept in the browser's database) unless "זיהוי מדויק" is unticked; the video page does the same (about 1.5 times slower); phones and live use YOLOX-S.
Evaluation: `stage0/fetch_players.py` (SoccerNet Game State frames, local only), `stage0/to_rgba.py`, then `node stage0/eval_players.js <dir> <yolox_s.onnx> out.json` (needs onnxruntime-node).

## Pass into space (experimental)
The button under the table searches a grid of targets in the attacking half for the best ground pass into space; the "check a point" tool evaluates one tapped spot. It rests on unfitted assumptions (everyone starts standing and runs at the same speed) and is separate from the Decision Score (amendment S).

## On a phone
The page adapts to a narrow screen (the image stays on screen while you scroll the table). Tap to place, drag to move, two fingers to zoom and pan; the "מחק" (delete) and "שוכב" (lying) buttons replace right-click and double-click. A phone needs the page hosted somewhere (or the artifact link, where automatic detection is blocked); detection downloads 36 MB on first use.

## Automatic player detection (snap to the feet)
With a screenshot loaded, each click is refined by a person detector (YOLOX-S, Apache-2.0, COCO) run in the browser through onnxruntime-web: the detector looks at a crop around the click, takes the person under it and moves the point to the bottom centre of the box (the feet, which is what the perspective calibration needs); a player lying on the ground (box wider than tall) is marked as lying. The first use downloads the runtime (jsdelivr) and the 36 MB model (Hugging Face), cached afterwards; the image itself is never uploaded. Untick the box to mark by hand. If the download is blocked (offline, a sandboxed page) the manual marking keeps working.

## Files
* `static/detect.js`: the detector wrapper. `static/index.html`, `static/engine.js` (a port of `research/dq/dscore`), `static/models.js` (generated coefficients, 5 KB).
* `export_models.py` regenerates `models.js` from `research/dq/*.pkl` after any model change.
* `parity.js` + `tests/test_js_parity.py`: the JavaScript engine reproduces the Python scoring on random situations (max difference in Q about 1e-16).
* `server.py`, `api.py`: the optional local Python server (the page does not need it).
* `examples/`: calibration examples on a broadcast screenshot: **do not publish** (the image belongs to the broadcaster).

Read the limits in `reports/decision_score_v1.md`: the score is validated in the attacking third only; carries, lofted/through balls, crosses and dribbles are not options; no expert validation. Models trained on StatsBomb open data (attribution required).

## Video (roadmap stage 3, experimental): `static/video.html`

Upload a clip (up to 30 s; camera cuts are handled, see stage 5 below). The page follows the camera on the pitch lines (every 0.2 s), detects players (every 0.4 s) and links them into tracks. The ball is found by itself after the analysis (the detector's peaks joined over the whole clip; right on 62-70% of frames and wrong on 20-28% on clips not used to tune it). Where it is wrong or missing, tap the ball: `static/ball.js` follows it from there (a moving search window, camera motion removed, look + colour + movement, several paths kept alive) and the carrier is derived from it; tap the ball again where the track drifts, or set the carrier by hand. Measured in `stage0/ball_test_results.txt`: 89% of frames right on the development clip (3 taps per 10 s), 69% on the held-out one (6 taps). Playback draws the best option (and the best pass into space); pausing shows the table; a button hides or shows the best option.

Measured on two 10 s annotated clips (SoccerNet Game State, `stage0/video_test_results.txt`): camera followed on all samples, median player position error 0.39 m / 0.55 m (held out); a tapped player was still followed 2 s later in 57% / 50% of cases; keeper labelled 24/24 / 0/24. In headless Chromium with 4 cores, analysing a 6 s clip took about 1 minute through `python app/server.py` and 2 minutes opened as a file; following the ball after a tap took about half a minute more.

End to end (13 clips, small sample, `stage0/decision_test_results.txt`): after one tap on the ball the right carrier was named in 43 of 56 moments, a wrong one in 3, none in 10. With the carrier and attack direction given, following the video's advice instead of the advice from the annotated positions lost more than 10 points twice.

## Live (roadmap stage 4, experimental): `static/live.html`

Sources: camera, a shared window or browser tab, or a video file played as if live. The engine (`static/live-engine.js`, no page code, so it can later sit under another front end) follows the camera and the ball on every frame and re-analyses the newest frame whenever the machine is free; the recommendation shown is a second or a few old, and its age is written on the picture. A camera cut drops everything tied to the shot, and a frame without a pitch or with too few players shows nothing. After every cut the ball has to be tapped again. A camera or screen session is recorded and can be saved or opened in the video page.

Measured (`stage0/live_test_results.txt` and headless Chromium with 4 cores, no real GPU): cuts detected in the test sequences; one analysis took about 1.1-1.3 s when the machine had settled, up to several seconds for the first one of a shot; a small far player was missed by the live detector. Not tried: a real phone, a real TV screen, a real broadcast stream. `python app/server.py` sends the headers that let the detector use several cores; opened as a file it uses one and is much slower.

## Filming a television
A phone filming a TV sees the match small and tilted in a room, and calibration is then often wrong (right on 4 of 16 simulated photos). A button on all three pages takes four taps on the screen corners and straightens every picture before anything looks at it (`static/screen.js`; 10 of 16 right, against 11 of 16 on the broadcast frames themselves; `stage0/tv_test_results.txt`). Only simulated photos were tried.

## Broadcast footage (roadmap stage 5, experimental)

Video and live modes cut the footage into camera shots (players, the ball and the carrier belong to one shot), show nothing on crowd, advertisement, close-up and black pictures, and keep the two kit colours for the whole match. Which goal the carrier's team attacks is worked out from where the two teams stand in wide views of one half. It needs a clear majority, and until there is one the goal in view is assumed (the page says so). A button forces either direction; "half / new match" forgets what was learned.

The inference is a logistic fit over where the two teams stand, accumulated over time. On annotations it had not seen (with noise added to positions and teams) it decided 29 of 35 sequences and was right in 93% of those (`stage0/direction_test_results.txt`); with real detections it has been checked on only two clips. When the carrier attacks the goal outside the picture, the opposing keeper is not seen and is not part of the calculation.

Team colours (changed 2027-01): shirt and shorts are measured separately and pixels like the ground beside the player are ignored; the two kits of a clip or match come from everything seen in it. On annotated boxes of 20 unused sequences this put 95.9% of outfield players in the right team (before: 94.9%) and gave a team to 39% of officials and keepers (before: 61%); on the development sequences the gain was larger. On the two tracked video clips the per-player accuracy did not change (`stage0/team_test_results.txt`).

Detection fixes (2027-01): a pitch calibration that puts more than 30% of the people standing on grass outside the pitch is now distrusted (before, a wrong automatic calibration could delete every player; development frames: 79% -> 83% of players found). The goalkeeper rule favours the person nearest his goal line with a shirt differing somewhat from both kits: on unused frames 67% found (before 29%), 2 wrong picks in 24 (before 4).
