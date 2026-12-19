# CS484 Phase IV handoff for Youssef Gamal

Use the RUN folder as the working directory. Python 3.12.10 tested. No new runtime packages. Double-click Demo_Youssef.bat for offline tests with standard Python. Run Setup.bat once for the camera, mouse canvas and game. It installs requirements.txt into .venv.

## What changed
Existing recognition code in dollar1_recognizer.py, templates/dollar1_*.json, vision.py, common.py and hub.py is retained. The original gameplay gestures and the optional color detector remain separate. run_ayatla.py starts the object service once. action_recognizer.py serializes track updates and expiration. ACTION_RECOGNITION_README.md documents the protocol. Demo_Youssef.bat runs tests and both demos. New replay_tracks.py and example_tracks.jsonl provide offline verification with timestamped data. The example is synthetic. Evidence.txt records the test run.

## Demonstration
1. Run Demo_Youssef.bat. Follow the held-out squat trace. Compare the two directions of lean and the squat score. Review the object cases with the same label and different paths.
2. Run python replay_tracks.py example_tracks.jsonl --expect obj_circle_cw obj_swipe_left
3. For manual input after setup run .venv\Scripts\python.exe action_recognizer.py --mode demo-object --draw and trace a circle. This uses the mouse.
4. Launch AYATLA.bat, complete calibration and enter gameplay. In the vision window observe Action while leaning each way, squatting and raising both wrists. Return to neutral between attempts. Confirm existing controls still work. Record expected action, observed action and misses. Include stationary periods to check false triggers.
5. Anas should use one camera owner and send the documented object_track messages through TCP localhost port 5000. Use stable IDs, normalized centers with y increasing downwards, Unix seconds, and a consistent mirror convention. Keep the same bottle ID for a clockwise loop and then a left swipe, pausing between strokes. Repeat the loop with another class. Inspect the action service log. Save one timestamped message per line to real.jsonl. Run python replay_tracks.py real.jsonl and compare with the observed movements. No live tracks were available for this handoff.

## Tiko
The local source is an extracted snapshot. Compare against feature/action-recognition before merging. Preserve other team changes in shared files. Do not launch a duplicate service or translate action into a second gameplay gesture. Inspect source, name, score and accepted on action events. Merge the paper sections and renumber citations in the main bibliography. The LaTeX fragment requires the parent IEEEtran document. Use the offline evaluation only as a preliminary check, separate from participant experiments. The slides are supplied separately for Anas.
