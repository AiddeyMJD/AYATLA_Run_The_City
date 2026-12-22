To ensure that the program runs, make sure to have a functioning laptop camera as well as your Bluetooth turned on. Pair your device before launching the game.

To launch the game "RUN - The City," launch the program "AYATLA.bat." Any and all required libraries and such will be installed automatically. If Python is not found, or an older version is found, it should prompt you to download the version used for this project.

Incase of any issues with libraries not being properly installed, the program "Setup.bat" exists.

If calibrations are off, the app "Recorder.bat" can be interacted with and have the recordings of the user attempting said movements to interact with the game properly.

Have fun

## Phase IV extras (run from the "RUN - The City AYATLA" folder)

- Power-up with a real object: hold an object and draw a circle with it (either direction) while playing.
- Progress is saved per player in their profile (runs, total km, coins, completed guide steps). Guests are never saved.
- Expression messages: short supportive / praising messages appear in the run when the estimated expression changes (words only, gameplay is unchanged).
- AR on a second laptop: `python run_ayatla.py --ar-lan`, then follow Unity_AR/README_AR_SETUP.md section 7b.
- Hands-vs-object experiment: `python run_ayatla.py --experiment P01` (one participant per run), then `python anova.py` for the repeated-measures ANOVA. Data go to experiment_data/.
- Tests: `.venv\Scripts\python -m unittest discover` (all should pass).
