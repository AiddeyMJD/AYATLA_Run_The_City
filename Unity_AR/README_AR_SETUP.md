# AYATLA AR Run Companion – Unity setup and demo guide

Author: Lydia · Branch: `feature/unity-ar-evaluation` · Hardware assumed: **Windows laptop + webcam, no smartphone**

## 0. What you are building (and what it is not)

A printed picture ("marker") is held in front of the laptop webcam. Unity draws a small virtual
city track on top of it. The runner, obstacles, coins and score on that track mirror the live
AYATLA run.

| Tier | What it shows | Needs AYATLA running? | Marks |
|---|---|---|---|
| 1 | AR object on the marker, animated by `DemoRunSimulator` (labelled *DEMO (simulated)*) | No | "Display an AR object" |
| 2 | Same object driven by the real game over the hub | Yes (keyboard mode, see §7) | Integration bonus |
| 3 | Real gesture-controlled game on laptop A, AR on a **separate laptop B** over the local network (see §7b) | Yes (full system) | "AR on a separate device" |

Honest limits (state them in the paper and presentation):
- It runs in the **Unity Editor Play Mode** with Vuforia's *Webcam Play Mode*. It is not a phone app. Vuforia documents Webcam Play Mode for testing at a PC; I could not confirm support for standalone Windows desktop builds, so do not plan a build.
- It is **marker-based AR** (a printed image target), not markerless plane detection.
- A webcam can normally be opened by only one program. In the Tier 2 demo AYATLA runs in **keyboard mode** (no gesture tracking), because `vision.py` would hold the camera. Gesture control and AR together need a second camera, so run the AR on a **second laptop** (Tier 3, §7b): that laptop's webcam is used only by Unity, and the heavy Unity load stays off the gaming laptop's CPU. The two-laptop setup has been tested on one computer only (hub tests with a non-loopback connection), not yet with a real second laptop and Vuforia, so do not claim that until you have run it.

## 1. Check your Unity version (Unity Hub is only the launcher)

1. Open **Unity Hub → Installs**. If the list is empty, you have no Editor yet.
2. Note the version number of any listed Editor (for example `6000.x.y`).
3. Open Vuforia's Unity "Getting Started" / download page (developer.vuforia.com) and read which Unity versions the current Vuforia Engine supports. **Use a Unity version on that list.**
4. If you have none or an unsupported one: **Installs → Install Editor** → choose a supported **LTS** release. Modules: none are required for Play Mode. Add *Documentation* if you like. Install size is several GB, so start the download now.

## 2. Vuforia account, key and package

1. Create a free account at developer.vuforia.com.
2. **Develop → License Manager → Get Development Key.** Name it `AYATLA`. Copy the key. **Never commit it to Git.**
3. **Downloads →** Vuforia Engine for Unity ("Add Vuforia Engine to a Unity Project"). Keep the downloaded file.
4. In the same Downloads page also get the **sample targets / Core Samples** (printable images). If you cannot find them, make your own target in step 5.

## 3. Create the project

1. Unity Hub → **New project → 3D** (Core or URP both work) → name `AYATLA_AR`, location *inside your repo* as `Unity_AR/` (or copy `Assets/Scripts` in later).
2. Import Vuforia: double-click the downloaded package, or **Window → Package Manager → + → Add package from tarball…** and choose the file. Accept the import.
3. **Window → Vuforia Configuration** (the menu name may differ slightly between versions):
   - **App License Key:** paste your development key.
   - **Play Mode / Webcam:** set to **Webcam**, and pick your laptop camera under *Camera Device*.

## 4. Scene setup

1. Delete the default **Main Camera**.
2. **GameObject → Vuforia Engine → AR Camera.** (It is tagged *MainCamera* automatically.)
3. **GameObject → Vuforia Engine → Image Target.**
   - Select it. In the Inspector set **Type = From Database** and choose a sample database and target (for example one of the sample images).
   - Print that target image (look for a *ForPrint* folder in the Vuforia package, or in Vuforia's sample files). Print at least 10 cm wide on matte paper, good light, no glare.
   - No printer? Show it full-screen on a **second device** (tablet, another laptop). A phone is fine as a *display* for the marker, it does not need to run AR.
   - Alternative: upload any detailed image in the Vuforia **Target Manager**, aim for 4–5 stars, download the Unity database, import it, and select it.
4. Copy `Assets/Scripts/*.cs` from this repo into your project's `Assets/Scripts/`.
5. Right-click the **Image Target → Create Empty** → name it `AYATLA_AR` (it must be a **child** of the Image Target).
6. Select `AYATLA_AR` → **Add Component** three times: `AyatlaHubClient`, `AyatlaRunMirror`, `DemoRunSimulator`.
7. Wire the references (drag from the Hierarchy):
   - `AyatlaRunMirror → Client` = the `AyatlaHubClient` on the same object.
   - `DemoRunSimulator → Mirror` = the `AyatlaRunMirror`; `Client` = the `AyatlaHubClient`.

## 5. Tier 1 test – display the AR object

1. Press **Play**. Hold the printed marker in front of the webcam.
2. The blocky city appears on the marker with the text **DEMO (simulated)**, a runner changing lanes, jumping and sliding, with obstacles and coins coming towards it.
3. If it works: take screenshots, then record a 30–60 s screen video (Windows: `Win+Alt+R` or OBS). **This is your evidence for the 2 marks.**

Adjust in the `AyatlaRunMirror` Inspector (changes apply live in Play Mode, but remember to re-enter values after stopping, as Play Mode edits are not saved):

| Problem | Fix |
|---|---|
| City far too big or too small | `Board Scale` (try 0.004 – 0.05) |
| City lies sideways or faces away | `Rotate Y Degrees` = 90 / 180 / 270 |
| Left and right look swapped | tick `Mirror Left Right` |
| Pink / magenta objects | Edit → Rendering → Materials → Convert Selected Built-in Materials to URP (only if you used URP) |
| Black camera image | Vuforia Configuration → check *Camera Device*; close any other program using the webcam (Zoom, Teams, AYATLA vision) |
| Nothing appears | check the key is pasted, the marker is well lit and fills a good part of the picture, and `AYATLA_AR` is a child of the Image Target |

## 6. What changed in AYATLA (small, additive)

| File | Change |
|---|---|
| `hub.py` | role `"ar"` allowed; message type `run_state` forwarded; `run_state` not written to the log (10 msgs/s) |
| `game.py` | new `emit_run_state()` sends a read-only snapshot about 10 times a second while PLAYING |
| `ar_demo.py`, `AR_Demo.bat` | start hub + game in keyboard mode, skip calibration, start runs |
| `test_ar_feed.py` | tests for the above |

Nothing existing was removed. `run_state` fields are nested under `"data"` so `vision.py` (which merges hub messages into its own dictionary) is not affected. Verified in this sandbox: the existing 5 hub tests plus 2 new ones pass, and a real game process emitted `run_state` to a fake AR client. **Not verified:** the Unity scripts inside Unity (they compile against Unity API stubs only), Vuforia, and your webcam.

## 7. Tier 2 – live mirror of a real run

1. **Close** `AYATLA.bat`, Recorder, Zoom/Teams: anything using the camera.
2. Double-click **`RUN - The City AYATLA/AR_Demo.bat`**. A game window opens and the console waits.
3. In Unity, on `DemoRunSimulator` **untick `Simulate When Idle`**, then press **Play** and show the marker.
4. Click the console, press **Enter** → a run starts. Click the game window and play with the keyboard: **J** jump, **S** slide, **←/→** lane.
5. The AR city shows the HUD text **AYATLA LIVE** and follows the run. When you crash, it shows *CRASH – GAME OVER*.
6. Press Enter in the console for the next run; `q` + Enter quits everything.

If the AR stays on "waiting for AYATLA hub": the hub is not running, or something else holds port 5000 (close old `hub.py` windows). Loopback only, so no firewall prompt is expected.

## 7b. Tier 3 – AR on a second laptop (full gesture game on laptop A)

Why: Unity + Vuforia is heavy. Running it next to vision.py (MediaPipe + YOLO) on one laptop starves both, and both want a webcam. So the game stays on **laptop A** and Unity runs on **laptop B** (its own webcam sees the printed marker).

**Laptop A (game):**
1. Put both laptops on the same Wi-Fi / hotspot. On Windows set that network to **Private**.
2. Start the system with the extra flag: `python run_ayatla.py --ar-lan` (or `python hub.py --lan` if you start the pieces by hand).
3. The `[hub]` line prints: `AR laptop: set Host to one of 192.168.x.x ...`. Note that address.
4. The first time, Windows asks to allow Python through the firewall: allow it for **Private** networks only.

**Laptop B (Unity):**
1. In the Unity Hierarchy select `AYATLA_AR` → `AyatlaHubClient` → set **Host** to laptop A's address from step 3 (Port stays 5000).
2. Press **Play** and show the marker. The HUD changes from "waiting for AYATLA hub" to the live run.

What laptop B can see (and nothing else): the screen name (`context`) and the run snapshot (`run_state`: lane, score, obstacles, coins). It cannot send anything that changes the game and it never receives camera images, faces, gaze, identities or settings. Without `--ar-lan` the hub listens on this computer only. These rules are enforced in `hub.py` and tested in `test_ar_feed.py` (`RemoteArTest`).

If B does not connect: check both laptops show the same network name, ping A from B, and check the firewall rule (Private). A guest/hotel Wi-Fi often blocks device-to-device traffic: use a phone hotspot.

## 8. Demonstration script (3 minutes)

1. Show the marker and the empty webcam view. 2. Press Play: city appears (Tier 1). 3. Start `AR_Demo.bat`, start a run, jump and slide while pointing at the AR city. 4. Crash on purpose to show the game-over state. 5. State the limitations from §0.

## 9. Git and hand-off

```
git checkout -b feature/unity-ar-evaluation
git add "RUN - The City AYATLA/hub.py" "RUN - The City AYATLA/game.py" \
        "RUN - The City AYATLA/ar_demo.py" "RUN - The City AYATLA/AR_Demo.bat" \
        "RUN - The City AYATLA/test_ar_feed.py" Unity_AR
git commit -m "Add Unity AR run companion (Vuforia webcam) and run_state feed"
git push -u origin feature/unity-ar-evaluation
```
Tell **Tiko** (integration) that `hub.py` and `game.py` were touched (merge conflicts are likely if others edited them). Tell **Anas** only that the hub accepts a new `ar` role: no vision or tracking data is needed for this approach.
