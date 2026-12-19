# AYATLA Phase IV — Ahmed's integration handoff

**Prepared for:** Tiko (project integration)  
**Date:** 18 December 2026  
**Status:** Implementation and automated verification complete. Manual Bluetooth CRUD verification is pending because Ahmed currently has no suitable Bluetooth device.

## 1. Requirements and implemented feature

| Phase IV requirement | Marks | Implementation status |
|---|---:|---|
| CRUD Content based on Context | 2 | Implemented and automatically tested |
| Applying context awareness service from Scenario | 1 | Existing context awareness preserved and regression-tested |

Registered Bluetooth players can personalize the Main Menu greeting through the existing hands-free Settings interface. All operations address the same record within the identified player's profile, `screen_overrides.MAIN_MENU.subtitle`.

| Operation | Implementation |
|---|---|
| Create | Select Warm welcome or Score challenge and confirm with the OK sign to store a subtitle template. |
| Read | `ContextManager.get_screen_content()` resolves the stored subtitle when the identified player enters `MAIN_MENU`. |
| Update | Select the other personalized greeting and confirm to replace the existing template. |
| Delete | Select Default (remove override) and confirm to remove the stored `subtitle` key. Empty parent override objects are pruned when applicable, and other overrides are preserved. |

Available styles are Default (the existing contextual greeting), Warm welcome (`Ready for another run, {display_name}?`) and Score challenge (`Beat your best of {best_score}, {display_name}!`). Templates retain the placeholders so the displayed name and best score remain dynamic. A save failure preserves the draft and previous stored content, with feedback to retry. The greeting row is disabled in guest mode, and guest settings continue to work for the session.

The application still selects content and gesture actions based on its current screen, player mode and profile. Tracking loss stores the previous context and freezes the run. Tracking recovery restores the context and resumes gameplay. The current implementation preserves the existing gesture mappings, hub communication protocol, Bluetooth architecture, camera and recognition systems.

## 2. Package structure and exact changes

The patch is the integration deliverable. The complete modified files are provided for reference and comparison during conflict resolution.

```text
AYATLA_Ahmed_PhaseIV.zip
├── README_Ahmed.md
├── TEST_REPORT.md
├── AYATLA_Phase3.patch
└── RUN - The City AYATLA/
    ├── context_manager.py
    ├── game.py
    ├── test_context_greeting.py
    └── content/
        └── screens.json
```

| File | Changes |
|---|---|
| `context_manager.py` | Adds `main_menu_greeting_styles()` to retrieve raw templates, `get_main_menu_greeting()` to read the active player's override, and the optional keyword `menu_greeting` in `save_settings()`. A supplied template creates/updates the Main Menu subtitle; `None` removes it; omitting the argument preserves the prior override. Validates the style, rejects guest persistence, makes a copy of the profile, writes settings and greeting in one existing atomic JSON operation, and updates memory only after success. Failed atomic writes clean up their temporary file where possible. |
| `game.py` | Adds a separate greeting draft and `begin_settings()`, resets the draft and old feedback when identity changes, extends `focus_4_cycle` to include the greeting for registered users, handles greeting selection in `adjust_setting()`, and saves the change through `save_settings()`. Provides distinct created, updated, deleted and failed feedback, keeps successful greeting feedback visible when a held OK sign repeats, and preserves the existing settings reset and gesture actions. Updates `draw_settings()` to fit the new row, explain selection/deletion and show guest availability. |
| `content/screens.json` | Extends only the `SETTINGS` configuration with the Main Menu greeting option (finger 4), three style values, instructions, guest availability label, success/failure notes and the existing open-palm control-reset wording. Gesture-map entries remain unchanged. |
| `test_context_greeting.py` | Adds 17 isolated storage, gesture/UI, failure-handling and context-recovery regression tests. |
| `AYATLA_Phase3.patch` | Unified patch relative to the game's directory. Contains the three source/config changes and the new test file. |

## 3. Integration procedure for Tiko

Extract the ZIP to a separate handoff folder. In the actual team Git repository, coordinate with teammates working on the game and content files. Check the working tree and preserve existing uncommitted work with an appropriate checkpoint before integrating on a feature branch. The original local project was an extracted ZIP, so no branch, commit, push or merge was performed during this handoff.

From the repository root that contains the `RUN - The City AYATLA` folder, run the following in PowerShell. Replace the example patch path with the location of the extracted patch.

```powershell
git status --short
git switch -c feature/context-awareness
$patch = (Resolve-Path 'C:\path\to\extracted-handoff\AYATLA_Phase3.patch').Path
git -c core.autocrlf=false apply --check --directory='RUN - The City AYATLA' $patch
```

Proceed with the application step only when the check succeeds. The per-command `core.autocrlf=false` keeps the verified LF baseline line endings during application. It leaves the repository's persistent Git configuration as it was.

```powershell
git -c core.autocrlf=false apply --directory='RUN - The City AYATLA' $patch
git status --short
git diff -- 'RUN - The City AYATLA/context_manager.py' 'RUN - The City AYATLA/game.py' 'RUN - The City AYATLA/content/screens.json'
```

If Tiko already has the feature branch, switch to it instead of creating a second branch. The newly created test file should also appear in `git status`. If the repository root is the actual game directory, omit the `--directory` argument.

### Resolving overlaps with teammates

Treat a failed `git apply --check` as a signal to inspect and merge the overlapping hunks. The supplied full files are useful for comparing the intended changes, while the active team versions should retain their current work.

1. Read the patch and inspect the current versions of the affected files. Preserve the existing feature branch checkpoint.
2. If appropriate on that isolated branch, apply with `git -c core.autocrlf=false apply --reject --directory='RUN - The City AYATLA' $patch`. This applies compatible hunks and writes `.rej` files for rejected hunks. Review and merge every rejected change manually, then remove only the resolved reject artifacts.
3. In `game.py`, reconcile any edits to initialization, `refresh_identity()`, `on_enter()`, `do_action()` / `focus_4_cycle`, `begin_settings()`, `adjust_setting()`, `save_settings()` and `draw_settings()`. Keep greeting state separate from control settings, keep the identity-change guard, and preserve existing and newly integrated gesture actions. Review the final Settings row layout and its finger-4 cycle if teammates have added controls.
4. In `content/screens.json`, merge the new row and greeting fields into the existing `SETTINGS` configuration. Retain other settings, contexts, gesture mappings and team-added content. Preserve the style templates, `greeting_help`, `greeting_guest_help`, `greeting_guest_label`, and CRUD/save-failure notes.
5. In `context_manager.py`, preserve the existing content resolution order, the `save_settings()` call contract and the atomic profile update. Integrate the optional greeting argument without losing unrelated profile fields or other context overrides.
6. Review the final diff and run all automated and manual checks below. Resolve all remaining rejects or conflict markers before committing the reviewed feature branch.

The patch has no blob-ID headers for a three-way Git apply. Manual hunk reconciliation is the appropriate recovery when the baseline has diverged. Applying the patch and comparing the resulting files is safer than wholesale replacement of shared `game.py` and `content/screens.json`.

## 4. Automated verification

Use the existing AYATLA Python 3.10–3.12 environment, with Phase 3 verified on Python 3.12.10 and Pygame 2.6.1. From `RUN - The City AYATLA`, run:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_context_greeting test_hub
```

The integration target already contains `test_hub.py` and the unchanged application modules; the handoff includes only the new test file and changed application files. The tests use temporary JSON profiles and loopback hub sockets. The Pygame interface tests use dummy display and audio drivers.

**Actual rerun on 18 December 2026:** 22 tests passed (17 new greeting/context tests and 5 original hub tests), zero failures, errors or skips. The test runner reported `Ran 22 tests in 1.435s` and `OK`. See `TEST_REPORT.md` for the individual results. During Phase 3, an isolated full-system launch also opened both game and vision windows and connected the game, vision and Bluetooth processes to the hub; camera calibration data was received.

Patch verification on 18 December 2026 checked and actually applied the patch to a disposable copy of the preserved Phase 2 originals with `core.autocrlf=false` and the same directory prefix shown above. SHA-256 comparisons matched the current Phase 3 versions of all four result files.

## 5. Hands-free CRUD demonstration

These instructions are for the physical demonstration once a suitable Bluetooth device is available.

1. Launch `AYATLA.bat` from the game folder and complete camera calibration. Select Start Game (one finger, OK sign), select Bluetooth by stepping left, and confirm with OK. Follow the existing registration flow if the device is new (three fingers in Player Mode, select the device using the displayed finger number and confirm with OK). Confirm that the registered profile is active.
2. After a run ends, use the Main Menu gesture shown by the Game Over screen. From Main Menu, select Settings with three fingers and confirm with OK.
3. **Create:** hold or repeat four fingers until Main Menu greeting is highlighted, then lower the hand. Use a lateral step to choose Warm welcome and return to the center. Show OK and observe Greeting created.
4. **Read:** hold an X to return to Main Menu and observe the personalized greeting. The template resolves the identified player's name at display time.
5. **Update:** reopen Settings, focus the greeting again, step to Score challenge, return to the center and show OK. Observe Greeting updated. Return to Main Menu and verify the changed wording/current best score.
6. **Persistence:** exit and relaunch the application. Reconnect the same Bluetooth player and return to Main Menu. Verify the saved style remains visible.
7. **Delete:** return to Settings, focus the greeting, cycle to Default (remove override), and show OK. Observe Greeting deleted. Return to Main Menu and verify the normal contextual greeting. In that player's profile JSON, verify `screen_overrides.MAIN_MENU.subtitle` is absent (the empty parent objects may also have been pruned). Restart and verify default content remains restored.
8. Demonstrate the disabled greeting row in guest mode. When a second registered device/player is available, confirm that each player can save a different greeting independently.

## 6. Context awareness demonstration

1. Launch the game and complete automatic body/hand calibration.
2. Start a run. The body movements are interpreted as gameplay actions in `PLAYING`.
3. Step outside the camera frame for about two seconds. The vision process reports tracking loss, the hub switches to `TRACKING_LOST`, and the current run freezes. Observe the tracking interruption screen.
4. Step back into the frame. Stable body detection causes the hub to restore the previous context, and the game resumes after its existing short get-ready period.
5. Show thumbs up to pause the game. Show fingers to select a pause menu item, then enter Settings to show that lateral steps now adjust the selected setting. This demonstrates context-dependent behavior using existing gestures.
6. Compare a registered player's personalized Main Menu greeting with the guest/default content.

## 7. Remaining manual verification

- **Physical Bluetooth CRUD testing is pending. Ahmed currently does not have a suitable Bluetooth device available.** The automated tests simulate identified players using isolated profiles; they do not establish physical Bluetooth registration or real-camera recognition of the full CRUD gesture sequence.
- With a suitable device, complete the entire create/read/update/restart/delete sequence, verify actual persistent JSON deletion and the independent profiles of two identified players.
- Perform physical tracking loss and recovery during a run, verify the actual camera gesture-selection cycle and confirm Settings rendering after other team changes are merged.
- As in the existing Settings flow, leaving or re-entering Settings before saving may discard an unsaved draft. Complete and save the choice before moving to another screen.

No new application dependencies are required for this implementation. The handoff excludes virtual environments, caches, runtime logs, registered-device records and real player profiles.
