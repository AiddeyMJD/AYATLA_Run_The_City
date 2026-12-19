# AYATLA Phase IV — Automated test report

**Date:** 18 December 2026  
**Contributor:** Ahmed  
**Runtime:** Python 3.12.10, Pygame 2.6.1  
**Test scope:** Isolated temporary player profiles, Pygame dummy-driver interface, local hub regression tests

## Result

| Suite | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|
| Greeting storage | 8 | 0 | 0 | 0 |
| Greeting interface and context behavior | 9 | 0 | 0 | 0 |
| Existing hub regression tests | 5 | 0 | 0 | 0 |
| **Total** | **22** | **0** | **0** | **0** |

Command run from the game directory on 18 December 2026:

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_context_greeting test_hub
```

Actual test-runner summary:

```text
Ran 22 tests in 1.435s

OK
```

## Individual results

| # | Test | Result |
|---:|---|---|
| 1 | `GreetingInterfaceTests.test_existing_contextual_gesture_mappings` | PASS |
| 2 | `GreetingInterfaceTests.test_existing_controls_and_greeting_use_distinct_drafts` | PASS |
| 3 | `GreetingInterfaceTests.test_failed_save_feedback_and_retry` | PASS |
| 4 | `GreetingInterfaceTests.test_gesture_interface_create_update_delete` | PASS |
| 5 | `GreetingInterfaceTests.test_guest_cycle_skips_greeting_and_settings_still_work` | PASS |
| 6 | `GreetingInterfaceTests.test_identity_change_clears_previous_players_save_feedback` | PASS |
| 7 | `GreetingInterfaceTests.test_identity_change_discards_previous_players_draft` | PASS |
| 8 | `GreetingInterfaceTests.test_settings_render_for_registered_and_guest_players` | PASS |
| 9 | `GreetingInterfaceTests.test_tracking_loss_freezes_run_and_recovery_resumes` | PASS |
| 10 | `GreetingStorageTests.test_create_read_and_restart` | PASS |
| 11 | `GreetingStorageTests.test_existing_custom_greeting_survives_unrelated_settings_save` | PASS |
| 12 | `GreetingStorageTests.test_failed_atomic_write_preserves_disk_and_memory` | PASS |
| 13 | `GreetingStorageTests.test_guest_cannot_create_or_delete_greeting` | PASS |
| 14 | `GreetingStorageTests.test_invalid_greeting_leaves_profile_unchanged` | PASS |
| 15 | `GreetingStorageTests.test_preserves_other_user_and_unrelated_content` | PASS |
| 16 | `GreetingStorageTests.test_settings_save_preserves_greeting_and_score` | PASS |
| 17 | `GreetingStorageTests.test_update_delete_and_restore_default` | PASS |
| 18 | `HubTests.test_all_commands_and_rule_based_scores` | PASS |
| 19 | `HubTests.test_calibration_tracking_and_forwarding` | PASS |
| 20 | `HubTests.test_guest_clears_user_and_settings_merge` | PASS |
| 21 | `HubTests.test_malformed_invalid_and_fragmented_input` | PASS |
| 22 | `HubTests.test_tracking_lost_found_restores_previous_context` | PASS |

The malformed-input hub test intentionally sends invalid JSON and invalid state/settings messages. The corresponding warning messages during execution are expected; the test passed.

## Additional verification

| Check | Result |
|---|---|
| Patch dry-run against preserved Phase 2 originals | PASS |
| Apply patch to a disposable original-baseline copy using the documented directory prefix and LF handling | PASS |
| Compare SHA-256 of all three patched application files and the generated test file with final Phase 3 files | PASS — byte-for-byte match |
| Real player-profile and Bluetooth registry protection | PASS — SHA-256 hashes verified unchanged across the Phase 3 implementation and isolated test run |
| Existing base gesture-map preservation | PASS — all 11 base mappings unchanged from Phase 2 |
| Full-system startup smoke test during Phase 3 | PASS — game and vision windows responded, all clients joined hub, camera calibration data arrived; temporary test instance shut down cleanly |

## Manual verification pending

**Manual Bluetooth CRUD testing is pending because Ahmed does not currently have a suitable Bluetooth device.** Test profiles are synthetic and all greeting CRUD, identity-change and gesture-dispatch operations are automated. The results establish the code behavior under those test conditions.

Once a suitable device is available, perform the complete hands-free CRUD demonstration in `README_Ahmed.md`, including a restart/reconnect, real JSON override removal and comparison between registered player profiles. Verify physical tracking loss and recovery, and inspect the Settings interface after integration with other team members' modifications.

The package contains this test summary rather than execution logs, environment directories or any real player/device data.
