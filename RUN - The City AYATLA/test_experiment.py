"""Experiment logic and the repeated-measures ANOVA (no window, no camera)."""
import csv
import os
import random
import tempfile
import unittest

import anova
import experiment as ex


class SequenceAndOrderTests(unittest.TestCase):
    def test_sequence_has_every_target_equally_and_no_immediate_repeat(self):
        for cond in ex.CONDITIONS:
            seq = ex.make_sequence(ex.TARGETS[cond], ex.REPEATS, random.Random(3))
            self.assertEqual(len(seq), 4 * ex.REPEATS)
            for t in ex.TARGETS[cond]:
                self.assertEqual(seq.count(t), ex.REPEATS)
            self.assertTrue(all(a != b for a, b in zip(seq, seq[1:])))

    def test_order_is_counterbalanced_by_participant_number(self):
        self.assertEqual(ex.condition_order("P01"), ("hands", "object"))
        self.assertEqual(ex.condition_order("P02"), ("object", "hands"))
        self.assertEqual(ex.condition_order("P02", "hands_first"), ("hands", "object"))
        self.assertEqual(set(ex.condition_order("alice")), {"hands", "object"})

    def test_every_target_has_a_prompt(self):
        for targets in ex.TARGETS.values():
            for t in targets:
                self.assertIn(t, ex.PROMPTS)


class TrialTests(unittest.TestCase):
    def gesture(self, name):
        return {"type": "gesture", "name": name}

    def action(self, name, **kw):
        return dict({"type": "action", "source": "object", "name": name, "accepted": True}, **kw)

    def test_hand_trial_success_wrong_and_ignored_messages(self):
        t = ex.Trial("hands", "fingers_2", 10.0)
        self.assertIsNone(t.feed(self.gesture("zone_left"), 10.2))           # not a hand sign
        self.assertIsNone(t.feed(self.action("obj_circle_cw"), 10.3))        # wrong modality
        self.assertEqual(t.feed(self.gesture("fingers_1"), 10.5), "wrong")
        self.assertEqual(t.feed(self.gesture("fingers_2"), 11.25), "success")
        self.assertTrue(t.success)
        self.assertEqual(t.wrong, 1)
        self.assertAlmostEqual(t.time_s, 1.25)
        self.assertIsNone(t.feed(self.gesture("fingers_3"), 12.0))           # after the end

    def test_object_circle_matches_either_direction(self):
        for name in ("obj_circle_cw", "obj_circle_ccw"):
            t = ex.Trial("object", "circle", 0.0)
            self.assertEqual(t.feed(self.action(name), 2.0), "success")

    def test_object_swipe_and_rejected_or_skeleton_actions(self):
        t = ex.Trial("object", "swipe_left", 0.0)
        self.assertIsNone(t.feed(self.action("obj_swipe_left", accepted=False), 1))
        self.assertIsNone(t.feed(self.action("jump", source="skeleton"), 1))
        self.assertEqual(t.feed(self.action("obj_swipe_right"), 1.5), "wrong")
        self.assertEqual(t.feed(self.action("obj_swipe_left"), 2.0), "success")

    def test_timeout_is_a_failure(self):
        t = ex.Trial("hands", "open_palm", 0.0)
        self.assertFalse(t.check_timeout(ex.TRIAL_TIMEOUT - 0.1))
        self.assertTrue(t.check_timeout(ex.TRIAL_TIMEOUT))
        self.assertFalse(t.success)
        self.assertEqual(t.time_s, ex.TRIAL_TIMEOUT)


class AnovaTests(unittest.TestCase):
    def test_matches_the_paired_t_test(self):
        from scipy import stats
        a = [1.1, 1.4, 0.9, 1.6, 1.2, 1.3]
        b = [1.9, 2.1, 1.5, 2.4, 1.8, 2.0]
        r = anova.rm_anova_two_levels(a, b)
        t = stats.ttest_rel(a, b)
        self.assertAlmostEqual(r["F"], t.statistic ** 2, places=6)
        self.assertAlmostEqual(r["p"], t.pvalue, places=8)
        self.assertEqual((r["df1"], r["df2"]), (1, 5))
        self.assertAlmostEqual(r["eta_p2"], r["F"] / (r["F"] + 5), places=6)

    def test_no_difference_gives_large_p(self):
        r = anova.rm_anova_two_levels([1, 2, 3, 4], [2, 1, 4, 3])
        self.assertAlmostEqual(r["F"], 0.0, places=9)
        self.assertGreater(r["p"], 0.9)

    def test_end_to_end_from_csv_ignores_practice_and_incomplete_participants(self):
        rows = []

        def add(pid, cond, phase, success, time_s, wrong=0):
            rows.append({"participant": pid, "order": "x", "condition": cond, "phase": phase, "trial": 1,
                         "target": "t", "success": success, "time_s": time_s, "wrong": wrong,
                         "timestamp": ""})
        for i, pid in enumerate(("P01", "P02", "P03", "P04")):
            for k in range(4):
                add(pid, "hands", "test", 1, 1.0 + 0.1 * i)
                add(pid, "object", "test", 1 if k else 0, 2.0 + 0.1 * i + 0.01 * k, 1 if k == 0 else 0)
            add(pid, "hands", "practice", 0, 10.0)               # must be ignored
        add("P05", "hands", "test", 1, 1.0)                      # only one condition -> excluded
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trials.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=ex.TRIAL_FIELDS)
                w.writeheader()
                w.writerows(rows)
            table = anova.per_participant(anova.load_rows(path))
            self.assertEqual(sorted(table), ["P01", "P02", "P03", "P04"])
            self.assertAlmostEqual(table["P01"]["hands"]["time"], 1.0)
            self.assertEqual(table["P01"]["object"]["success"], 75.0)
            text = anova.analyse(path)
            self.assertIn("F(1, 3)", text)
            self.assertIn("Time to a correct command", text)
            self.assertNotIn("P05,", text)

    def test_csv_writer_adds_header_once(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "trials.csv")
            row = {k: "" for k in ex.TRIAL_FIELDS}
            ex.append_rows(path, ex.TRIAL_FIELDS, [row])
            ex.append_rows(path, ex.TRIAL_FIELDS, [row])
            with open(path, encoding="utf-8") as f:
                self.assertEqual(len(f.readlines()), 3)


if __name__ == "__main__":
    unittest.main()
