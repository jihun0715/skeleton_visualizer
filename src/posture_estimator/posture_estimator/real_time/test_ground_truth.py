"""GT may be absent, stale or partial, and raw mocap uses world coordinates."""

import unittest

import numpy as np

from ..skeleton import skeleton_edges
from .ground_truth import find_gt_topics, GroundTruth


NAMES = ["Pelvis", "Trunk", "HeadNeck", "LThigh", "RThigh", "LFoot"]


class GroundTruthTests(unittest.TestCase):
    def test_group_discovery_handles_aliases_namespaces_and_missing_gt(self):
        graph = [(f"/vrpn_mocap/Body1_dynamic_{label}/pose", ["geometry_msgs/msg/PoseStamped"])
                 for label in ("Pelvis", "Trunk", "Head_Neck", "L_Thigh", "R_Thigh")]
        graph += [(topic.replace("Body1_dynamic", "Body0_static"), types) for topic, types in graph]
        graph += [("/Body0_dynamic_LFoot/pose", ["geometry_msgs/msg/PoseStamped"])]
        group, topics = find_gt_topics(graph, NAMES, None)
        self.assertEqual(group, "/vrpn_mocap/Body1_dynamic")
        self.assertEqual(topics["HeadNeck"], group + "_Head_Neck/pose")
        self.assertNotIn("LFoot", topics)
        self.assertEqual(find_gt_topics(graph, NAMES, "/vrpn_mocap/Body0_static")[0], "/vrpn_mocap/Body0_static")
        self.assertEqual(find_gt_topics(graph, NAMES, "/Body0_dynamic"), (None, {}))
        self.assertEqual(find_gt_topics([], NAMES, None), (None, {}))

    def test_gt_alignment_and_stale_or_unavailable_edges(self):
        gt = GroundTruth(NAMES, tolerance_ns=10, scale=.001)
        # Rotated 90 degrees, translated, millimeter mocap.
        for name, point in [("Pelvis", (100,200,900)), ("Trunk", (100,300,1300)),
                            ("LThigh", (0,200,850)), ("RThigh", (200,200,850))]:
            gt.append(name, 100, "world", point)
        gt.append("LFoot", 100, "other", (0,0,0))
        gt.append("HeadNeck", 60, "world", (100,200,1500))
        self.assertIsNone(gt.match(130))
        names, points = gt.match(104)
        self.assertEqual(names, ["Pelvis", "Trunk", "LThigh", "RThigh"])
        np.testing.assert_allclose(points, [[0,0,0], [.1,0,.4], [0,.1,-.05], [0,-.1,-.05]], atol=1e-8)
        self.assertEqual(skeleton_edges(names), [(0,1), (0,2), (0,3)])
        # A late segment completes an edge on the same frame.
        gt.append("HeadNeck", 104, "world", (100,200,1500))
        self.assertIn((1,2), skeleton_edges(gt.match(104)[0]))
        gt.append("Pelvis", 104, "world", (np.nan,0,0))
        self.assertIsNone(gt.match(104))
        gt.clear()
        self.assertIsNone(gt.match(100))

    def test_trunk_translation_is_visible_in_a_moving_pelvis_frame(self):
        # The whole body moves along world +Y (display +X) and up; relative pose is constant.
        gt = GroundTruth(NAMES, tolerance_ns=5_000_000, scale=.001, max_gap_ns=40_000_000)
        start = 1_700_000_000_000_000_000
        for ms in (0, 20, 50):
            stamp = start + ms * 1_000_000
            for name, point in [("Pelvis", (200, 2*ms, 900+ms)), ("Trunk", (200, 2*ms, 1300+ms)),
                                ("LThigh", (100, 2*ms, 850+ms)), ("RThigh", (300, 2*ms, 850+ms))]:
                gt.append(name, stamp, "world", point)
            match = gt.match_frame(stamp)
            ti = match.names.index("Trunk")
            self.assertAlmostEqual(match.positions[ti, 2], .4)
            self.assertAlmostEqual(match.trunk_height_m, (1300+ms)*.001)
            if ms == 0:
                self.assertIsNone(match.trunk_velocity)
            else:
                np.testing.assert_allclose(match.trunk_velocity, [2., 0., 1.], atol=1e-10)
        # Same frame redrawn after the next mocap message: unequal-spacing central difference.
        match = gt.match_frame(start + 20_000_000)
        np.testing.assert_allclose(match.trunk_velocity, [2., 0., 1.], atol=1e-10)
        self.assertAlmostEqual(match.positions[1, 2] - match.trunk_height_m, -.92)

    def test_trunk_height_survives_gap_or_change_of_reference_frame(self):
        gt = GroundTruth(NAMES, tolerance_ns=0, scale=1., max_gap_ns=50_000_000)
        gt.append("Trunk", 60_000_000, "world", (0, 0, 1.))
        gt.append("Trunk", 140_000_000, "other", (0, 0, 2.))
        for name, xyz in [("Pelvis", (0, 0, 1.)), ("LThigh", (0, .1, .9)), ("RThigh", (0, -.1, .9)),
                          ("Trunk", (0, 0, 1.3))]:
            gt.append(name, 150_000_000, "world", xyz)
        match = gt.match_frame(150_000_000)
        self.assertIsNone(match.trunk_velocity)
        self.assertEqual(match.trunk_height_m, 1.3)
