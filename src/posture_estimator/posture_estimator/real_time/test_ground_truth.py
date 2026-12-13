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
