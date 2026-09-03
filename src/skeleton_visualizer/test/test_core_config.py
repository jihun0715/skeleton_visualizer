"""Unit tests for strict graph and runtime configuration validation."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import tempfile
import unittest

from skeleton_visualizer.models import (
    InputPositionUnit,
    RuntimeMode,
    StaticTransformProvider,
)
from skeleton_visualizer.validation import (
    ConfigError,
    parse_graph_config,
    parse_runtime_config,
)


SOURCE = Path('/tmp/test_config.yaml')


def graph_data(unit: str = 'millimeter') -> dict:
    return {
        'schema_version': 1,
        'profile_name': 'body0_dynamic',
        'input_position_unit': unit,
        'frames': {
            'target_frame': 'world',
            'input_frame_override': '',
            'use_tf_transform': True,
            'transform_timeout_sec': 0.0,
        },
        'render': {
            'publish_rate_hz': 30.0,
            'stale_timeout_sec': 0.5,
            'max_endpoint_skew_sec': 0.02,
            'zero_stamp_policy': 'receive_time_with_warning',
            'show_nodes': True,
            'show_bones': True,
            'show_labels': True,
            'show_axes': False,
            'node_diameter_m': 0.04,
            'bone_width_m': 0.015,
            'marker_lifetime_sec': 0.1,
        },
        'qos': {
            'reliability': 'best_effort',
            'durability': 'volatile',
            'history': 'keep_last',
            'depth': 10,
        },
        'sources': [
            {
                'id': 'pelvis',
                'topic': '/Body0_dynamic_Pelvis/pose',
                'label': 'Pelvis',
                'role': 'segment',
                'enabled': True,
            },
            {
                'id': 'head_neck',
                'topic': '/Body0_dynamic_Head/Neck/pose',
                'label': 'Head/Neck',
                'role': 'joint',
                'enabled': True,
            },
        ],
        'edges': [['pelvis', 'head_neck']],
    }


def static_launcher_data() -> dict:
    return {
        'provider': 'launcher',
        'parent_frame': 'world',
        'child_frame': 'mocap_origin',
        'translation_m': [0.0, 0.0, 0.0],
        'rotation_rpy_rad': [0.0, 0.0, 0.0],
    }


def live_runtime_data() -> dict:
    return {
        'schema_version': 1,
        'mode': 'live',
        'use_sim_time': False,
        'static_transform': static_launcher_data(),
    }


class GraphConfigTest(unittest.TestCase):
    def test_units_expose_exact_meter_scales(self) -> None:
        expected = {
            'millimeter': 0.001,
            'centimeter': 0.01,
            'meter': 1.0,
        }
        for unit, scale in expected.items():
            with self.subTest(unit=unit):
                config = parse_graph_config(graph_data(unit), SOURCE)
                self.assertEqual(config.input_position_unit, InputPositionUnit(unit))
                self.assertEqual(config.position_scale, scale)

    def test_slash_in_topic_is_preserved_as_full_topic(self) -> None:
        config = parse_graph_config(graph_data(), SOURCE)
        self.assertEqual(config.sources[1].topic, '/Body0_dynamic_Head/Neck/pose')

    def test_config_models_are_immutable(self) -> None:
        config = parse_graph_config(graph_data(), SOURCE)
        with self.assertRaises(FrozenInstanceError):
            config.profile_name = 'changed'  # type: ignore[misc]

    def test_unknown_key_reports_source_and_exact_key(self) -> None:
        data = graph_data()
        data['render']['node_diamter_m'] = data['render'].pop('node_diameter_m')
        with self.assertRaises(ConfigError) as caught:
            parse_graph_config(data, SOURCE)
        self.assertEqual(caught.exception.source, SOURCE)
        self.assertEqual(caught.exception.key, '$.render.node_diameter_m')
        self.assertIn('required key is missing', str(caught.exception))

    def test_reversed_duplicate_edge_is_rejected(self) -> None:
        data = graph_data()
        data['edges'].append(['head_neck', 'pelvis'])
        with self.assertRaises(ConfigError) as caught:
            parse_graph_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.edges[1]')
        self.assertIn('duplicate edge', str(caught.exception))

    def test_edge_to_disabled_source_is_rejected(self) -> None:
        data = graph_data()
        data['sources'][1]['enabled'] = False
        with self.assertRaises(ConfigError) as caught:
            parse_graph_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.edges[0][1]')
        self.assertIn('disabled source', str(caught.exception))

    def test_boolean_does_not_pass_as_number(self) -> None:
        data = graph_data()
        data['render']['publish_rate_hz'] = True
        with self.assertRaises(ConfigError) as caught:
            parse_graph_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.render.publish_rate_hz')

    def test_unsafe_render_rate_is_rejected(self) -> None:
        data = graph_data()
        data['render']['publish_rate_hz'] = 1_000_000.0
        with self.assertRaises(ConfigError) as caught:
            parse_graph_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.render.publish_rate_hz')
        self.assertIn('at most', str(caught.exception))

    def test_blocking_tf_timeout_is_rejected(self) -> None:
        data = graph_data()
        data['frames']['transform_timeout_sec'] = 0.01
        with self.assertRaises(ConfigError) as caught:
            parse_graph_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.frames.transform_timeout_sec')
        self.assertIn('non-blocking', str(caught.exception))


class RuntimeConfigTest(unittest.TestCase):
    def test_live_launcher_configuration(self) -> None:
        config = parse_runtime_config(live_runtime_data(), SOURCE)
        self.assertEqual(config.mode, RuntimeMode.LIVE)
        self.assertFalse(config.use_sim_time)
        self.assertIsNone(config.bag)
        self.assertEqual(
            config.static_transform.provider, StaticTransformProvider.LAUNCHER
        )

    def test_mode_and_use_sim_time_must_match(self) -> None:
        data = live_runtime_data()
        data['use_sim_time'] = True
        with self.assertRaises(ConfigError) as caught:
            parse_runtime_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.use_sim_time')

    def test_none_provider_needs_no_transform_fields(self) -> None:
        data = live_runtime_data()
        data['static_transform'] = {'provider': 'none'}
        config = parse_runtime_config(data, SOURCE)
        self.assertEqual(config.static_transform.provider, StaticTransformProvider.NONE)
        self.assertIsNone(config.static_transform.parent_frame)

    def test_external_provider_requires_edge_but_not_numeric_transform(self) -> None:
        data = live_runtime_data()
        data['static_transform'] = {
            'provider': 'external',
            'parent_frame': 'world',
            'child_frame': 'mocap_origin',
        }
        config = parse_runtime_config(data, SOURCE)
        self.assertEqual(
            config.static_transform.provider, StaticTransformProvider.EXTERNAL
        )
        self.assertIsNone(config.static_transform.translation_m)

    def test_launcher_requires_translation(self) -> None:
        data = live_runtime_data()
        del data['static_transform']['translation_m']
        with self.assertRaises(ConfigError) as caught:
            parse_runtime_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.static_transform.translation_m')

    def test_bag_external_playback_allows_empty_path(self) -> None:
        data = {
            'schema_version': 1,
            'mode': 'bag',
            'use_sim_time': True,
            'bag': {'play_from_launch': False, 'path': ''},
            'static_transform': {'provider': 'none'},
        }
        config = parse_runtime_config(data, SOURCE)
        self.assertIsNone(config.bag.path)  # type: ignore[union-attr]

    def test_managed_bag_resolves_relative_existing_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'recording').mkdir()
            data = {
                'schema_version': 1,
                'mode': 'bag',
                'use_sim_time': True,
                'bag': {'play_from_launch': True, 'path': 'recording'},
                'static_transform': {'provider': 'none'},
            }
            config = parse_runtime_config(data, root / 'runtime.yaml')
            self.assertEqual(  # type: ignore[union-attr]
                config.bag.path, (root / 'recording').resolve()
            )

    def test_missing_managed_bag_has_clear_key(self) -> None:
        data = {
            'schema_version': 1,
            'mode': 'bag',
            'use_sim_time': True,
            'bag': {'play_from_launch': True, 'path': '/definitely/not/a/bag'},
            'static_transform': {'provider': 'none'},
        }
        with self.assertRaises(ConfigError) as caught:
            parse_runtime_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.bag.path')


if __name__ == '__main__':
    unittest.main()
