"""Tests for strict IMU profile and runtime configuration."""

from dataclasses import FrozenInstanceError
import importlib.util
from pathlib import Path
import tempfile
import unittest

from imu_visualizer.config_loader import load_profile_config
from imu_visualizer.models import RuntimeMode
from imu_visualizer.validation import (
    ConfigError,
    parse_profile_config,
    parse_runtime_config,
)


SOURCE = Path('/tmp/imu_visualizer_test.yaml')
HAS_YAML = importlib.util.find_spec('yaml') is not None


def valid_profile():
    """Return a fresh valid profile mapping."""
    return {
        'schema_version': 1,
        'profile_name': 'selected_imus',
        'imu_indices': [0, 4, 8],
        'topic_prefix': '/ebimu/imu_{index}',
        'plots': {
            'orientation': True,
            'angular_velocity': True,
            'linear_acceleration': True,
            'magnetic_field': True,
            'battery_voltage': True,
        },
    }


class ProfileValidationTest(unittest.TestCase):
    def test_valid_profile_is_immutable_and_preserves_index_order(self) -> None:
        profile = parse_profile_config(valid_profile(), SOURCE)
        self.assertEqual(profile.imu_indices, (0, 4, 8))
        self.assertEqual(profile.topic_base(4), '/ebimu/imu_4')
        self.assertEqual(profile.render.refresh_interval_ms, 100)
        self.assertEqual(profile.render.history_seconds, 30.0)
        self.assertEqual(profile.render.downsampling_factor, 4)
        with self.assertRaises(FrozenInstanceError):
            profile.profile_name = 'changed'

    def test_render_settings_can_be_configured(self) -> None:
        data = valid_profile()
        data['render'] = {
            'refresh_interval_ms': 250,
            'history_seconds': 15.5,
            'downsampling_factor': 8,
        }

        profile = parse_profile_config(data, SOURCE)

        self.assertEqual(profile.render.refresh_interval_ms, 250)
        self.assertEqual(profile.render.history_seconds, 15.5)
        self.assertEqual(profile.render.downsampling_factor, 8)

    def test_render_settings_are_strict_and_bounded(self) -> None:
        cases = (
            ('refresh_interval_ms', True, '$.render.refresh_interval_ms'),
            ('refresh_interval_ms', 15, '$.render.refresh_interval_ms'),
            ('history_seconds', True, '$.render.history_seconds'),
            ('history_seconds', 0.0, '$.render.history_seconds'),
            ('history_seconds', float('inf'), '$.render.history_seconds'),
            ('downsampling_factor', True, '$.render.downsampling_factor'),
            ('downsampling_factor', 0, '$.render.downsampling_factor'),
            ('downsampling_factor', 10001, '$.render.downsampling_factor'),
        )
        for key, value, expected_key in cases:
            with self.subTest(key=key, value=value):
                data = valid_profile()
                data['render'] = {key: value}
                with self.assertRaises(ConfigError) as caught:
                    parse_profile_config(data, SOURCE)
                self.assertEqual(caught.exception.key, expected_key)

    def test_render_rejects_unknown_keys(self) -> None:
        for key in ('refresh_intervl_ms', 'hidden_refresh_interval_ms'):
            with self.subTest(key=key):
                data = valid_profile()
                data['render'] = {key: 100}

                with self.assertRaises(ConfigError) as caught:
                    parse_profile_config(data, SOURCE)

                self.assertEqual(caught.exception.key, f'$.render.{key}')

    def test_schema_version_is_exact_integer_one(self) -> None:
        for invalid in (True, 0, 2):
            with self.subTest(invalid=invalid):
                data = valid_profile()
                data['schema_version'] = invalid
                with self.assertRaises(ConfigError) as caught:
                    parse_profile_config(data, SOURCE)
                self.assertEqual(caught.exception.key, '$.schema_version')

    def test_indices_must_be_nonempty_unique_real_integers_in_range(self) -> None:
        cases = (
            ([], '$.imu_indices'),
            ([0, 0], '$.imu_indices[1]'),
            ([True], '$.imu_indices[0]'),
            ([1.0], '$.imu_indices[0]'),
            ([-1], '$.imu_indices[0]'),
            ([9], '$.imu_indices[0]'),
        )
        for indices, expected_key in cases:
            with self.subTest(indices=indices):
                data = valid_profile()
                data['imu_indices'] = indices
                with self.assertRaises(ConfigError) as caught:
                    parse_profile_config(data, SOURCE)
                self.assertEqual(caught.exception.key, expected_key)

    def test_topic_prefix_must_be_absolute_with_one_literal_placeholder(self) -> None:
        invalid_prefixes = (
            'ebimu/imu_{index}',
            '/ebimu/imu_0',
            '/ebimu/{index}/imu_{index}',
            '/ebimu/imu_{index}/',
            '/ebimu/imu_{index}-{other}',
        )
        for prefix in invalid_prefixes:
            with self.subTest(prefix=prefix):
                data = valid_profile()
                data['topic_prefix'] = prefix
                with self.assertRaises(ConfigError) as caught:
                    parse_profile_config(data, SOURCE)
                self.assertEqual(caught.exception.key, '$.topic_prefix')

    def test_plots_require_exact_known_boolean_keys(self) -> None:
        data = valid_profile()
        del data['plots']['orientation']
        with self.assertRaises(ConfigError) as missing:
            parse_profile_config(data, SOURCE)
        self.assertEqual(missing.exception.key, '$.plots.orientation')

        data = valid_profile()
        data['plots']['typo'] = True
        with self.assertRaises(ConfigError) as unknown:
            parse_profile_config(data, SOURCE)
        self.assertEqual(unknown.exception.key, '$.plots.typo')

        data = valid_profile()
        data['plots']['orientation'] = 1
        with self.assertRaises(ConfigError) as non_boolean:
            parse_profile_config(data, SOURCE)
        self.assertEqual(non_boolean.exception.key, '$.plots.orientation')

    def test_at_least_one_plot_must_be_enabled(self) -> None:
        data = valid_profile()
        data['plots'] = {key: False for key in data['plots']}
        with self.assertRaises(ConfigError) as caught:
            parse_profile_config(data, SOURCE)
        self.assertEqual(caught.exception.key, '$.plots')


class RuntimeValidationTest(unittest.TestCase):
    def test_live_runtime(self) -> None:
        runtime = parse_runtime_config(
            {
                'schema_version': 1,
                'mode': 'live',
                'use_sim_time': False,
                'topic_wait_timeout_sec': 10.0,
            },
            SOURCE,
        )
        self.assertIs(runtime.mode, RuntimeMode.LIVE)
        self.assertIsNone(runtime.bag)

    def test_external_bag_runtime_defaults(self) -> None:
        runtime = parse_runtime_config(
            {
                'schema_version': 1,
                'mode': 'bag',
                'use_sim_time': True,
                'topic_wait_timeout_sec': 15,
                'bag': {'play_from_launch': False},
            },
            SOURCE,
        )
        self.assertIs(runtime.mode, RuntimeMode.BAG)
        self.assertEqual(runtime.bag.rate, 1.0)
        self.assertEqual(runtime.bag.delay_sec, 5.0)

    def test_runtime_mode_enforces_clock_and_bag_contract(self) -> None:
        cases = (
            (
                {
                    'schema_version': 1,
                    'mode': 'live',
                    'use_sim_time': True,
                    'topic_wait_timeout_sec': 10,
                },
                '$.use_sim_time',
            ),
            (
                {
                    'schema_version': 1,
                    'mode': 'bag',
                    'use_sim_time': True,
                    'topic_wait_timeout_sec': 10,
                },
                '$.bag',
            ),
        )
        for document, expected_key in cases:
            with self.subTest(document=document):
                with self.assertRaises(ConfigError) as caught:
                    parse_runtime_config(document, SOURCE)
                self.assertEqual(caught.exception.key, expected_key)


@unittest.skipUnless(HAS_YAML, 'PyYAML is not installed on this host')
class ProfileLoaderTest(unittest.TestCase):
    def test_default_profile_loads_all_nine_imus(self) -> None:
        path = (
            Path(__file__).parents[1]
            / 'config'
            / 'profiles'
            / 'all_imus.yaml'
        )
        profile = load_profile_config(path)
        self.assertEqual(profile.imu_indices, tuple(range(9)))
        self.assertEqual(profile.render.refresh_interval_ms, 100)
        self.assertEqual(profile.render.history_seconds, 30.0)
        self.assertEqual(profile.render.downsampling_factor, 4)

    def test_invalid_yaml_reports_root_and_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'broken.yaml'
            path.write_text('plots: [unterminated\n', encoding='utf-8')
            with self.assertRaises(ConfigError) as caught:
                load_profile_config(path)
            self.assertEqual(caught.exception.key, '$')
            self.assertIn('line', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
