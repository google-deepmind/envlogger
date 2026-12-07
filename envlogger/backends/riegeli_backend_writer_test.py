# coding=utf-8
# Copyright 2026 DeepMind Technologies Limited..
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for riegeli_backend_writer.

Note: A lot of the test coverage for riegeli_backend_writer is provided by tests
in environment_logger_test.
"""

import operator
import os
from typing import Any, Optional
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import dm_env
from envlogger import step_data
from envlogger.backends import riegeli_backend_reader
from envlogger.backends import riegeli_backend_writer
from envlogger.backends import schedulers
from envlogger.testing import catch_env
import numpy as np


class RiegeliBackendTest(parameterized.TestCase):

  def _collect_episode_data(
      self,
      env: Optional[dm_env.Environment] = None,
      num_episodes: int = 2,
      metadata: Optional[Any] = None,
      scheduler: Optional[schedulers.Scheduler] = None,
      max_episodes_per_file: int = 1,
      writer_options: str = 'transpose,brotli:6,chunk_size:1M',
  ) -> tuple[list[step_data.StepData], str]:

    if env is None:
      logging.info('Creating Catch environment...')
      env = catch_env.Catch()
      logging.info('Done creating Catch environment.')
    temp_dir = self.create_tempdir()
    data_directory = temp_dir.full_path

    backend = riegeli_backend_writer.RiegeliBackendWriter(
        data_directory=data_directory,
        max_episodes_per_file=max_episodes_per_file,
        metadata=metadata,
        scheduler=scheduler,
        writer_options=writer_options)

    logging.info('Training a random agent for %r episodes...', num_episodes)
    num_actions = 3
    episodes_data = []
    for _ in range(num_episodes):
      timestep = env.reset()
      data = step_data.StepData(timestep, None, None)
      episodes_data.append(data)
      backend.record_step(data, is_new_episode=True)

      while not timestep.last():
        action = np.random.choice(num_actions)
        timestep = env.step(action)
        data = step_data.StepData(timestep, action, None)
        episodes_data.append(data)
        backend.record_step(data, is_new_episode=False)
    logging.info('Done training a random agent for %r episodes.', num_episodes)
    env.close()
    backend.close()
    return episodes_data, data_directory

  def _validate_steps(self,
                      actual_steps,
                      expected_steps,
                      num_episodes,
                      num_steps_per_episode=10):
    num_steps = num_episodes * num_steps_per_episode
    self.assertLen(actual_steps, num_steps)
    self.assertLen(expected_steps, num_steps)
    for actual_step, expected_step in zip(actual_steps, expected_steps):
      np.testing.assert_equal(actual_step, expected_step)

  def test_step_roundtrip(self):
    """Test logging without having an environment."""

    num_episodes = 3
    expected_steps, data_directory = self._collect_episode_data(
        num_episodes=num_episodes)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      actual_steps = list(data_reader.steps)
      self._validate_steps(actual_steps, expected_steps, num_episodes)

  def test_episodes_round_trip(self):
    num_episodes = 3
    num_steps_per_episode = 10
    expected_steps, data_directory = self._collect_episode_data(
        num_episodes=num_episodes)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      for episode_index, episode in enumerate(data_reader.episodes):
        episode_actual_steps = list(episode)
        episode_expected_steps = expected_steps[episode_index *
                                                num_steps_per_episode:
                                                (episode_index + 1) *
                                                num_steps_per_episode]
        self._validate_steps(
            episode_actual_steps, episode_expected_steps, num_episodes=1)

  def test_scheduler(self):
    num_episodes = 2
    step_interval = 2
    scheduler = schedulers.NStepScheduler(step_interval=step_interval)
    expected_steps, data_directory = self._collect_episode_data(
        num_episodes=num_episodes, scheduler=scheduler)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      expected_steps = [
          step for i, step in enumerate(expected_steps)
          if i % step_interval == 0
      ]
      actual_steps = list(data_reader.steps)
      self._validate_steps(
          actual_steps,
          expected_steps,
          num_episodes,
          num_steps_per_episode=10 / step_interval)

  def test_step_negative_indices(self):
    """Ensures that negative step indices are handled correctly."""
    _, data_directory = self._collect_episode_data(
        num_episodes=6, max_episodes_per_file=3)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      np.testing.assert_equal(data_reader.steps[-1],
                              data_reader.steps[len(data_reader.steps) - 1])
      np.testing.assert_equal(data_reader.steps[-len(data_reader.steps)],
                              data_reader.steps[0])

  def test_step_out_of_bounds_indices(self):
    """Ensures that out of bounds step indices are handled correctly."""
    _, data_directory = self._collect_episode_data(
        num_episodes=6, max_episodes_per_file=3)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      self.assertRaises(IndexError, operator.getitem, data_reader.steps,
                        len(data_reader.steps))
      self.assertRaises(IndexError, operator.getitem, data_reader.steps,
                        -len(data_reader.steps) - 1)

  def test_episode_negative_indices(self):
    """Ensures that negative episode indices are handled correctly."""
    _, data_directory = self._collect_episode_data(
        num_episodes=6, max_episodes_per_file=3)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      np.testing.assert_equal(
          data_reader.episodes[-1][:],
          data_reader.episodes[len(data_reader.episodes) - 1][:])
      np.testing.assert_equal(
          data_reader.episodes[-len(data_reader.episodes)][:],
          data_reader.episodes[0][:])

  def test_episode_out_of_bounds_indices(self):
    """Ensures that out of bounds episode indices are handled correctly."""
    _, data_directory = self._collect_episode_data(
        num_episodes=6, max_episodes_per_file=3)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      self.assertRaises(IndexError, operator.getitem, data_reader.episodes,
                        len(data_reader.episodes))
      self.assertRaises(IndexError, operator.getitem, data_reader.episodes,
                        -len(data_reader.episodes) - 1)

  def test_episode_step_negative_indices(self):
    """Ensures that negative episode step indices are handled correctly."""
    _, data_directory = self._collect_episode_data(
        num_episodes=6, max_episodes_per_file=3)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      for episode in data_reader.episodes:
        np.testing.assert_equal(episode[-1], episode[len(episode) - 1])
        np.testing.assert_equal(episode[-len(episode)], episode[0])

  def test_episode_step_out_of_bounds_indices(self):
    """Ensures that out of bounds episode step indices are handled correctly."""
    _, data_directory = self._collect_episode_data(
        num_episodes=6, max_episodes_per_file=3)
    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory) as data_reader:
      for episode in data_reader.episodes:
        self.assertRaises(IndexError, operator.getitem, episode, len(episode))
        self.assertRaises(IndexError, operator.getitem, episode,
                          -len(episode) - 1)


  def test_default_scheduler_is_time_based(self):
    writer = riegeli_backend_writer.RiegeliBackendWriter(
        data_directory=self.create_tempdir().full_path
    )
    scheduler = writer._flush_scheduler
    self.assertIsInstance(scheduler, schedulers.TimeScheduler)
    self.assertEqual(scheduler._interval_seconds, 600.0)

  def test_flush_scheduler_is_called(self):
    mock_flush_scheduler = mock.create_autospec(
        schedulers.TimeScheduler, instance=True, return_value=True
    )

    writer = riegeli_backend_writer.RiegeliBackendWriter(
        data_directory=self.create_tempdir().full_path,
        flush_scheduler=mock_flush_scheduler,
    )

    step = step_data.StepData(dm_env.restart(observation=None), action=None)
    writer.record_step(step, is_new_episode=True)

    mock_flush_scheduler.assert_called_once_with(step)

  def test_non_existent_data_directory_raises_runtime_error(self):
    missing_dir = os.path.join(self.create_tempdir().full_path, 'missing')
    with self.assertRaisesRegex(RuntimeError, r'NOT_FOUND.*metadata\.riegeli'):
      riegeli_backend_writer.RiegeliBackendWriter(data_directory=missing_dir)

  def test_reader_non_existent_data_directory_raises_runtime_error(self):
    missing_dir = os.path.join(self.create_tempdir().full_path, 'missing')
    with self.assertRaisesRegex(RuntimeError, r'NOT_FOUND.*metadata\.riegeli'):
      riegeli_backend_reader.RiegeliBackendReader(data_directory=missing_dir)

  def test_reader_ignores_empty_steps_error(self):
    data_directory = self.create_tempdir().full_path
    # Keep writer open without flushing so step_offsets.riegeli stays empty.
    writer = riegeli_backend_writer.RiegeliBackendWriter(
        data_directory=data_directory,
        metadata={'tag': 'empty'},
        flush_scheduler=lambda _: False,
    )
    writer.record_step(
        step_data.StepData(dm_env.restart(observation=None), action=None),
        is_new_episode=True,
    )

    with self.assertLogs(level='ERROR') as log_context:
      with riegeli_backend_reader.RiegeliBackendReader(
          data_directory=data_directory
      ) as data_reader:
        self.assertEmpty(data_reader.steps)
        self.assertEqual(data_reader.metadata(), {'tag': 'empty'})
    self.assertIn(
        'Ignoring error due to empty step offset file.',
        '\n'.join(log_context.output),
    )
    writer.close()

  def test_reader_float32_step_metadata_and_copy(self):
    data_directory = self.create_tempdir().full_path
    writer = riegeli_backend_writer.RiegeliBackendWriter(
        data_directory=data_directory,
        metadata={'tag': 'float32'},
    )
    obs = np.array([1.5, -2.25], dtype=np.float32)
    step = step_data.StepData(
        dm_env.restart(observation=obs),
        action=np.int32(1),
        custom_data={'score': np.float32(0.75)},
    )
    writer.record_step(step, is_new_episode=True)
    writer.close()

    with riegeli_backend_reader.RiegeliBackendReader(
        data_directory=data_directory
    ) as data_reader:
      self.assertEqual(data_reader.metadata(), {'tag': 'float32'})
      np.testing.assert_equal(data_reader.steps[0], step)
      with data_reader.copy() as cloned_reader:
        self.assertEqual(cloned_reader.metadata(), {'tag': 'float32'})
        np.testing.assert_equal(cloned_reader.steps[0], step)


if __name__ == '__main__':
  absltest.main()
