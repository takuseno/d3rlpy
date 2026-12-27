from typing import Sequence

import numpy as np
import pytest

from d3rlpy.dataset import (
    BasicWriterPreprocess,
    EpisodeBase,
    ExperienceWriter,
    InfiniteBuffer,
    LastFrameWriterPreprocess,
)
from d3rlpy.types import Shape

from ..testing_utils import create_episode, create_observation


@pytest.mark.parametrize("observation_shape", [(4,)])
@pytest.mark.parametrize("action_size", [2])
def test_basic_writer_preprocess(
    observation_shape: Sequence[int], action_size: int
) -> None:
    observation = create_observation(observation_shape)
    action = np.random.random(action_size)
    reward = np.random.random(1)

    preprocessor = BasicWriterPreprocess()

    processed_observation = preprocessor.process_observation(observation)
    processed_action = preprocessor.process_action(action)
    processed_reward = preprocessor.process_reward(reward)

    assert np.all(processed_observation == observation)
    assert np.all(processed_action == action)
    assert processed_reward == reward


@pytest.mark.parametrize(
    "observation_shape",
    [
        (
            2,
            4,
        ),
        (4, 84, 84),
        ((2, 4), (4, 84, 84)),
    ],
)
def test_last_frame_writer_process(observation_shape: Shape) -> None:
    observation = create_observation(observation_shape)

    preprocessor = LastFrameWriterPreprocess()

    processed_observation = preprocessor.process_observation(observation)

    if isinstance(observation, (list, tuple)):
        for obs, processed_obs in zip(observation, processed_observation):
            assert np.all(obs[-1] == processed_obs[0])
    else:
        assert np.all(observation[-1] == processed_observation[0])


@pytest.mark.parametrize("observation_shape", [(4,), ((4,), (8,))])
@pytest.mark.parametrize("action_size", [2])
@pytest.mark.parametrize("length", [100])
@pytest.mark.parametrize("terminated", [True, False])
@pytest.mark.parametrize("write_at_termination", [True, False])
def test_episode_writer(
    observation_shape: Shape,
    action_size: int,
    length: int,
    terminated: bool,
    write_at_termination: bool,
) -> None:
    episode: EpisodeBase = create_episode(
        observation_shape, action_size, length
    )
    buffer = InfiniteBuffer()
    writer = ExperienceWriter(
        buffer,
        BasicWriterPreprocess(),
        observation_signature=episode.observation_signature,
        action_signature=episode.action_signature,
        reward_signature=episode.reward_signature,
        write_at_termination=write_at_termination,
    )

    for i in range(length):
        writer.write(
            observation=create_observation(observation_shape),
            action=np.random.random(action_size),
            reward=np.random.random(),
        )
        if write_at_termination:
            assert buffer.transition_count == 0
        elif i == 0:
            assert buffer.transition_count == 0
        else:
            assert buffer.transition_count == i
    writer.clip_episode(terminated)

    if terminated:
        assert buffer.transition_count == length
    else:
        assert buffer.transition_count == length - 1
    episode = buffer.episodes[0]
    if isinstance(observation_shape[0], tuple):
        assert tuple(episode.observation_signature.shape) == observation_shape
    else:
        assert (
            tuple(episode.observation_signature.shape[0]) == observation_shape
        )


@pytest.mark.parametrize("write_at_termination", [True, False])
def test_clip_single_step_episodes(write_at_termination: bool) -> None:
    episode = create_episode((1,), 1, 1)
    buffer = InfiniteBuffer()
    writer = ExperienceWriter(
        buffer,
        BasicWriterPreprocess(),
        observation_signature=episode.observation_signature,
        action_signature=episode.action_signature,
        reward_signature=episode.reward_signature,
        write_at_termination=write_at_termination,
    )

    # A truncated step has no successor to bootstrap from.
    writer.write(np.array([1.0]), 0, 1.0)
    writer.clip_episode(terminated=False)
    assert buffer.transition_count == 0

    writer.write(np.array([2.0]), 0, 2.0)
    writer.clip_episode(terminated=True)
    assert buffer.transition_count == 1
    stored, index = buffer[0]
    assert index == 0
    assert stored.terminated
    np.testing.assert_array_equal(stored.rewards, [[2.0]])

    # Clipping again without a write must not add an empty episode.
    writer.clip_episode(terminated=True)
    assert buffer.transition_count == 1
