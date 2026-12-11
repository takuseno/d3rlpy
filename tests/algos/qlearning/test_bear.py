from typing import Optional

import pytest
import torch

from d3rlpy.algos.qlearning.bear import BEARConfig
from d3rlpy.algos.qlearning.torch.bear_impl import BEARImpl, BEARModules
from d3rlpy.models import (
    MeanQFunctionFactory,
    QFunctionFactory,
    QRQFunctionFactory,
    VectorEncoderFactory,
)
from d3rlpy.models.torch import get_parameter
from d3rlpy.torch_utility import TorchMiniBatch
from d3rlpy.types import Shape

from ...models.torch.model_test import DummyEncoderFactory
from ...testing_utils import create_scaler_tuple
from .algo_test import algo_tester


@pytest.mark.parametrize(
    "observation_shape", [(100,), (4, 32, 32), ((100,), (200,))]
)
@pytest.mark.parametrize(
    "q_func_factory", [MeanQFunctionFactory(), QRQFunctionFactory()]
)
@pytest.mark.parametrize("scalers", [None, "min_max"])
def test_bear(
    observation_shape: Shape,
    q_func_factory: QFunctionFactory,
    scalers: Optional[str],
) -> None:
    observation_scaler, action_scaler, reward_scaler = create_scaler_tuple(
        scalers, observation_shape
    )
    config = BEARConfig(
        actor_encoder_factory=DummyEncoderFactory(),
        critic_encoder_factory=DummyEncoderFactory(),
        imitator_encoder_factory=DummyEncoderFactory(),
        q_func_factory=q_func_factory,
        observation_scaler=observation_scaler,
        action_scaler=action_scaler,
        reward_scaler=reward_scaler,
        warmup_steps=0,
    )
    bear = config.create()
    algo_tester(
        bear,  # type: ignore
        observation_shape,
        deterministic_best_action=False,
        test_policy_copy=False,
    )


def _bear(
    actor_learning_rate: float = 1e-4, alpha_learning_rate: float = 1e-3
) -> BEARConfig:
    factory = VectorEncoderFactory(hidden_units=[16, 16])
    return BEARConfig(
        actor_encoder_factory=factory,
        critic_encoder_factory=factory,
        imitator_encoder_factory=factory,
        actor_learning_rate=actor_learning_rate,
        alpha_learning_rate=alpha_learning_rate,
    )


def test_bear_alpha_learning_rate() -> None:
    bear = _bear(actor_learning_rate=1e-4, alpha_learning_rate=7e-3).create(
        device="cpu:0"
    )
    bear.create_impl((3,), 2)
    modules = bear.impl.modules if bear.impl else None
    assert isinstance(modules, BEARModules)
    assert modules.alpha_optim
    assert modules.alpha_optim.optim.param_groups[0]["lr"] == 7e-3


def test_bear_alpha_update_leaves_actor_gradient() -> None:
    # Updating alpha inside the actor loss must not put a gradient on the
    # actor: it used to deposit the negative MMD gradient there, which the
    # actor's own backward then canceled.
    bear = _bear().create(device="cpu:0")
    bear.create_impl((3,), 2)
    impl = bear.impl
    assert isinstance(impl, BEARImpl)
    modules = impl.modules
    assert isinstance(modules, BEARModules)
    observations = torch.rand(8, 3)
    batch = TorchMiniBatch(
        observations=observations,
        actions=torch.rand(8, 2) * 2 - 1,
        rewards=torch.rand(8, 1),
        next_observations=torch.rand(8, 3),
        next_actions=torch.rand(8, 2) * 2 - 1,
        returns_to_go=torch.rand(8, 1),
        terminals=torch.zeros(8, 1),
        intervals=torch.ones(8, 1),
        device="cpu:0",
    )
    modules.actor_optim.zero_grad()
    loss = impl.compute_actor_loss(batch, modules.policy(observations))
    for parameter in modules.policy.parameters():
        assert parameter.grad is None or torch.all(parameter.grad == 0)
    assert get_parameter(modules.log_alpha).grad is not None
    loss.actor_loss.backward()
    assert any(
        parameter.grad is not None and torch.any(parameter.grad != 0)
        for parameter in modules.policy.parameters()
    )
