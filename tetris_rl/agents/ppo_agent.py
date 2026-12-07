"""
Masked PPO for placement-level Tetris (no Stable-Baselines3).

Actor: the same per-placement MLP as the DQN (``QNetwork``: LayerNorm ->
256 -> 256 -> 128 -> 1), read as a *logit* per legal placement from the
after-state features φ(s, a). The policy is a softmax over the legal set only,
so the variable action set needs no masking hacks:

    π(a | s) = exp f(φ(s, a)) / Σ_{a' ∈ legal(s)} exp f(φ(s, a'))

Because the architecture is identical, the actor can be initialised from the
behaviour-cloned DQN checkpoint, whose outputs were trained with exactly this
listwise softmax cross-entropy against the heuristic's choice.

Critic: a *separate* MLP V(s) on the pre-placement observation
(``features.observation_vector``: board occupancy, current/next piece one-hot,
column heights, aggregate metrics; 229-d). Separate rather than shared because
(1) the two networks see different inputs: the actor scores after-states
φ(s, a), the critic a pre-placement state, so there is no common input on which
to share early layers without adding a pooling stage; (2) with a BC-initialised
actor, a randomly initialised value head sharing the trunk would push large,
noisy value gradients through the cloned features in the first updates and
erase the clone before the critic is any good. Gradients are clipped per
network for the same reason.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from tetris_rl.agents.dqn_agent import QNetwork
from tetris_rl.environment import TetrisEnv
from tetris_rl.features import (
    observation_size,
    observation_vector,
    placement_feature_batch,
    state_action_feature_size,
)

PPO_CHECKPOINT_VERSION = 1
NEG = -1e9


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    epochs: int = 4
    minibatch_size: int = 256
    rollout_steps: int = 2048
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = 0.03  # early-stop the epoch loop if approx KL exceeds this
    actor_hidden: tuple[int, ...] = (256, 256, 128)
    critic_hidden: tuple[int, ...] = (256, 256)
    use_layer_norm: bool = True
    imitation_weight: float = 0.0  # optional CE toward the heuristic (mirrors DQN λ)
    imitation_batch_size: int = 64
    device: str = "cpu"
    seed: Optional[int] = None


class ValueNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden: tuple[int, ...] = (256, 256), use_layer_norm: bool = True):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim) if use_layer_norm else nn.Identity()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.Tanh()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.input_norm(x)).squeeze(-1)


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log π over legal slots of a padded (B, A) logit matrix; illegal slots -> NEG."""
    return torch.log_softmax(logits.masked_fill(~mask, NEG), dim=-1).masked_fill(~mask, NEG)


def padded_logits(actor: nn.Module, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Actor logits (B, A) evaluated on legal rows only (padding rows never reach LayerNorm)."""
    b, a, _ = feats.shape
    out = torch.full((b, a), NEG, dtype=feats.dtype, device=feats.device)
    out[mask] = actor(feats[mask])
    return out


class PPOAgent:
    """Actor-critic agent. ``select_action(env, explore)``: sample if explore else argmax."""

    def __init__(self, config: Optional[PPOConfig] = None) -> None:
        self.config = config or PPOConfig()
        self.device = torch.device(self.config.device)
        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
        self.feature_dim = state_action_feature_size()
        self.obs_dim = observation_size()
        self.actor = QNetwork(self.feature_dim, self.config.actor_hidden,
                              use_layer_norm=self.config.use_layer_norm).to(self.device)
        self.critic = ValueNetwork(self.obs_dim, self.config.critic_hidden,
                                   use_layer_norm=self.config.use_layer_norm).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr, eps=1e-5)
        self.rng = np.random.default_rng(self.config.seed)
        self.total_steps = 0
        self.updates = 0
        self.best_eval_score = -float("inf")
        self.episodes_trained = 0

    def name(self) -> str:
        return "ppo"

    # ------------------------------------------------------------------ acting

    @torch.no_grad()
    def logits(self, feats: np.ndarray) -> np.ndarray:
        if feats.size == 0:
            return np.zeros(0, dtype=np.float32)
        self.actor.eval()
        return self.actor(torch.as_tensor(feats, dtype=torch.float32, device=self.device)).cpu().numpy()

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        self.critic.eval()
        return float(self.critic(torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None])[0])

    def policy(self, feats: np.ndarray) -> np.ndarray:
        """π(·|s) over the legal placements (sums to 1)."""
        z = self.logits(feats).astype(np.float64)
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def act(self, feats: np.ndarray, explore: bool = True) -> tuple[int, float]:
        """(action, log π(action)) for a legal-feature batch."""
        z = self.logits(feats).astype(np.float64)
        z = z - z.max()
        logp = z - np.log(np.exp(z).sum())
        if explore:
            a = int(self.rng.choice(len(z), p=np.exp(logp)))
        else:
            a = int(np.argmax(z))
        return a, float(logp[a])

    def select_action(self, env: TetrisEnv, explore: bool = False) -> int:
        placements = env.legal_placements()
        if not placements:
            raise RuntimeError("No legal actions")
        return self.act(placement_feature_batch(env.engine, placements), explore=explore)[0]

    @staticmethod
    def observation(env: TetrisEnv) -> np.ndarray:
        return observation_vector(env.engine, lines_just_cleared=env._last_lines)

    # ------------------------------------------------------------------ init

    def load_actor_from_dqn(self, path: str | Path, logit_scale: float = 1.0) -> None:
        """Initialise the actor from a DQN checkpoint's online Q-network (same architecture).

        ``logit_scale`` multiplies the final layer (weights and bias), i.e. sets the
        initial softmax temperature to 1/scale without changing the greedy policy.
        The clone's raw Q-values give a near-uniform-ish softmax (entropy ~1.1 nats;
        sampled play ~4.7k vs ~21k greedy); scale 4 makes sampled play match greedy.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["online"])
        if logit_scale != 1.0:
            last = [m for m in self.actor.net if isinstance(m, nn.Linear)][-1]
            with torch.no_grad():
                last.weight.mul_(logit_scale)
                last.bias.mul_(logit_scale)

    # ------------------------------------------------------------------ io

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "checkpoint_version": PPO_CHECKPOINT_VERSION,
            "kind": "ppo",
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "config": asdict(self.config),
            "total_steps": self.total_steps,
            "updates": self.updates,
            "best_eval_score": self.best_eval_score,
            "episodes_trained": self.episodes_trained,
            "rng_state": self.rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
        }, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: Optional[str] = None) -> "PPOAgent":
        ckpt: dict[str, Any] = torch.load(path, map_location=device or "cpu", weights_only=False)
        valid = set(PPOConfig.__dataclass_fields__)
        cfg_d = {k: v for k, v in ckpt.get("config", {}).items() if k in valid}
        for k in ("actor_hidden", "critic_hidden"):
            if k in cfg_d:
                cfg_d[k] = tuple(cfg_d[k])
        cfg = PPOConfig(**cfg_d)
        if device is not None:
            cfg.device = device
        seed, cfg.seed = cfg.seed, None
        agent = cls(cfg)
        agent.config.seed = seed
        agent.actor.load_state_dict(ckpt["actor"])
        agent.critic.load_state_dict(ckpt["critic"])
        try:
            agent.actor_opt.load_state_dict(ckpt["actor_opt"])
            agent.critic_opt.load_state_dict(ckpt["critic_opt"])
        except (KeyError, ValueError):
            pass
        agent.total_steps = int(ckpt.get("total_steps", 0))
        agent.updates = int(ckpt.get("updates", 0))
        agent.best_eval_score = float(ckpt.get("best_eval_score", -float("inf")))
        agent.episodes_trained = int(ckpt.get("episodes_trained", 0))
        if ckpt.get("rng_state") is not None:
            agent.rng.bit_generator.state = ckpt["rng_state"]
        return agent


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    terminated: np.ndarray,
    episode_end: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generalised Advantage Estimation over a flat rollout.

    rewards / values / next_values / terminated / episode_end have shape (T,).
    ``next_values[t]`` = V(s_{t+1}) (any value when terminated[t]). The GAE
    recursion is cut where ``episode_end[t]`` (terminal OR truncation OR the
    rollout boundary); on truncation / boundary the one-step TD error still
    bootstraps from V(s_{t+1}), on a true terminal it does not.
    Returns (advantages, returns = advantages + values).
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last = 0.0
    for t in range(T - 1, -1, -1):
        nonterm = 0.0 if terminated[t] else 1.0
        delta = rewards[t] + gamma * next_values[t] * nonterm - values[t]
        cont = 0.0 if episode_end[t] else 1.0
        last = delta + gamma * lam * cont * last
        adv[t] = last
    return adv, adv + np.asarray(values, dtype=np.float64)


__all__ = [
    "PPOAgent",
    "PPOConfig",
    "ValueNetwork",
    "compute_gae",
    "masked_log_softmax",
    "padded_logits",
]
