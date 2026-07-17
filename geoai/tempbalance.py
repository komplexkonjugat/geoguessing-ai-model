from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn


class TempBalance:
    """Assign layer-wise learning rates from heavy-tail spectral scores."""

    def __init__(
        self,
        model: nn.Module,
        *,
        minimum_ratio: float = 0.5,
        maximum_ratio: float = 1.5,
        minimum_eigenvalues: int = 50,
    ) -> None:
        self.model = model
        self.minimum_ratio = minimum_ratio
        self.maximum_ratio = maximum_ratio
        self.minimum_eigenvalues = minimum_eigenvalues

        analyzed = [
            (name, module)
            for name, module in model.named_modules()
            if isinstance(module, (nn.Conv2d, nn.Linear))
        ]
        candidates = analyzed[1:-1]
        self.layers = [
            (name, module)
            for name, module in candidates
            if self._eigenvalue_count(module) >= minimum_eigenvalues
        ]
        self.batch_norms = self._matching_batch_norms()

    @staticmethod
    def _eigenvalue_count(module: nn.Module) -> int:
        weight = module.weight
        if isinstance(module, nn.Conv2d):
            return weight.shape[2] * weight.shape[3] * min(weight.shape[0], weight.shape[1])
        return min(weight.shape)

    def _matching_batch_norms(self) -> dict[str, nn.Module]:
        eligible = {name for name, _ in self.layers}
        return {
            name: module
            for name, module in self.model.named_modules()
            if isinstance(module, nn.BatchNorm2d) and name.replace("bn", "conv") in eligible
        }

    @staticmethod
    def _eigenvalues(module: nn.Module) -> torch.Tensor:
        matrix = module.weight.detach().float()
        if isinstance(module, nn.Conv2d):
            matrix = torch.flatten(matrix, start_dim=2) * math.sqrt(0.5)
            matrix = matrix.transpose(1, 2).transpose(0, 1)
        eigenvalues = torch.linalg.svdvals(matrix).flatten().square()
        return eigenvalues[eigenvalues > 1e-12].sort().values

    @classmethod
    def _spectral_alpha(cls, module: nn.Module) -> float | None:
        eigenvalues = cls._eigenvalues(module)
        if eigenvalues.numel() < 2:
            return None
        start = eigenvalues.numel() // 2
        tail = eigenvalues[start:]
        denominator = torch.log(tail).sum() - tail.numel() * torch.log(tail[0])
        if not bool(torch.isfinite(denominator)) or float(denominator) <= 0:
            return None
        alpha = 1.0 + tail.numel() / float(denominator)
        return alpha if math.isfinite(alpha) else None

    @staticmethod
    def _map_multipliers(
        scores: dict[str, float], minimum_ratio: float, maximum_ratio: float
    ) -> dict[str, float]:
        if not scores:
            return {}
        minimum = min(scores.values())
        maximum = max(scores.values())
        if maximum <= minimum:
            return {name: 1.0 for name in scores}
        width = maximum - minimum
        ratio_width = maximum_ratio - minimum_ratio
        return {
            name: minimum_ratio + (score - minimum) / width * ratio_width
            for name, score in scores.items()
        }

    def multipliers(self) -> dict[str, float]:
        scores = {
            name: score
            for name, module in self.layers
            if (score := self._spectral_alpha(module)) is not None
        }
        mapped = self._map_multipliers(scores, self.minimum_ratio, self.maximum_ratio)
        return {name: mapped.get(name, 1.0) for name, _ in self.layers}

    @staticmethod
    def _base_learning_rate(
        name: str, base_learning_rates: float | Mapping[str, float]
    ) -> float:
        if isinstance(base_learning_rates, (int, float)):
            rate = float(base_learning_rates)
        else:
            matches = [
                (prefix, float(value))
                for prefix, value in base_learning_rates.items()
                if not prefix or name == prefix or name.startswith(f"{prefix}.")
            ]
            if not matches:
                raise ValueError(f"no base learning rate configured for parameter {name!r}")
            _, rate = max(matches, key=lambda item: len(item[0]))
        if rate <= 0:
            raise ValueError("base learning rates must be positive")
        return rate

    def optimizer_groups(
        self, base_learning_rates: float | Mapping[str, float]
    ) -> list[dict]:
        multipliers = self.multipliers()
        assigned: set[int] = set()
        groups = []
        modules = dict(self.model.named_modules())
        for name, module in self.layers:
            parameters = list(module.parameters(recurse=False))
            matching_bn = name.replace("conv", "bn")
            if matching_bn in self.batch_norms:
                parameters.extend(modules[matching_bn].parameters(recurse=False))
            parameters = [parameter for parameter in parameters if parameter.requires_grad]
            assigned.update(map(id, parameters))
            base_learning_rate = self._base_learning_rate(name, base_learning_rates)
            groups.append(
                {
                    "params": parameters,
                    "lr": base_learning_rate * multipliers[name],
                    "tempbalance_layer": name,
                    "tempbalance_base_learning_rate": base_learning_rate,
                }
            )
        fallback_by_rate: dict[float, list[nn.Parameter]] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad or id(parameter) in assigned:
                continue
            rate = self._base_learning_rate(name, base_learning_rates)
            fallback_by_rate.setdefault(rate, []).append(parameter)
        for base_learning_rate, parameters in fallback_by_rate.items():
            groups.append(
                {
                    "params": parameters,
                    "lr": base_learning_rate,
                    "tempbalance_layer": None,
                    "tempbalance_base_learning_rate": base_learning_rate,
                }
            )
        return groups

    def diagnostics(self, optimizer, base_learning_rate: float | None = None) -> dict:
        layer_rates = {}
        applied_multipliers = []
        applied_base_rates = []
        for group in optimizer.param_groups:
            name = group.get("tempbalance_layer")
            group_base_rate = (
                base_learning_rate
                if base_learning_rate is not None
                else group.get("tempbalance_base_learning_rate")
            )
            if group_base_rate is None:
                raise ValueError("TempBalance optimizer group has no base learning rate")
            group_base_rate = float(group_base_rate)
            applied_base_rates.append(group_base_rate)
            if name is not None:
                layer_rates[name] = group["lr"]
                applied_multipliers.append(float(group["lr"]) / group_base_rate)
        distinct_base_rates = sorted(set(applied_base_rates))
        return {
            "base_learning_rate": (
                float(base_learning_rate)
                if base_learning_rate is not None
                else distinct_base_rates[0] if len(distinct_base_rates) == 1 else None
            ),
            "base_learning_rates": distinct_base_rates,
            "layer_count": len(applied_multipliers),
            "minimum_multiplier": min(applied_multipliers, default=1.0),
            "maximum_multiplier": max(applied_multipliers, default=1.0),
            "mean_multiplier": (
                sum(applied_multipliers) / len(applied_multipliers)
                if applied_multipliers
                else 1.0
            ),
            "layer_learning_rates": layer_rates,
        }

    def apply(self, optimizer, base_learning_rate: float | None = None) -> dict:
        multipliers = self.multipliers()
        for group in optimizer.param_groups:
            name = group.get("tempbalance_layer")
            multiplier = multipliers.get(name, 1.0)
            group_base_rate = (
                base_learning_rate
                if base_learning_rate is not None
                else group.get("tempbalance_base_learning_rate")
            )
            if group_base_rate is None:
                raise ValueError("TempBalance optimizer group has no base learning rate")
            group["lr"] = float(group_base_rate) * multiplier
        return self.diagnostics(optimizer, base_learning_rate)


class FixedTempBalance:
    """Rebalance layer rates around immutable component-wise base rates."""

    def __init__(self, optimizer, controller: TempBalance) -> None:
        self.optimizer = optimizer
        self.controller = controller
        self.last_diagnostics = controller.diagnostics(optimizer)

    def step(self) -> None:
        self.last_diagnostics = self.controller.apply(self.optimizer)

    def state_dict(self) -> dict:
        return {"last_diagnostics": self.last_diagnostics}

    def load_state_dict(self, state: dict) -> None:
        self.last_diagnostics = state["last_diagnostics"]


class TempBalancePlateau:
    """Control a global plateau LR and rebalance layer rates after each epoch."""

    def __init__(
        self,
        optimizer,
        controller: TempBalance,
        *,
        base_learning_rate: float,
        factor: float,
        patience: int,
        threshold: float,
        cooldown: int,
        minimum_ratio: float,
    ) -> None:
        self.optimizer = optimizer
        self.controller = controller
        self.initial_base_learning_rate = base_learning_rate
        self.minimum_base_learning_rate = base_learning_rate * minimum_ratio
        parameter = nn.Parameter(torch.zeros(()), requires_grad=True)
        self._control_optimizer = torch.optim.SGD([parameter], lr=base_learning_rate)
        self._plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self._control_optimizer,
            mode="min",
            factor=factor,
            patience=patience,
            threshold=threshold,
            threshold_mode="rel",
            cooldown=cooldown,
            min_lr=self.minimum_base_learning_rate,
        )
        self.last_diagnostics = controller.apply(optimizer, base_learning_rate)

    @property
    def base_learning_rate(self) -> float:
        return float(self._control_optimizer.param_groups[0]["lr"])

    def step(self, metric: float) -> None:
        self._plateau.step(metric)
        self.last_diagnostics = self.controller.apply(self.optimizer, self.base_learning_rate)

    def minimum_lr_reached(self) -> bool:
        return self.base_learning_rate <= self.minimum_base_learning_rate * (1.0 + 1e-9)

    def state_dict(self) -> dict:
        return {
            "control_optimizer": self._control_optimizer.state_dict(),
            "plateau": self._plateau.state_dict(),
            "last_diagnostics": self.last_diagnostics,
        }

    def load_state_dict(self, state: dict) -> None:
        self._control_optimizer.load_state_dict(state["control_optimizer"])
        self._plateau.load_state_dict(state["plateau"])
        self.last_diagnostics = state["last_diagnostics"]
        self.controller.apply(self.optimizer, self.base_learning_rate)
