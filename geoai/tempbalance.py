from __future__ import annotations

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

    def optimizer_groups(self, base_learning_rate: float) -> list[dict]:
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
            groups.append(
                {
                    "params": parameters,
                    "lr": base_learning_rate * multipliers[name],
                    "tempbalance_layer": name,
                }
            )
        fallback = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad and id(parameter) not in assigned
        ]
        groups.append(
            {
                "params": fallback,
                "lr": base_learning_rate,
                "tempbalance_layer": None,
            }
        )
        return groups

    def apply(self, optimizer, base_learning_rate: float) -> dict:
        multipliers = self.multipliers()
        layer_rates = {}
        for group in optimizer.param_groups:
            name = group.get("tempbalance_layer")
            multiplier = multipliers.get(name, 1.0)
            group["lr"] = base_learning_rate * multiplier
            if name is not None:
                layer_rates[name] = group["lr"]
        values = list(multipliers.values())
        return {
            "base_learning_rate": base_learning_rate,
            "layer_count": len(values),
            "minimum_multiplier": min(values, default=1.0),
            "maximum_multiplier": max(values, default=1.0),
            "mean_multiplier": sum(values) / len(values) if values else 1.0,
            "layer_learning_rates": layer_rates,
        }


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
