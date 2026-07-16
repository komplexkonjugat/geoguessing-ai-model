import pytest
import torch
from torch import nn

from geoai.tempbalance import FixedTempBalance, TempBalance, TempBalancePlateau


class SmallNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(4, 8)
        self.hidden_one = nn.Linear(8, 8)
        self.hidden_two = nn.Linear(8, 8)
        self.output = nn.Linear(8, 3)


class ComponentNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.Linear(8, 8),
            nn.Linear(8, 8),
        )
        self.flow = nn.Sequential(
            nn.Linear(8, 8),
            nn.Linear(8, 8),
            nn.Linear(8, 3),
        )


def test_multiplier_mapping_spans_configured_range():
    multipliers = TempBalance._map_multipliers(
        {"low": 2.0, "middle": 3.0, "high": 4.0}, 0.5, 1.5
    )
    assert multipliers == pytest.approx({"low": 0.5, "middle": 1.0, "high": 1.5})


def test_optimizer_groups_cover_parameters_once_and_leave_boundaries_global():
    model = SmallNetwork()
    controller = TempBalance(model, minimum_eigenvalues=4)
    groups = controller.optimizer_groups(3e-4)
    parameter_ids = [id(parameter) for group in groups for parameter in group["params"]]

    assert len(parameter_ids) == len(set(parameter_ids))
    assert set(parameter_ids) == {id(parameter) for parameter in model.parameters()}
    assert {group["tempbalance_layer"] for group in groups} == {
        "hidden_one",
        "hidden_two",
        None,
    }
    fallback = next(group for group in groups if group["tempbalance_layer"] is None)
    assert id(model.input.weight) in {id(parameter) for parameter in fallback["params"]}
    assert id(model.output.weight) in {id(parameter) for parameter in fallback["params"]}


def test_optimizer_groups_preserve_component_specific_base_rates():
    model = ComponentNetwork()
    controller = TempBalance(model, minimum_eigenvalues=4)
    groups = controller.optimizer_groups({"encoder": 1e-5, "": 3e-4})
    parameter_groups = {
        id(parameter): group
        for group in groups
        for parameter in group["params"]
    }

    assert len(parameter_groups) == len(list(model.parameters()))
    for name, parameter in model.named_parameters():
        group = parameter_groups[id(parameter)]
        base_rate = 1e-5 if name.startswith("encoder.") else 3e-4
        assert group["tempbalance_base_learning_rate"] == pytest.approx(base_rate)
        assert base_rate * 0.5 <= group["lr"] <= base_rate * 1.5


def test_fixed_tempbalance_rebalances_without_changing_component_bases(monkeypatch):
    model = ComponentNetwork()
    controller = TempBalance(model, minimum_eigenvalues=4)
    optimizer = torch.optim.AdamW(
        controller.optimizer_groups({"encoder": 1e-5, "": 3e-4})
    )
    original_multipliers = controller.multipliers
    monkeypatch.setattr(
        controller,
        "multipliers",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected startup recomputation")),
    )
    scheduler = FixedTempBalance(optimizer, controller)
    monkeypatch.setattr(controller, "multipliers", original_multipliers)

    scheduler.step()

    assert scheduler.last_diagnostics["base_learning_rate"] is None
    assert scheduler.last_diagnostics["base_learning_rates"] == pytest.approx([1e-5, 3e-4])
    for group in optimizer.param_groups:
        base_rate = group["tempbalance_base_learning_rate"]
        assert base_rate * 0.5 <= group["lr"] <= base_rate * 1.5

    state = scheduler.state_dict()
    scheduler.last_diagnostics = {}
    scheduler.load_state_dict(state)
    assert scheduler.last_diagnostics == state["last_diagnostics"]


def test_tempbalance_plateau_reduces_global_rate_then_rebalances_layers():
    model = SmallNetwork()
    controller = TempBalance(model, minimum_eigenvalues=4)
    optimizer = torch.optim.AdamW(controller.optimizer_groups(1e-3))
    scheduler = TempBalancePlateau(
        optimizer,
        controller,
        base_learning_rate=1e-3,
        factor=0.3,
        patience=0,
        threshold=0.005,
        cooldown=0,
        minimum_ratio=0.01,
    )

    scheduler.step(100.0)
    scheduler.step(101.0)

    assert scheduler.base_learning_rate == pytest.approx(3e-4)
    assert min(group["lr"] for group in optimizer.param_groups) >= 1.5e-4 - 1e-12
    assert max(group["lr"] for group in optimizer.param_groups) <= 4.5e-4 + 1e-12
    assert scheduler.last_diagnostics["layer_count"] == 2


def test_tempbalance_plateau_state_round_trip():
    model = SmallNetwork()
    controller = TempBalance(model, minimum_eigenvalues=4)
    optimizer = torch.optim.AdamW(controller.optimizer_groups(1e-3))
    scheduler = TempBalancePlateau(
        optimizer,
        controller,
        base_learning_rate=1e-3,
        factor=0.3,
        patience=0,
        threshold=0.005,
        cooldown=0,
        minimum_ratio=0.01,
    )
    scheduler.step(100.0)
    scheduler.step(101.0)
    state = scheduler.state_dict()

    restored_model = SmallNetwork()
    restored_controller = TempBalance(restored_model, minimum_eigenvalues=4)
    restored_optimizer = torch.optim.AdamW(restored_controller.optimizer_groups(1e-3))
    restored = TempBalancePlateau(
        restored_optimizer,
        restored_controller,
        base_learning_rate=1e-3,
        factor=0.3,
        patience=0,
        threshold=0.005,
        cooldown=0,
        minimum_ratio=0.01,
    )
    restored.load_state_dict(state)

    assert restored.base_learning_rate == pytest.approx(scheduler.base_learning_rate)
    assert restored._plateau.state_dict() == scheduler._plateau.state_dict()
