"""
Explainer registry: available explainers and builder callables.
Output paths use <timestamp>/<explainer_name>/ under results/explanations and results/visualizations.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch
from torch_geometric.explain import Explainer, Explanation
from torch_geometric.explain.algorithm import GNNExplainer

AVAILABLE_EXPLAINERS: list[str] = ["GNNExplainer", "SubgraphX"]
DEFAULT_EXPLAINER = "GNNExplainer"


class _GINEAdapterForDIG(torch.nn.Module):
    """Adapter so DIG SubgraphX (which calls model(x, edge_index)) can use GINE (x, edge_index, batch, edge_attr)."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self._model = model
        self._batch: torch.Tensor | None = None
        self._edge_attr: torch.Tensor | None = None

    def set_context(self, batch: torch.Tensor, edge_attr: torch.Tensor | None) -> None:
        self._batch = batch
        self._edge_attr = edge_attr

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self._batch is None:
            self._batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return self._model(x, edge_index, self._batch, self._edge_attr)


def _find_closest_result(results: List[Dict[str, Any]], max_nodes: int) -> Dict[str, Any] | None:
    """From DIG-style list of result dicts (coalition, P), return best with len(coalition) <= max_nodes."""
    if not results:
        return None
    sorted_results = sorted(results, key=lambda r: len(r.get("coalition", [])))
    best = sorted_results[0]
    for r in sorted_results:
        if len(r.get("coalition", [])) <= max_nodes and r.get("P", 0) > best.get("P", 0):
            best = r
    return best


def _coalition_to_edge_mask(
    edge_index: torch.Tensor,
    coalition: List[int],
    device: torch.device,
) -> torch.Tensor:
    """Binary edge mask: 1.0 if both endpoints in coalition else 0.0."""
    if not coalition:
        return torch.zeros(edge_index.size(1), device=device, dtype=torch.float32)
    coalition_t = torch.tensor(coalition, device=device, dtype=torch.long)
    row, col = edge_index[0], edge_index[1]
    num_nodes = max(edge_index.max().item(), coalition_t.max().item()) + 1
    in_coalition = torch.zeros(num_nodes, device=device, dtype=torch.bool)
    in_coalition[coalition_t] = True
    mask = (in_coalition[row] & in_coalition[col]).float()
    return mask


class _SubgraphXWrapper:
    """Callable that runs DIG SubgraphX and returns PyG Explanation (edge_mask from coalition)."""

    def __init__(
        self,
        dig_subgraphx: Any,
        adapter: _GINEAdapterForDIG,
        original_model: torch.nn.Module,
        max_nodes: int,
    ):
        self._dig = dig_subgraphx
        self._adapter = adapter
        self.model = original_model  # For PyG fidelity
        self._max_nodes = max_nodes

    def __call__(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        batch: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
    ) -> Explanation:
        device = x.device
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
        self._adapter.set_context(batch, edge_attr)

        pred_class = int(
            self.model(x, edge_index, batch, edge_attr).argmax(dim=-1).squeeze().item()
        )
        _, explanation_results, _ = self._dig(x, edge_index, max_nodes=self._max_nodes)

        if pred_class >= len(explanation_results):
            pred_class = 0
        class_results = explanation_results[pred_class]
        if not isinstance(class_results, list):
            class_results = [class_results]
        result_dict = _find_closest_result(class_results, self._max_nodes)
        if result_dict is None:
            edge_mask = torch.zeros(edge_index.size(1), device=device, dtype=torch.float32)
        else:
            coalition = result_dict.get("coalition", [])
            edge_mask = _coalition_to_edge_mask(edge_index, coalition, device)

        return Explanation(
            x=x,
            edge_index=edge_index,
            edge_mask=edge_mask,
        )


def _build_gnn_explainer(
    model: torch.nn.Module,
    *,
    device: torch.device,
    epochs: int = 200,
    lr: float = 0.01,
    **kwargs: Any,
) -> Explainer:
    """Build PyG Explainer with GNNExplainer for graph-level explanations."""
    return Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs, lr=lr),
        explanation_type="model",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="graph",
            return_type="raw",
        ),
    )


def _build_subgraphx(
    model: torch.nn.Module,
    *,
    device: torch.device,
    num_classes: int = 3,
    rollout: int = 20,
    min_atoms: int = 5,
    max_nodes: int = 5,
    c_puct: float = 10.0,
    **kwargs: Any,
) -> _SubgraphXWrapper:
    """Build SubgraphX explainer (DIG) for graph-level explanations; returns wrapper with .model for fidelity."""
    try:
        from dig.xgraph.method import SubgraphX
    except ImportError as e:
        raise ImportError(
            "SubgraphX requires the DIG library. Install with: pip install dive-into-graphs"
        ) from e

    adapter = _GINEAdapterForDIG(model)
    adapter.to(device)
    dig_explainer = SubgraphX(
        model=adapter,
        num_classes=num_classes,
        device=device,
        explain_graph=True,
        rollout=rollout,
        min_atoms=min_atoms,
        reward_method="mc_l_shapley",
        subgraph_building_method="zero_filling",
        save_dir=None,
        vis=False,
    )
    return _SubgraphXWrapper(
        dig_subgraphx=dig_explainer,
        adapter=adapter,
        original_model=model,
        max_nodes=max_nodes,
    )


_EXPLAINER_BUILDERS: Dict[str, Callable[..., Any]] = {
    "GNNExplainer": _build_gnn_explainer,
    "SubgraphX": _build_subgraphx,
}


def get_builder(explainer_name: str):
    """Return the builder callable for the given explainer. Raises ValueError if unknown."""
    if explainer_name not in _EXPLAINER_BUILDERS:
        raise ValueError(
            f"Unknown explainer: {explainer_name}. Available: {AVAILABLE_EXPLAINERS}"
        )
    return _EXPLAINER_BUILDERS[explainer_name]


def validate_explainer(name: str) -> str:
    """Validate and return the explainer name. Raises ValueError if unknown."""
    if name not in _EXPLAINER_BUILDERS:
        raise ValueError(
            f"Unknown explainer: {name}. Available: {AVAILABLE_EXPLAINERS}"
        )
    return name
