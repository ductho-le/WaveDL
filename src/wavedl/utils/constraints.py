"""
Physical Constraints for Training
=================================

Soft constraint enforcement via penalty-based loss terms.

Usage:
    # Expression constraints
    wavedl-train --constraint "y0 > 0" --constraint_weight 0.1

    # Complex constraints via Python file
    wavedl-train --constraint_file my_constraint.py

Author: Ductho Le (ductho.le@outlook.com)
Version: 2.0.0
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import uuid
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F


if TYPE_CHECKING:
    from collections.abc import Callable


# ==============================================================================
# SAFE EXPRESSION PARSING
# ==============================================================================
MAX_AST_NODES = 256
MAX_AST_DEPTH = 32


def _dtype_eps(dtype: torch.dtype, *, for_denom: bool = False) -> float:
    """Return a dtype-safe floor so reciprocal/power penalties stay finite."""
    if dtype == torch.float64:
        return 1e-12
    if dtype == torch.float16:
        return 1e-3 if for_denom else 1e-4
    # float32 / bfloat16: (1 / 1e-6)**2 = 1e12 stays safely below float32 max
    return 1e-6 if for_denom else 1e-12


def _safe_positive_floor(t: torch.Tensor, *, for_denom: bool = False) -> torch.Tensor:
    eps = _dtype_eps(t.dtype, for_denom=for_denom) if t.is_floating_point() else 1e-12
    return torch.clamp(t, min=eps)


def _safe_nonzero_denom(t: torch.Tensor) -> torch.Tensor:
    eps = _dtype_eps(t.dtype, for_denom=True) if t.is_floating_point() else 1e-6
    sign = torch.where(t >= 0, torch.ones_like(t), -torch.ones_like(t))
    return torch.where(t.abs() < eps, sign * eps, t)


def _safe_exp(t: torch.Tensor) -> torch.Tensor:
    """Overflow-safe exponential keeping MSE squared penalties finite."""
    if t.dtype == torch.float64:
        max_val = 350.0
    elif t.dtype == torch.float16:
        max_val = 5.0
    else:
        max_val = 40.0
    return torch.exp(torch.clamp(t, max=max_val))


def _safe_pow_max_log(dtype: torch.dtype) -> float:
    """Return a dtype-safe log-magnitude cap so squared penalties and grads stay finite."""
    if dtype == torch.float64:
        return 300.0
    if dtype == torch.float16:
        return 4.0
    # float32 / bfloat16: exp(34)**2 = 3.4e29 and d/dx stays finite even near eps=1e-6
    return 34.0


def _safe_pow(base: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Domain-safe, overflow-bounded, branchless power with finite forward and backward."""
    base_t, exp_t = torch.broadcast_tensors(torch.as_tensor(base), torch.as_tensor(exp))
    if not base_t.is_floating_point():
        base_t = base_t.float()
    if not exp_t.is_floating_point():
        exp_t = exp_t.to(base_t.dtype)

    is_int_exp = exp_t == torch.floor(exp_t)
    # When exp requires grad, d(base**exp)/d(exp) involves log(base), so base
    # must stay strictly positive even if exp happens to hold an integer value.
    needs_positive = (
        torch.ones_like(is_int_exp, dtype=torch.bool)
        if exp_t.requires_grad
        else ~is_int_exp
    )
    needs_nonzero = (~needs_positive) & (exp_t < 0)
    safe_base = torch.where(
        needs_positive,
        _safe_positive_floor(base_t, for_denom=True),
        torch.where(needs_nonzero, _safe_nonzero_denom(base_t), base_t),
    )

    max_log = _safe_pow_max_log(safe_base.dtype)
    abs_base = safe_base.abs()
    nonzero_abs = _safe_positive_floor(abs_base, for_denom=True)
    log_prod = exp_t * torch.log(nonzero_abs)
    overflow = (abs_base > 0) & (log_prod > max_log)
    if overflow.any():
        sign = torch.where(
            needs_positive,
            torch.ones_like(safe_base),
            torch.where(
                safe_base >= 0,
                torch.ones_like(safe_base),
                -torch.ones_like(safe_base),
            ),
        )
        clamped_log = torch.clamp(log_prod, min=-max_log, max=max_log)
        parity = torch.where(
            needs_positive | (torch.remainder(exp_t, 2.0) == 0.0),
            torch.ones_like(safe_base),
            sign,
        )
        safe_result = parity * torch.exp(clamped_log)
        # Mask overflowing lanes out of torch.pow so backward never hits inf*0=NaN.
        normal_base = torch.where(overflow, torch.ones_like(safe_base), safe_base)
        normal_exp = torch.where(overflow, torch.ones_like(exp_t), exp_t)
        return torch.where(overflow, safe_result, torch.pow(normal_base, normal_exp))

    return torch.pow(safe_base, exp_t)


def _reduce_sample_axes(x: torch.Tensor) -> tuple[int, ...]:
    if x.ndim < 2:
        raise ValueError(
            f"Input aggregates require batched tensors with ndim >= 2, got {tuple(x.shape)}."
        )
    return tuple(range(1, x.ndim))


SAFE_FUNCTIONS: dict[str, Callable] = {
    "sin": torch.sin,
    "cos": torch.cos,
    "tan": torch.tan,
    "exp": _safe_exp,
    # log/sqrt are domain-protected: clamp the argument to a small positive floor
    # so denormalized predictions <= 0 (common before convergence) yield a finite
    # penalty/gradient instead of NaN/-inf, which would poison training via backprop.
    "log": lambda t: torch.log(_safe_positive_floor(t)),
    "sqrt": lambda t: torch.sqrt(_safe_positive_floor(t)),
    "abs": torch.abs,
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
    "softplus": F.softplus,
    "tanh": torch.tanh,
    "min": torch.minimum,
    "max": torch.maximum,
    "pow": _safe_pow,
    "clamp": torch.clamp,
}

INPUT_AGGREGATES: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "x_mean": lambda x: x.mean(dim=_reduce_sample_axes(x)),
    "x_sum": lambda x: x.sum(dim=_reduce_sample_axes(x)),
    "x_max": lambda x: x.amax(dim=_reduce_sample_axes(x)),
    "x_min": lambda x: x.amin(dim=_reduce_sample_axes(x)),
    "x_std": lambda x: x.std(dim=_reduce_sample_axes(x), correction=0),
    "x_energy": lambda x: (x**2).sum(dim=_reduce_sample_axes(x)),
}


# ==============================================================================
# SOFT CONSTRAINTS
# ==============================================================================
class ExpressionConstraint(nn.Module):
    """
    Soft constraint via string expression.

    Parses mathematical expressions using Python's AST for safe evaluation.
    Supports output variables (y0, y1, ...), input aggregates (x_mean, ...),
    and whitelisted math functions.

    Example:
        >>> constraint = ExpressionConstraint("y0 - y1 * y2")
        >>> penalty = constraint(predictions, inputs)

        >>> constraint = ExpressionConstraint("sin(y0) + cos(y1)")
        >>> penalty = constraint(predictions, inputs)
    """

    def __init__(self, expression: str, reduction: str = "mse"):
        """
        Args:
            expression: Mathematical expression to evaluate (should equal 0)
            reduction: How to reduce violations - 'mse' or 'mae'
        """
        super().__init__()
        if reduction not in {"mse", "mae"}:
            raise ValueError("Constraint reduction must be 'mse' or 'mae'.")
        self.expression = expression
        self.reduction = reduction
        self._tree = ast.parse(expression, mode="eval")
        self._validate(self._tree)

    def _validate(self, tree: ast.Expression) -> None:
        allowed_nodes = (
            ast.Expression,
            ast.Constant,
            ast.Name,
            ast.Load,
            ast.BinOp,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.Pow,
            ast.Mod,
            ast.UnaryOp,
            ast.UAdd,
            ast.USub,
            ast.Call,
            ast.keyword,
            ast.Compare,
            ast.Gt,
            ast.GtE,
            ast.Lt,
            ast.LtE,
            ast.Eq,
            ast.Subscript,
            ast.Tuple,
        )
        unary_fns = {
            "sin",
            "cos",
            "tan",
            "exp",
            "log",
            "sqrt",
            "abs",
            "relu",
            "sigmoid",
            "softplus",
            "tanh",
        }
        binary_fns = {"min", "max", "pow"}
        node_count = 0

        def _check_node(
            node: ast.AST,
            depth: int,
            *,
            in_subscript_slice: bool = False,
            in_call_func: bool = False,
            in_subscript_value: bool = False,
        ) -> None:
            nonlocal node_count
            node_count += 1
            if node_count > MAX_AST_NODES:
                raise ValueError(
                    f"Constraint expression is too complex (exceeds {MAX_AST_NODES} AST nodes)."
                )
            if depth > MAX_AST_DEPTH:
                raise ValueError(
                    f"Constraint expression exceeds maximum nesting depth ({MAX_AST_DEPTH})."
                )
            if not isinstance(node, allowed_nodes):
                if isinstance(node, ast.NotEq):
                    raise ValueError(
                        "'!=' is not a valid constraint. Use '==' for equality constraints."
                    )
                raise ValueError(
                    f"Unsupported expression syntax '{type(node).__name__}' in constraint."
                )
            if (
                isinstance(node, ast.Name)
                and not in_call_func
                and not in_subscript_value
            ):
                name = node.id
                is_output_var = name.startswith("y") and name[1:].isdigit()
                if not is_output_var and name not in INPUT_AGGREGATES:
                    raise ValueError(
                        f"Unknown variable '{name}'. "
                        f"Use y0, y1, ... for outputs or {list(INPUT_AGGREGATES.keys())} for inputs."
                    )
            if isinstance(node, ast.Tuple) and not in_subscript_slice:
                raise ValueError(
                    "Tuple literals are only supported as multi-dimensional indices in x[i, j]."
                )
            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool) or not isinstance(
                    node.value, (int, float)
                ):
                    raise ValueError(
                        "Constraint constants must be finite real numbers."
                    )
                try:
                    if not math.isfinite(float(node.value)):
                        raise ValueError(
                            "Constraint constants must be finite real numbers."
                        )
                except OverflowError as exc:
                    raise ValueError(
                        "Constraint constants must be finite real numbers."
                    ) from exc
            if isinstance(node, ast.Compare) and (
                len(node.ops) != 1 or len(node.comparators) != 1
            ):
                raise ValueError(
                    "Only single comparisons supported (e.g., 'y0 > 0', not 'y0 > 0 > y1')"
                )
            if isinstance(node, ast.Subscript):
                if not isinstance(node.value, ast.Name) or node.value.id != "x":
                    raise ValueError(
                        "Subscript indexing only supported for 'x' (inputs). "
                        "Use x[i], x[i,j], or x[i,j,k]."
                    )
                self._parse_subscript_indices(node.slice)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fn_name = node.func.id
                if fn_name not in SAFE_FUNCTIONS:
                    raise ValueError(
                        f"Unsafe function '{fn_name}' in constraint. "
                        f"Allowed: {list(SAFE_FUNCTIONS.keys())}"
                    )
                allowed_keywords = {"min", "max"} if fn_name == "clamp" else set()
                seen_kw: set[str] = set()
                for keyword in node.keywords:
                    if keyword.arg not in allowed_keywords:
                        raise ValueError(
                            f"Unsupported keyword '{keyword.arg}' for {fn_name}."
                        )
                    if keyword.arg in seen_kw:
                        raise ValueError(
                            f"Duplicate keyword '{keyword.arg}' for {fn_name}."
                        )
                    seen_kw.add(keyword.arg)
                if fn_name in unary_fns and len(node.args) != 1:
                    raise ValueError(
                        f"Function '{fn_name}' expects 1 argument, got {len(node.args)}."
                    )
                if fn_name in binary_fns and len(node.args) != 2:
                    raise ValueError(
                        f"Function '{fn_name}' expects 2 arguments, got {len(node.args)}."
                    )
                if fn_name == "clamp":
                    if not (1 <= len(node.args) <= 3):
                        raise ValueError(
                            f"Function 'clamp' expects 1 to 3 positional arguments, got {len(node.args)}."
                        )
                    if len(node.args) == 1 and not seen_kw:
                        raise ValueError(
                            "Function 'clamp' requires at least one of 'min' or 'max'."
                        )
                    if (len(node.args) >= 2 and "min" in seen_kw) or (
                        len(node.args) >= 3 and "max" in seen_kw
                    ):
                        raise ValueError(
                            "Function 'clamp' received min/max both positionally and by keyword."
                        )
            elif isinstance(node, ast.Call):
                raise ValueError("Only direct function calls supported (e.g., sin(x))")

            for child in ast.iter_child_nodes(node):
                _check_node(
                    child,
                    depth + 1,
                    in_subscript_slice=(
                        isinstance(node, ast.Subscript) and child is node.slice
                    ),
                    in_call_func=(isinstance(node, ast.Call) and child is node.func),
                    in_subscript_value=(
                        isinstance(node, ast.Subscript) and child is node.value
                    ),
                )

        _check_node(tree, 0)

    def _eval(
        self, node: ast.AST, pred: torch.Tensor, inputs: torch.Tensor | None
    ) -> torch.Tensor:
        """Recursively evaluate AST node."""
        if isinstance(node, ast.Constant):
            return torch.tensor(node.value, device=pred.device, dtype=pred.dtype)
        elif isinstance(node, ast.Name):
            name = node.id
            # Output variable: y0, y1, ...
            if name.startswith("y") and name[1:].isdigit():
                idx = int(name[1:])
                if idx >= pred.shape[1]:
                    raise ValueError(
                        f"Output index {idx} out of range. "
                        f"Model has {pred.shape[1]} outputs."
                    )
                return pred[:, idx]
            # Input aggregate: x_mean, x_sum, ...
            elif name in INPUT_AGGREGATES:
                if inputs is None:
                    raise ValueError(
                        f"Constraint uses '{name}' but inputs not provided."
                    )
                value = INPUT_AGGREGATES[name](inputs)
                if pred.ndim > 2:
                    value = value.reshape(value.shape[0], *([1] * (pred.ndim - 2)))
                return value
            else:
                raise ValueError(
                    f"Unknown variable '{name}'. "
                    f"Use y0, y1, ... for outputs or {list(INPUT_AGGREGATES.keys())} for inputs."
                )
        elif isinstance(node, ast.BinOp):
            left = self._eval(node.left, pred, inputs)
            right = self._eval(node.right, pred, inputs)
            if isinstance(node.op, ast.Add):
                return torch.add(left, right)
            if isinstance(node.op, ast.Sub):
                return torch.sub(left, right)
            if isinstance(node.op, ast.Mult):
                return torch.mul(left, right)
            if isinstance(node.op, ast.Div):
                return torch.div(left, _safe_nonzero_denom(right))
            if isinstance(node.op, ast.Pow):
                return _safe_pow(left, right)
            if isinstance(node.op, ast.Mod):
                return torch.remainder(left, _safe_nonzero_denom(right))
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        elif isinstance(node, ast.UnaryOp):
            operand = self._eval(node.operand, pred, inputs)
            if isinstance(node.op, ast.USub):
                return -operand
            elif isinstance(node.op, ast.UAdd):
                return operand
            else:
                raise ValueError(
                    f"Unsupported unary operator: {type(node.op).__name__}"
                )
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct function calls supported (e.g., sin(x))")
            func_name = node.func.id
            if func_name not in SAFE_FUNCTIONS:
                raise ValueError(f"Unsafe function: {func_name}")
            args = [self._eval(arg, pred, inputs) for arg in node.args]
            kwargs = {
                keyword.arg: self._eval(keyword.value, pred, inputs)
                for keyword in node.keywords
                if keyword.arg is not None
            }
            return SAFE_FUNCTIONS[func_name](*args, **kwargs)
        elif isinstance(node, ast.Compare):
            # Comparison operators: y0 > 0, y0 < 1, y0 >= 0, y0 <= 1
            # Returns penalty (violation amount) when constraint is not satisfied
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError(
                    "Only single comparisons supported (e.g., 'y0 > 0', not 'y0 > 0 > y1')"
                )
            left = self._eval(node.left, pred, inputs)
            right = self._eval(node.comparators[0], pred, inputs)
            op = node.ops[0]

            # Return violation amount (0 if satisfied, positive if violated)
            if isinstance(
                op, (ast.Gt, ast.GtE)
            ):  # y0 > right → penalize if y0 <= right
                return F.relu(right - left)
            elif isinstance(
                op, (ast.Lt, ast.LtE)
            ):  # y0 < right → penalize if y0 >= right
                return F.relu(left - right)
            elif isinstance(op, ast.Eq):  # y0 == right → penalize difference
                return torch.abs(left - right)
            elif isinstance(op, ast.NotEq):  # y0 != right → not useful as constraint
                raise ValueError(
                    "'!=' is not a valid constraint. Use '==' for equality constraints."
                )
            else:
                raise ValueError(
                    f"Unsupported comparison operator: {type(op).__name__}"
                )
        elif isinstance(node, ast.Subscript):
            # Input indexing: x[0], x[0,5], x[0,5,10]
            if not isinstance(node.value, ast.Name) or node.value.id != "x":
                raise ValueError(
                    "Subscript indexing only supported for 'x' (inputs). "
                    "Use x[i], x[i,j], or x[i,j,k]."
                )
            if inputs is None:
                raise ValueError("Constraint uses 'x[...]' but inputs not provided.")

            # Parse indices from the slice
            indices = self._parse_subscript_indices(node.slice)

            # Auto-squeeze channel dimension for single-channel inputs
            # This allows x[i,j] syntax for (B, 1, H, W) inputs instead of x[c,i,j]
            inputs_for_indexing = inputs
            if inputs.ndim >= 3 and inputs.shape[1] == 1:
                inputs_for_indexing = inputs.squeeze(1)  # (B, 1, H, W) → (B, H, W)

            # Validate dimensions match
            # inputs shape: (batch, dim1, ...)
            input_ndim = inputs_for_indexing.ndim - 1  # Exclude batch dimension
            if input_ndim < 1 or len(indices) != input_ndim:
                raise ValueError(
                    f"Input has {input_ndim}D shape (after channel squeeze), but got {len(indices)} indices. "
                    f"Use x[i] for 1D, x[i,j] for 2D, x[i,j,k] for 3D inputs."
                )

            # Extract the value at the specified indices (for entire batch)
            index_tuple: tuple[slice | int, ...] = (slice(None), *indices)
            value = inputs_for_indexing[index_tuple]

            if pred.ndim > 2:
                value = value.reshape(value.shape[0], *([1] * (pred.ndim - 2)))
            return value
        elif isinstance(node, ast.Expression):
            return self._eval(node.body, pred, inputs)
        else:
            raise ValueError(f"Unsupported AST node type: {type(node).__name__}")

    def _parse_subscript_indices(self, slice_node: ast.AST) -> list[int]:
        """Parse subscript indices from AST slice node."""

        def parse_index(node: ast.AST) -> int:
            sign = 1
            if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.USub, ast.UAdd)
            ):
                sign = -1 if isinstance(node.op, ast.USub) else 1
                node = node.operand
            if not isinstance(node, ast.Constant) or type(node.value) is not int:
                raise ValueError("Only constant integer indices supported in x[...].")
            return sign * node.value

        if isinstance(slice_node, (ast.Constant, ast.UnaryOp)):
            # Single index: x[0]
            return [parse_index(slice_node)]
        elif isinstance(slice_node, ast.Tuple):
            # Multiple indices: x[0,5] or x[0,5,10]
            indices = [parse_index(elt) for elt in slice_node.elts]
            if not indices:
                raise ValueError(
                    "Subscript index cannot be empty. Use x[0], x[0,5], or x[0,5,10]."
                )
            return indices
        else:
            raise ValueError(
                f"Unsupported subscript type: {type(slice_node).__name__}. "
                "Use x[0], x[0,5], or x[0,5,10]."
            )

    def forward(
        self, pred: torch.Tensor, inputs: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Compute constraint violation penalty.

        Args:
            pred: Model predictions shaped ``(N,T)`` or ``(N,C,H,W)``
            inputs: Model inputs of shape (N, ...) for input-dependent constraints

        Returns:
            Scalar penalty value
        """
        work_pred = (
            pred.float() if pred.dtype in (torch.float16, torch.bfloat16) else pred
        )
        work_inputs = (
            inputs.float()
            if inputs is not None and inputs.dtype in (torch.float16, torch.bfloat16)
            else inputs
        )
        violation = self._eval(self._tree, work_pred, work_inputs)
        if self.reduction == "mse":
            return (violation**2).mean()
        else:  # mae
            return violation.abs().mean()

    def __repr__(self) -> str:
        return (
            f"ExpressionConstraint('{self.expression}', reduction='{self.reduction}')"
        )


class FileConstraint(nn.Module):
    """
    Load constraint function from Python file.

    The file must define a function `constraint(pred, inputs=None)` that
    returns per-sample violation values.

    Example file (my_constraint.py):
        import torch

        def constraint(pred, inputs=None):
            # Monotonicity: y0 < y1 < y2
            diffs = pred[:, 1:] - pred[:, :-1]
            return torch.relu(-diffs).sum(dim=1)

    Usage:
        >>> constraint = FileConstraint("my_constraint.py")
        >>> penalty = constraint(predictions, inputs)
    """

    def __init__(self, file_path: str, reduction: str = "mse"):
        """
        Args:
            file_path: Path to Python file containing constraint function
            reduction: How to reduce violations - 'mse' or 'mae'
        """
        super().__init__()
        if reduction not in {"mse", "mae"}:
            raise ValueError("Constraint reduction must be 'mse' or 'mae'.")
        self.file_path = file_path
        self.reduction = reduction

        # Load module from file using a unique ephemeral name to avoid sys.modules leaks
        module_name = f"_wavedl_constraint_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Could not load constraint file: {file_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
            if not callable(getattr(module, "constraint", None)):
                raise ValueError(
                    f"Constraint file must define 'constraint(pred, inputs)' function: {file_path}"
                )
        finally:
            sys.modules.pop(module_name, None)

        self._constraint_fn = module.constraint

    def forward(
        self, pred: torch.Tensor, inputs: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Evaluate constraint from loaded function."""
        work_pred = (
            pred.float() if pred.dtype in (torch.float16, torch.bfloat16) else pred
        )
        work_inputs = (
            inputs.float()
            if inputs is not None and inputs.dtype in (torch.float16, torch.bfloat16)
            else inputs
        )
        violation = self._constraint_fn(work_pred, work_inputs)
        if self.reduction == "mse":
            return (violation**2).mean()
        else:
            return violation.abs().mean()

    def __repr__(self) -> str:
        return f"FileConstraint('{self.file_path}')"


# ==============================================================================
# COMBINED LOSS WRAPPER
# ==============================================================================
class PhysicsConstrainedLoss(nn.Module):
    """
    Combine base loss with constraint penalties.

    Total Loss = Base Loss + Σ(weight_i × constraint_i)

    Constraints are evaluated in **physical space** (denormalized) while
    the base loss is computed in normalized space for stable training.

    Example:
        >>> base_loss = nn.MSELoss()
        >>> constraints = [ExpressionConstraint("y0 - y1*y2")]
        >>> criterion = PhysicsConstrainedLoss(
        ...     base_loss,
        ...     constraints,
        ...     weights=[0.1],
        ...     output_mean=[10, 5, 50],
        ...     output_std=[2, 1, 10],
        ... )
        >>> loss = criterion(pred, target, inputs)
    """

    output_mean: torch.Tensor | None
    output_mean_residual: torch.Tensor | None
    output_std: torch.Tensor | None

    def __init__(
        self,
        base_loss: nn.Module,
        constraints: list[nn.Module] | None = None,
        weights: list[float] | None = None,
        output_mean: torch.Tensor | list[float] | None = None,
        output_std: torch.Tensor | list[float] | None = None,
    ):
        """
        Args:
            base_loss: Base loss function (e.g., MSELoss)
            constraints: List of constraint modules
            weights: Weight for each constraint. If shorter than constraints,
                     last weight is repeated.
            output_mean: Per-target/channel means. Shape ``(T,)`` or ``(C,1,1)``.
            output_std: Per-target/channel scales. Shape ``(T,)`` or ``(C,1,1)``.
        """
        super().__init__()
        self.base_loss = base_loss
        self.constraints = nn.ModuleList(constraints or [])
        self.weights = [0.1] if weights is None else list(weights)
        if not self.weights or any(
            isinstance(weight, bool) or not math.isfinite(weight) or weight < 0
            for weight in self.weights
        ):
            raise ValueError(
                "Constraint weights must be finite, non-negative, and non-empty."
            )
        if (output_mean is None) != (output_std is None):
            raise ValueError("Provide both output_mean and output_std together.")

        # Store scaler as buffers (moves to correct device automatically).
        # Also keep CPU float64 copies outside registered buffers so float64
        # predictions keep full precision without breaking MPS (.to("mps")).
        self._output_mean_f64: torch.Tensor | None = None
        self._output_std_f64: torch.Tensor | None = None
        if output_mean is not None:
            mean64 = torch.as_tensor(
                output_mean, dtype=torch.float64, device="cpu"
            ).detach()
            std64 = torch.as_tensor(
                output_std, dtype=torch.float64, device="cpu"
            ).detach()
            if mean64.numel() == 0 or not torch.isfinite(mean64).all():
                raise ValueError("output_mean must contain finite real values.")
            if (
                std64.numel() == 0
                or not torch.isfinite(std64).all()
                or not (std64 > 0).all()
            ):
                raise ValueError(
                    "output_std must contain strictly positive finite real values."
                )
            if mean64.shape != std64.shape:
                raise ValueError(
                    f"output_mean shape {tuple(mean64.shape)} must match "
                    f"output_std shape {tuple(std64.shape)}."
                )
            mean32 = mean64.float()
            # Retain the rounding residual before moving to devices (including
            # MPS) that do not support float64. Add the residual to the small
            # standardized contribution before adding the large physical mean.
            self._output_mean_f64 = mean64
            self._output_std_f64 = std64
            self.register_buffer("output_mean", mean32)
            self.register_buffer("output_mean_residual", (mean64 - mean32).float())
            self.register_buffer("output_std", std64.float())
        else:
            self.register_buffer("output_mean", None)
            self.register_buffer("output_mean_residual", None)
            self.register_buffer("output_std", None)

    def _denormalize(self, pred: torch.Tensor) -> torch.Tensor:
        """Convert normalized predictions to physical values."""
        work_pred = (
            pred.float() if pred.dtype in (torch.float16, torch.bfloat16) else pred
        )
        if (
            self.output_mean is None
            or self.output_std is None
            or self.output_mean_residual is None
        ):
            return work_pred
        if (
            work_pred.dtype == torch.float64
            and self._output_mean_f64 is not None
            and self._output_std_f64 is not None
        ):
            output_mean = self._output_mean_f64.to(
                device=work_pred.device, dtype=torch.float64
            )
            output_std = self._output_std_f64.to(
                device=work_pred.device, dtype=torch.float64
            )
            if work_pred.ndim > 2 and output_mean.ndim == 1:
                shape = (1, -1, *([1] * (work_pred.ndim - 2)))
                output_mean = output_mean.reshape(shape)
                output_std = output_std.reshape(shape)
            elif output_mean.ndim == work_pred.ndim - 1:
                output_mean = output_mean.unsqueeze(0)
                output_std = output_std.unsqueeze(0)
            return work_pred * output_std + output_mean
        output_mean = self.output_mean.to(
            device=work_pred.device, dtype=work_pred.dtype
        )
        output_residual = self.output_mean_residual.to(
            device=work_pred.device, dtype=work_pred.dtype
        )
        output_std = self.output_std.to(device=work_pred.device, dtype=work_pred.dtype)
        # Legacy/custom scalers commonly store channel statistics as (C,).
        # Reshape them for channels-first dense fields; vector behavior is
        # unchanged. SpatialTargetScaler already stores (C,1,1), which also
        # broadcasts correctly after the optional batch dimension below.
        if work_pred.ndim > 2 and output_mean.ndim == 1:
            shape = (1, -1, *([1] * (work_pred.ndim - 2)))
            output_mean = output_mean.reshape(shape)
            output_residual = output_residual.reshape(shape)
            output_std = output_std.reshape(shape)
        elif output_mean.ndim == work_pred.ndim - 1:
            output_mean = output_mean.unsqueeze(0)
            output_residual = output_residual.unsqueeze(0)
            output_std = output_std.unsqueeze(0)
        return (work_pred * output_std + output_residual) + output_mean

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute combined loss.

        Args:
            pred: Model predictions (normalized)
            target: Ground truth targets (normalized)
            inputs: Model inputs (for input-dependent constraints)

        Returns:
            Combined loss value
        """
        # Base loss in normalized space (stable gradients)
        loss = self.base_loss(pred, target)

        # Denormalize for constraint evaluation (physical units)
        pred_physical = self._denormalize(pred)

        for i, constraint in enumerate(self.constraints):
            weight = self.weights[i] if i < len(self.weights) else self.weights[-1]
            if weight == 0:
                continue
            penalty = constraint(pred_physical, inputs)
            loss = loss + weight * penalty

        return loss

    def __repr__(self) -> str:
        has_scaler = self.output_mean is not None
        return f"PhysicsConstrainedLoss(base={self.base_loss}, constraints={len(self.constraints)}, denormalize={has_scaler})"


# ==============================================================================
# FACTORY FUNCTIONS
# ==============================================================================
def build_constraints(
    expressions: list[str] | None = None,
    file_path: str | None = None,
    reduction: str = "mse",
) -> list[nn.Module]:
    """
    Build soft constraint modules from CLI arguments.

    Args:
        expressions: Expression constraints (e.g., ["y0 - y1*y2", "y0 > 0"])
        file_path: Path to Python constraint file
        reduction: Reduction mode for penalties

    Returns:
        List of constraint modules
    """
    constraints: list[nn.Module] = []

    for expr in expressions or []:
        constraints.append(ExpressionConstraint(expr, reduction))

    if file_path:
        constraints.append(FileConstraint(file_path, reduction))

    return constraints
