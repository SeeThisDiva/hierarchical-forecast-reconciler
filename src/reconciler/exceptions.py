"""Typed exceptions for the hierarchical forecast reconciliation engine."""

from __future__ import annotations


class ReconcilerError(Exception):
    """Base exception for all reconciler errors."""


class CoherenceError(ReconcilerError):
    """Raised when hierarchical summing coherence ||y - S @ b||_inf exceeds tolerance."""


class TemporalLeakageError(ReconcilerError):
    """Raised when temporal split ordering or residual separation is violated."""


class NumericalInstabilityError(ReconcilerError):
    """Raised when a covariance matrix or linear system is singular, non-SPD, or non-finite."""


class ConfigurationError(ReconcilerError):
    """Raised when configuration values or files fail validation."""
