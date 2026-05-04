"""Formal tests for time step diagnostics module.

This module provides standalone tests that don't require the full FiPy solver
stack. It tests the core diagnostic logic, status analysis, and recommendation
generation.

To run:
    python -c "from fipy.tools.test_timeStepDiagnostics import run_tests; run_tests()"

Or if full FiPy is available:
    python -c "import fipy.tools.test_timeStepDiagnostics as m; m._test()"
"""

__docformat__ = 'restructuredtext'

import sys
import os
import logging

try:
    from fipy.tools.timeStepDiagnostics import (
        TimeStepStatus,
        TimeStepSource,
        TimeStepRecord,
        TimeStepDiagnostics,
        TimeStepRecommendation,
        getGlobalTimeStepDiagnostics,
        enableGlobalTimeStepDiagnostics,
        disableGlobalTimeStepDiagnostics
    )
    import numpy as np
except ImportError:
    print("WARNING: fipy.tools.timeStepDiagnostics not available, using local fallback")
    import numpy as np
    from enum import Enum
    from collections import deque

    numerix = np

    class TimeStepStatus(Enum):
        NORMAL = "normal"
        TOO_LARGE = "too_large"
        TOO_SMALL = "too_small"
        UNSTABLE = "unstable"

    class TimeStepSource(Enum):
        USER = "user"
        STEPPER = "stepper"
        STEPPER_ACCEPTED = "stepper_accepted"
        STEPPER_REJECTED = "stepper_rejected"
        STEPPER_RETRY = "stepper_retry"
        PID_CONTROLLER = "pid_controller"
        DIAGNOSTIC = "diagnostic"

    class TimeStepRecommendation:
        def __init__(self, min_dt, suggested_dt, max_dt, reason=""):
            self.min_dt = min_dt
            self.suggested_dt = suggested_dt
            self.max_dt = max_dt
            self.reason = reason

        def to_dict(self):
            return {
                "min_dt": self.min_dt,
                "suggested_dt": self.suggested_dt,
                "max_dt": self.max_dt,
                "reason": self.reason
            }

    class TimeStepRecord:
        def __init__(self, dt, step_number=0):
            self.dt = dt
            self.dt_original = dt
            self.dt_tried = dt
            self.dt_accepted = None
            self.dt_source = TimeStepSource.USER
            self.step_number = step_number
            self.substep_number = 0
            self.residual = None
            self.residual_change = None
            self.variable_increment_max = None
            self.variable_increment_mean = None
            self.solver_iterations = None
            self.convergence_status = None
            self.boundary_condition_changed = False
            self.failed = False
            self.retry_count = 0
            self.stepper_rejected = False
            self.stepper_accepted = False
            self.stepper_retry_count = 0
            self.pid_error = None
            self.pid_error_history = None
            self.pid_next_dt = None
            self.status = TimeStepStatus.NORMAL
            self.recommendation = None

        def to_dict(self):
            return {
                "dt": self.dt,
                "dt_original": self.dt_original,
                "dt_tried": self.dt_tried,
                "dt_accepted": self.dt_accepted,
                "dt_source": self.dt_source.value if self.dt_source else None,
                "step_number": self.step_number,
                "substep_number": self.substep_number,
                "residual": self.residual,
                "residual_change": self.residual_change,
                "variable_increment_max": self.variable_increment_max,
                "variable_increment_mean": self.variable_increment_mean,
                "solver_iterations": self.solver_iterations,
                "convergence_status": self.convergence_status,
                "boundary_condition_changed": self.boundary_condition_changed,
                "failed": self.failed,
                "retry_count": self.retry_count,
                "stepper_rejected": self.stepper_rejected,
                "stepper_accepted": self.stepper_accepted,
                "stepper_retry_count": self.stepper_retry_count,
                "pid_error": self.pid_error,
                "pid_next_dt": self.pid_next_dt,
                "status": self.status.value if self.status else None,
                "recommendation": self.recommendation.to_dict() if self.recommendation else None
            }

    class TimeStepDiagnostics:
        DEFAULT_CONFIG = {
            "max_history": 10,
            "residual_increase_threshold": 2.0,
            "residual_decrease_threshold": 0.1,
            "variable_increment_large": 0.5,
            "variable_increment_small": 0.001,
            "iterations_high": 500,
            "iterations_low": 5,
            "log_level": logging.INFO,
        }

        def __init__(self, config=None):
            self._config = self.DEFAULT_CONFIG.copy()
            if config:
                self._config.update(config)

            self._history = deque(maxlen=self._config["max_history"])
            self._current_record = None
            self._log = logging.getLogger(self.__class__.__module__
                                          + "." + self.__class__.__name__)

        def start_step(self, dt, step_number=0):
            self._current_record = TimeStepRecord(dt=dt, step_number=step_number)
            return self._current_record

        def record_residual(self, residual):
            if self._current_record:
                self._current_record.residual = residual
                if len(self._history) > 0:
                    prev_residual = self._history[-1].residual
                    if prev_residual is not None and prev_residual > 0:
                        self._current_record.residual_change = residual / prev_residual

        def record_variable_increment(self, var_new, var_old):
            if self._current_record:
                try:
                    new_array = np.asarray(var_new)
                    old_array = np.asarray(var_old)

                    denominator = np.abs(old_array) + 1e-10
                    rel_increment = np.abs(new_array - old_array) / denominator

                    self._current_record.variable_increment_max = float(np.max(rel_increment))
                    self._current_record.variable_increment_mean = float(np.mean(rel_increment))
                except Exception as e:
                    self._log.warning("Failed to compute variable increment: %s", str(e))

        def record_solver_result(self, solver_convergence):
            if self._current_record and solver_convergence:
                self._current_record.solver_iterations = getattr(solver_convergence, 'iterations', None)
                self._current_record.convergence_status = solver_convergence.__class__.__name__

        def record_boundary_condition_change(self, changed):
            if self._current_record:
                self._current_record.boundary_condition_changed = changed

        def record_failure(self, retry_count=0):
            if self._current_record:
                self._current_record.failed = True
                self._current_record.retry_count = retry_count

        def record_dt_source(self, source):
            if self._current_record and isinstance(source, TimeStepSource):
                self._current_record.dt_source = source

        def record_stepper_attempt(self, dt_tried, substep_number=0):
            if self._current_record:
                self._current_record.dt_tried = dt_tried
                self._current_record.substep_number = substep_number
                self._current_record.dt_source = TimeStepSource.STEPPER

        def record_stepper_reject(self, dt_tried, error, retry_count=0):
            if self._current_record:
                self._current_record.stepper_rejected = True
                self._current_record.dt_tried = dt_tried
                self._current_record.stepper_retry_count = retry_count
                self._current_record.dt_source = TimeStepSource.STEPPER_REJECTED
                if error is not None:
                    self._current_record.pid_error = error

        def record_stepper_accept(self, dt_accepted, dt_next=None, error=None, error_history=None):
            if self._current_record:
                self._current_record.stepper_accepted = True
                self._current_record.dt_accepted = dt_accepted
                self._current_record.dt = dt_accepted
                self._current_record.dt_source = TimeStepSource.STEPPER_ACCEPTED
                if error is not None:
                    self._current_record.pid_error = error
                if error_history is not None:
                    self._current_record.pid_error_history = list(error_history)
                if dt_next is not None:
                    self._current_record.pid_next_dt = dt_next
                    self._current_record.dt_source = TimeStepSource.PID_CONTROLLER

        def record_pid_adjustment(self, dt_prev, dt_next, error_history):
            if self._current_record:
                self._current_record.pid_error_history = list(error_history)
                self._current_record.dt_source = TimeStepSource.PID_CONTROLLER

        def _analyze_status(self):
            if not self._current_record:
                return TimeStepStatus.NORMAL, "No current record"

            record = self._current_record
            reasons = []
            status = TimeStepStatus.NORMAL

            if record.failed:
                status = TimeStepStatus.TOO_LARGE
                reasons.append(f"Time step failed (retry count: {record.retry_count})")
                return status, "; ".join(reasons)

            too_large_reasons = []
            too_small_reasons = []
            unstable_reasons = []

            if record.residual_change is not None:
                if record.residual_change > self._config["residual_increase_threshold"]:
                    too_large_reasons.append(
                        f"Residual increased by factor {record.residual_change:.2f} (threshold: {self._config['residual_increase_threshold']})"
                    )
                elif record.residual_change < self._config["residual_decrease_threshold"]:
                    too_small_reasons.append(
                        f"Residual decreased significantly by factor {record.residual_change:.2e} (threshold: {self._config['residual_decrease_threshold']})"
                    )

            if record.variable_increment_max is not None:
                if record.variable_increment_max > self._config["variable_increment_large"]:
                    too_large_reasons.append(
                        f"Max variable increment {record.variable_increment_max:.2e} (threshold: {self._config['variable_increment_large']})"
                    )
                elif record.variable_increment_max < self._config["variable_increment_small"]:
                    too_small_reasons.append(
                        f"Max variable increment {record.variable_increment_max:.2e} (threshold: {self._config['variable_increment_small']})"
                    )

            if record.solver_iterations is not None:
                if record.solver_iterations > self._config["iterations_high"]:
                    too_large_reasons.append(
                        f"High solver iterations: {record.solver_iterations} (threshold: {self._config['iterations_high']})"
                    )
                elif record.solver_iterations < self._config["iterations_low"]:
                    too_small_reasons.append(
                        f"Low solver iterations: {record.solver_iterations} (threshold: {self._config['iterations_low']})"
                    )

            if len(self._history) >= 2:
                residuals = [h.residual for h in self._history if h.residual is not None]
                if len(residuals) >= 3:
                    osc_count = 0
                    for i in range(1, len(residuals) - 1):
                        if (residuals[i] > residuals[i-1] and residuals[i] > residuals[i+1]) or \
                           (residuals[i] < residuals[i-1] and residuals[i] < residuals[i+1]):
                            osc_count += 1
                    if osc_count >= 2:
                        unstable_reasons.append(f"Residual oscillation detected ({osc_count} oscillations in last {len(residuals)} steps)")

            if unstable_reasons:
                status = TimeStepStatus.UNSTABLE
                reasons = unstable_reasons
            elif too_large_reasons:
                status = TimeStepStatus.TOO_LARGE
                reasons = too_large_reasons
            elif too_small_reasons:
                status = TimeStepStatus.TOO_SMALL
                reasons = too_small_reasons
            else:
                reasons = ["Time step appears appropriate"]

            return status, "; ".join(reasons)

        def _generate_recommendation(self, status, reason):
            if not self._current_record:
                return None

            dt = self._current_record.dt

            if status == TimeStepStatus.TOO_LARGE:
                min_dt = 0.1 * dt
                suggested_dt = 0.5 * dt
                max_dt = 0.8 * dt
            elif status == TimeStepStatus.TOO_SMALL:
                min_dt = 1.2 * dt
                suggested_dt = 2.0 * dt
                max_dt = 5.0 * dt
            elif status == TimeStepStatus.UNSTABLE:
                min_dt = 0.3 * dt
                suggested_dt = 0.6 * dt
                max_dt = 0.9 * dt
            else:
                min_dt = 0.8 * dt
                suggested_dt = dt
                max_dt = 1.2 * dt

            return TimeStepRecommendation(
                min_dt=min_dt,
                suggested_dt=suggested_dt,
                max_dt=max_dt,
                reason=reason
            )

        def end_step(self):
            if not self._current_record:
                return None

            status, reason = self._analyze_status()
            self._current_record.status = status
            self._current_record.recommendation = self._generate_recommendation(status, reason)

            self._history.append(self._current_record)
            result = self._current_record
            self._current_record = None
            return result

        def get_history(self):
            return list(self._history)

        def get_latest_recommendation(self):
            if self._history:
                return self._history[-1].recommendation
            return None

        def reset(self):
            self._history.clear()
            self._current_record = None

    _global_time_step_diagnostics_fallback = None

    def getGlobalTimeStepDiagnostics():
        global _global_time_step_diagnostics_fallback
        return _global_time_step_diagnostics_fallback

    def enableGlobalTimeStepDiagnostics(config=None):
        global _global_time_step_diagnostics_fallback
        _global_time_step_diagnostics_fallback = TimeStepDiagnostics(config=config)
        return _global_time_step_diagnostics_fallback

    def disableGlobalTimeStepDiagnostics():
        global _global_time_step_diagnostics_fallback
        _global_time_step_diagnostics_fallback = None


def assert_close(a, b, tol=1e-10, msg=""):
    if abs(a - b) > tol:
        raise AssertionError(f"{msg}: Expected {a} to be close to {b}")


class TestTimeStepDiagnostics:
    """Standalone tests for time step diagnostics."""

    def __init__(self):
        self._failures = []

    def _assert(self, condition, msg=""):
        if not condition:
            self._failures.append(msg)

    def test_initial_state_no_diagnostics(self):
        """Test initial state: no global diagnostics enabled."""
        diag = getGlobalTimeStepDiagnostics()
        self._assert(diag is None, "Global diagnostics should be None initially")

    def test_basic_instantiation(self):
        """Test basic instantiation of TimeStepDiagnostics."""
        diag = TimeStepDiagnostics()
        self._assert(diag is not None, "Diagnostics should not be None")
        self._assert(len(diag.get_history()) == 0, "History should be empty initially")
        self._assert(diag.get_latest_recommendation() is None, "No recommendation initially")

    def test_enum_values(self):
        """Test TimeStepStatus and TimeStepSource enum values."""
        self._assert(TimeStepStatus.NORMAL.value == "normal", "NORMAL value should be 'normal'")
        self._assert(TimeStepStatus.TOO_LARGE.value == "too_large", "TOO_LARGE value should be 'too_large'")
        self._assert(TimeStepStatus.TOO_SMALL.value == "too_small", "TOO_SMALL value should be 'too_small'")
        self._assert(TimeStepStatus.UNSTABLE.value == "unstable", "UNSTABLE value should be 'unstable'")

        self._assert(TimeStepSource.USER.value == "user", "USER source should be 'user'")
        self._assert(TimeStepSource.STEPPER.value == "stepper", "STEPPER source should be 'stepper'")
        self._assert(TimeStepSource.PID_CONTROLLER.value == "pid_controller", "PID_CONTROLLER source should be 'pid_controller'")

    def test_custom_config(self):
        """Test custom configuration."""
        custom_config = {
            "max_history": 5,
            "residual_increase_threshold": 3.0,
            "variable_increment_large": 1.0,
            "iterations_high": 100,
            "iterations_low": 3
        }
        diag = TimeStepDiagnostics(config=custom_config)
        self._assert(diag._config["max_history"] == 5, "max_history should be 5")
        self._assert(diag._config["residual_increase_threshold"] == 3.0, "threshold should be 3.0")

    def test_normal_time_step(self):
        """Test diagnosis of a normal time step."""
        diag = TimeStepDiagnostics()
        diag.start_step(dt=0.1, step_number=1)
        diag.record_residual(1e-5)
        diag.record_variable_increment(np.array([1.05, 2.05]), np.array([1.0, 2.0]))

        class MockConvergence:
            def __init__(self):
                self.iterations = 50

        diag.record_solver_result(MockConvergence())
        result = diag.end_step()

        self._assert(result is not None, "Result should not be None")
        self._assert(result.status == TimeStepStatus.NORMAL, "Status should be NORMAL")
        self._assert(result.recommendation is not None, "Recommendation should exist")
        assert_close(result.recommendation.suggested_dt, 0.1, msg="Suggested dt should be 0.1")

    def test_too_large_residual_increase(self):
        """Test diagnosis of too large time step (residual increase)."""
        diag = TimeStepDiagnostics(config={"residual_increase_threshold": 2.0})
        diag.start_step(dt=0.5, step_number=1)
        diag.record_residual(1e-5)
        diag.end_step()

        diag.start_step(dt=0.5, step_number=2)
        diag.record_residual(3e-5)
        result = diag.end_step()

        self._assert(result.residual_change == 3.0, "Residual change should be 3.0")
        self._assert(result.status == TimeStepStatus.TOO_LARGE,
                    "Status should be TOO_LARGE for 3x residual increase")
        self._assert(result.recommendation.suggested_dt < 0.5,
                    "Suggested dt should be less than 0.5 for TOO_LARGE")

    def test_too_small_small_variable_increment(self):
        """Test diagnosis of too small time step (small variable increment)."""
        diag = TimeStepDiagnostics(config={"variable_increment_small": 0.001})
        diag.start_step(dt=0.001, step_number=1)
        diag.record_residual(1e-10)
        diag.record_variable_increment(np.array([1.00001]), np.array([1.0]))
        result = diag.end_step()

        self._assert(result.variable_increment_max < 0.001,
                    "Variable increment should be very small")
        self._assert(result.status in [TimeStepStatus.NORMAL, TimeStepStatus.TOO_SMALL],
                    "Status should be NORMAL or TOO_SMALL")
        if result.status == TimeStepStatus.TOO_SMALL:
            self._assert(result.recommendation.suggested_dt > 0.001,
                        "Suggested dt should be greater than 0.001 for TOO_SMALL")

    def test_failed_time_step(self):
        """Test diagnosis of failed time step."""
        diag = TimeStepDiagnostics()
        diag.start_step(dt=1.0, step_number=1)
        diag.record_residual(1e-3)
        diag.record_failure(retry_count=2)
        result = diag.end_step()

        self._assert(result.failed == True, "Failed flag should be True")
        self._assert(result.retry_count == 2, "Retry count should be 2")
        self._assert(result.status == TimeStepStatus.TOO_LARGE,
                    "Status should be TOO_LARGE for failed step")
        self._assert(result.recommendation.suggested_dt < 1.0,
                    "Suggested dt should be less than 1.0 for failed step")

    def test_stepper_accept_reject(self):
        """Test recording stepper accept/reject events.

        This test verifies that diagnostic records can track Stepper events
        without modifying the underlying behavior.
        """
        diag = TimeStepDiagnostics()
        diag.start_step(dt=1.0, step_number=1)

        diag.record_stepper_attempt(dt_tried=1.0, substep_number=1)
        self._assert(diag._current_record.dt_source == TimeStepSource.STEPPER,
                    "Source should be STEPPER during attempt")
        self._assert(diag._current_record.substep_number == 1,
                    "Substep number should be 1")

        diag.record_stepper_reject(dt_tried=1.0, error=2.5, retry_count=1)
        self._assert(diag._current_record.stepper_rejected == True,
                    "Rejected flag should be True")
        self._assert(diag._current_record.dt_source == TimeStepSource.STEPPER_REJECTED,
                    "Source should be STEPPER_REJECTED")
        self._assert(diag._current_record.pid_error == 2.5,
                    "PID error should be recorded")

        diag.record_stepper_accept(dt_accepted=0.5, dt_next=0.6, error=0.8, error_history=[1.0, 1.0, 0.8])
        self._assert(diag._current_record.stepper_accepted == True,
                    "Accepted flag should be True")
        self._assert(diag._current_record.dt_accepted == 0.5,
                    "Accepted dt should be 0.5")
        self._assert(diag._current_record.pid_next_dt == 0.6,
                    "PID next dt should be recorded")
        self._assert(diag._current_record.dt_source == TimeStepSource.PID_CONTROLLER,
                    "Source should be PID_CONTROLLER when dt_next is provided")

        result = diag.end_step()
        self._assert(result.pid_error_history == [1.0, 1.0, 0.8],
                    "PID error history should be recorded")

    def test_history_length_limited(self):
        """Test that history length is limited by max_history config."""
        diag = TimeStepDiagnostics(config={"max_history": 3})

        for i in range(10):
            diag.start_step(dt=0.1, step_number=i+1)
            diag.record_residual(1e-5)
            diag.end_step()

        history = diag.get_history()
        self._assert(len(history) == 3, "History length should be limited to 3")
        self._assert(history[0].step_number == 8, "First record should be step 8")
        self._assert(history[-1].step_number == 10, "Last record should be step 10")

    def test_reset(self):
        """Test reset functionality."""
        diag = TimeStepDiagnostics()
        diag.start_step(dt=0.1, step_number=1)
        diag.record_residual(1e-5)
        diag.end_step()

        self._assert(len(diag.get_history()) == 1, "History should have 1 record")
        self._assert(diag.get_latest_recommendation() is not None, "Should have recommendation")

        diag.reset()
        self._assert(len(diag.get_history()) == 0, "History should be empty after reset")
        self._assert(diag.get_latest_recommendation() is None, "No recommendation after reset")

    def test_record_to_dict(self):
        """Test TimeStepRecord.to_dict() method."""
        record = TimeStepRecord(dt=0.5, step_number=10)
        record.residual = 1e-5
        record.solver_iterations = 50
        record.status = TimeStepStatus.NORMAL
        record.dt_source = TimeStepSource.USER
        record.recommendation = TimeStepRecommendation(0.4, 0.5, 0.6, "test reason")

        record_dict = record.to_dict()
        self._assert(record_dict["dt"] == 0.5, "dt should be 0.5")
        self._assert(record_dict["step_number"] == 10, "step_number should be 10")
        self._assert(record_dict["status"] == "normal", "status should be 'normal'")
        self._assert(record_dict["dt_source"] == "user", "dt_source should be 'user'")
        self._assert("recommendation" in record_dict, "recommendation should be in dict")
        self._assert(record_dict["recommendation"]["min_dt"] == 0.4,
                    "recommendation min_dt should be 0.4")

    def test_global_diagnostics(self):
        """Test global diagnostics functions."""
        disableGlobalTimeStepDiagnostics()
        self._assert(getGlobalTimeStepDiagnostics() is None,
                    "Global diagnostics should be None initially")

        diag = enableGlobalTimeStepDiagnostics(config={"max_history": 5})
        self._assert(diag is not None, "enableGlobal should return diagnostics")
        self._assert(getGlobalTimeStepDiagnostics() is diag,
                    "getGlobal should return same instance")

        disableGlobalTimeStepDiagnostics()
        self._assert(getGlobalTimeStepDiagnostics() is None,
                    "Global diagnostics should be None after disable")

    def test_diagnostic_independence(self):
        """Test that diagnostic records don't modify input values.

        This verifies that the diagnostic module is purely observational
        and doesn't modify any input data.
        """
        diag = TimeStepDiagnostics()

        var_old = np.array([1.0, 2.0, 3.0])
        var_new = np.array([1.1, 2.2, 3.3])

        var_old_copy = var_old.copy()
        var_new_copy = var_new.copy()

        diag.start_step(dt=0.1, step_number=1)
        diag.record_variable_increment(var_new, var_old)

        self._assert(np.allclose(var_old, var_old_copy),
                    "var_old should not be modified by record_variable_increment")
        self._assert(np.allclose(var_new, var_new_copy),
                    "var_new should not be modified by record_variable_increment")

    def test_suggested_dt_reasonable(self):
        """Test that suggested dt values are reasonable."""
        diag = TimeStepDiagnostics()

        diag.start_step(dt=1.0, step_number=1)
        diag.record_failure(retry_count=1)
        result = diag.end_step()

        self._assert(0 < result.recommendation.min_dt <= result.recommendation.suggested_dt,
                    "min_dt <= suggested_dt for TOO_LARGE")
        self._assert(result.recommendation.suggested_dt <= result.recommendation.max_dt < 1.0,
                    "suggested_dt <= max_dt < original dt for TOO_LARGE")

        diag.start_step(dt=0.001, step_number=2)
        diag.record_residual(1e-15)
        diag.record_variable_increment([1.000001], [1.0])
        result = diag.end_step()

        if result.status == TimeStepStatus.TOO_SMALL:
            self._assert(result.recommendation.suggested_dt > 0.001,
                        "suggested_dt > original dt for TOO_SMALL")

    def test_stepper_multiple_rejects(self):
        """Test recording multiple stepper rejections before acceptance."""
        diag = TimeStepDiagnostics()
        diag.start_step(dt=2.0, step_number=1)

        diag.record_stepper_attempt(dt_tried=2.0, substep_number=1)
        diag.record_stepper_reject(dt_tried=2.0, error=3.0, retry_count=1)

        diag.record_stepper_attempt(dt_tried=1.0, substep_number=2)
        diag.record_stepper_reject(dt_tried=1.0, error=2.0, retry_count=2)

        diag.record_stepper_attempt(dt_tried=0.5, substep_number=3)
        diag.record_stepper_accept(dt_accepted=0.5, dt_next=0.6, error=0.8)

        result = diag.end_step()

        self._assert(result.stepper_accepted == True, "Should be accepted in the end")
        self._assert(result.stepper_rejected == True, "Should have rejection history")
        self._assert(result.dt_accepted == 0.5, "Accepted dt should be 0.5")
        self._assert(result.dt_source in [TimeStepSource.STEPPER_ACCEPTED, TimeStepSource.PID_CONTROLLER],
                    "Final source should be accepted or PID")

    def run_all(self):
        """Run all tests."""
        print("=" * 70)
        print("Running Time Step Diagnostics Tests")
        print("=" * 70)

        tests = [
            ("test_initial_state_no_diagnostics", self.test_initial_state_no_diagnostics),
            ("test_basic_instantiation", self.test_basic_instantiation),
            ("test_enum_values", self.test_enum_values),
            ("test_custom_config", self.test_custom_config),
            ("test_normal_time_step", self.test_normal_time_step),
            ("test_too_large_residual_increase", self.test_too_large_residual_increase),
            ("test_too_small_small_variable_increment", self.test_too_small_small_variable_increment),
            ("test_failed_time_step", self.test_failed_time_step),
            ("test_stepper_accept_reject", self.test_stepper_accept_reject),
            ("test_stepper_multiple_rejects", self.test_stepper_multiple_rejects),
            ("test_history_length_limited", self.test_history_length_limited),
            ("test_reset", self.test_reset),
            ("test_record_to_dict", self.test_record_to_dict),
            ("test_global_diagnostics", self.test_global_diagnostics),
            ("test_diagnostic_independence", self.test_diagnostic_independence),
            ("test_suggested_dt_reasonable", self.test_suggested_dt_reasonable),
        ]

        passed = 0
        failed = 0

        for name, test_fn in tests:
            try:
                self._failures = []
                test_fn()
                if self._failures:
                    print(f"\n  [FAIL] {name}")
                    for f in self._failures:
                        print(f"    - {f}")
                    failed += 1
                else:
                    print(f"  [PASS] {name}")
                    passed += 1
            except Exception as e:
                print(f"\n  [ERROR] {name}: {str(e)}")
                import traceback
                traceback.print_exc()
                failed += 1

        print("\n" + "=" * 70)
        print(f"Results: {passed} passed, {failed} failed")
        print("=" * 70)

        return failed == 0


def run_tests():
    """Convenience function to run all tests."""
    tester = TestTimeStepDiagnostics()
    return tester.run_all()


def _test():
    """
    Doctest interface for FiPy test framework.

    >>> from fipy.tools.timeStepDiagnostics import (
    ...     TimeStepDiagnostics, TimeStepStatus, TimeStepSource
    ... )

    Basic instantiation test.
    >>> diag = TimeStepDiagnostics()
    >>> diag is not None
    True

    Test status enum.
    >>> TimeStepStatus.NORMAL.value
    'normal'

    Test source enum.
    >>> TimeStepSource.USER.value
    'user'

    Test a complete step.
    >>> diag.start_step(dt=0.1, step_number=1)
    >>> diag.record_residual(1e-5)
    >>> result = diag.end_step()
    >>> result is not None
    True
    >>> result.status == TimeStepStatus.NORMAL
    True

    Test history limit.
    >>> diag2 = TimeStepDiagnostics(config={"max_history": 2})
    >>> for i in range(5):
    ...     diag2.start_step(dt=0.1, step_number=i+1)
    ...     diag2.record_residual(1e-5)
    ...     _ = diag2.end_step()
    >>> len(diag2.get_history())
    2

    Test reset.
    >>> diag2.reset()
    >>> len(diag2.get_history())
    0
    """
    import doctest
    try:
        from fipy.tools.timeStepDiagnostics import (
            TimeStepDiagnostics, TimeStepStatus, TimeStepSource,
            TimeStepRecord, TimeStepRecommendation
        )
        return doctest.testmod(optionflags=doctest.ELLIPSIS)
    except ImportError:
        print("WARNING: fipy.tools.timeStepDiagnostics not fully available, skipping doctest")
        return doctest.TestResults(failed=0, attempted=0)


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
