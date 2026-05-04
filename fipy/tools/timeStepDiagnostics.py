__docformat__ = 'restructuredtext'

import logging
from enum import Enum
from collections import deque

try:
    from fipy.tools import numerix
except ImportError:
    import numpy as numerix

__all__ = [
    "TimeStepStatus",
    "TimeStepSource",
    "TimeStepRecord",
    "TimeStepDiagnostics",
    "TimeStepRecommendation",
    "getGlobalTimeStepDiagnostics",
    "enableGlobalTimeStepDiagnostics",
    "disableGlobalTimeStepDiagnostics"
]


_global_time_step_diagnostics = None


def getGlobalTimeStepDiagnostics():
    return _global_time_step_diagnostics


def enableGlobalTimeStepDiagnostics(config=None):
    global _global_time_step_diagnostics
    _global_time_step_diagnostics = TimeStepDiagnostics(config=config)
    return _global_time_step_diagnostics


def disableGlobalTimeStepDiagnostics():
    global _global_time_step_diagnostics
    _global_time_step_diagnostics = None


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

    def __repr__(self):
        return ("TimeStepRecommendation(min_dt={:.3e}, suggested_dt={:.3e}, "
                "max_dt={:.3e}, reason='{}')").format(
            self.min_dt, self.suggested_dt, self.max_dt, self.reason
        )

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
                new_array = numerix.asarray(var_new)
                old_array = numerix.asarray(var_old)
                
                denominator = numerix.abs(old_array) + 1e-10
                rel_increment = numerix.abs(new_array - old_array) / denominator
                
                self._current_record.variable_increment_max = float(numerix.max(rel_increment))
                self._current_record.variable_increment_mean = float(numerix.mean(rel_increment))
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
            self._log.warning(
                "Stepper rejected dt=%.3e (error=%.3e, retry=%d)",
                dt_tried, error if error is not None else float('nan'), retry_count
            )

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
            self._log.info(
                "Stepper accepted dt=%.3e (next=%.3e, error=%.3e)",
                dt_accepted, dt_next if dt_next is not None else float('nan'),
                error if error is not None else float('nan')
            )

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

        if record.convergence_status:
            from fipy.solvers.convergence import Divergence
            if 'Divergence' in record.convergence_status:
                unstable_reasons.append(
                    f"Solver divergence detected: {record.convergence_status}"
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

        self._log.log(
            self._config["log_level"],
            "Time step %d: dt=%.3e, status=%s, %s",
            self._current_record.step_number,
            self._current_record.dt,
            status.value,
            reason
        )
        if self._current_record.recommendation:
            self._log.log(
                self._config["log_level"],
                "  Recommendation: min_dt=%.3e, suggested_dt=%.3e, max_dt=%.3e",
                self._current_record.recommendation.min_dt,
                self._current_record.recommendation.suggested_dt,
                self._current_record.recommendation.max_dt
            )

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

    def _test(self):
        """
        Tests for TimeStepDiagnostics.

        >>> from fipy.tools.timeStepDiagnostics import (
        ...     TimeStepDiagnostics, TimeStepStatus, TimeStepRecommendation
        ... )

        Basic instantiation test.
        >>> diag = TimeStepDiagnostics()
        >>> diag is not None
        True

        Test with custom config.
        >>> custom_config = {
        ...     "max_history": 5,
        ...     "residual_increase_threshold": 3.0,
        ...     "iterations_high": 100
        ... }
        >>> diag2 = TimeStepDiagnostics(config=custom_config)
        >>> diag2._config["max_history"]
        5
        >>> diag2._config["residual_increase_threshold"]
        3.0

        Test start_step and end_step.
        >>> diag.start_step(dt=0.1, step_number=1)
        >>> diag._current_record is not None
        True
        >>> diag._current_record.dt
        0.1
        >>> diag._current_record.step_number
        1

        Test record_residual.
        >>> diag.record_residual(1e-5)
        >>> diag._current_record.residual
        1e-05

        Test record_variable_increment.
        >>> import numpy
        >>> var_old = numpy.array([1.0, 2.0, 3.0])
        >>> var_new = numpy.array([1.1, 2.2, 3.3])
        >>> diag.record_variable_increment(var_new, var_old)
        >>> diag._current_record.variable_increment_max > 0
        True

        Test end_step generates recommendation.
        >>> result = diag.end_step()
        >>> result is not None
        True
        >>> result.recommendation is not None
        True

        Test get_history and get_latest_recommendation.
        >>> history = diag.get_history()
        >>> len(history)
        1
        >>> rec = diag.get_latest_recommendation()
        >>> rec is not None
        True

        Test reset.
        >>> diag.reset()
        >>> len(diag.get_history())
        0
        >>> diag.get_latest_recommendation() is None
        True

        Test TimeStepStatus enum.
        >>> TimeStepStatus.NORMAL.value
        'normal'
        >>> TimeStepStatus.TOO_LARGE.value
        'too_large'
        >>> TimeStepStatus.TOO_SMALL.value
        'too_small'
        >>> TimeStepStatus.UNSTABLE.value
        'unstable'

        Test TimeStepRecommendation.
        >>> rec = TimeStepRecommendation(min_dt=0.05, suggested_dt=0.1, max_dt=0.2, reason="test")
        >>> rec.min_dt
        0.05
        >>> rec.suggested_dt
        0.1
        >>> rec.max_dt
        0.2
        >>> rec.reason
        'test'
        >>> rec_dict = rec.to_dict()
        >>> 'min_dt' in rec_dict
        True

        Test TimeStepRecord.
        >>> from fipy.tools.timeStepDiagnostics import TimeStepRecord
        >>> rec = TimeStepRecord(dt=0.5, step_number=10)
        >>> rec.dt
        0.5
        >>> rec.step_number
        10
        >>> rec.status
        TimeStepStatus.NORMAL

        Test with transient-like scenario (simulating small time steps).
        >>> diag3 = TimeStepDiagnostics()
        >>> diag3.start_step(dt=0.001, step_number=1)
        >>> diag3.record_residual(1e-10)
        >>> diag3.record_variable_increment([1.0001], [1.0])
        >>> result = diag3.end_step()
        >>> result.status in [TimeStepStatus.NORMAL, TimeStepStatus.TOO_SMALL]
        True

        Test with high iterations (simulating large time step).
        >>> diag4 = TimeStepDiagnostics(config={"iterations_high": 10})
        >>> diag4.start_step(dt=1.0, step_number=1)
        >>> diag4.record_residual(1e-3)
        >>> class MockConvergence:
        ...     def __init__(self):
        ...         self.iterations = 20
        ...         self.criterion = "RHS"
        ...         self.residual = 1e-3
        >>> mock_conv = MockConvergence()
        >>> diag4.record_solver_result(mock_conv)
        >>> result = diag4.end_step()
        >>> result.status in [TimeStepStatus.NORMAL, TimeStepStatus.TOO_LARGE]
        True
        """
        pass


def _test():
    import doctest
    return doctest.testmod()


if __name__ == "__main__":
    _test()
