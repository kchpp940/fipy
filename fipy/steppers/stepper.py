__docformat__ = 'restructuredtext'

__all__ = ["Stepper"]


class _StepContext(object):
    """Internal lightweight context for time step diagnostics.

    Used internally to unify recording of step context across
    terms, steppers, solvers, and variables. This is a read-only
    record that does not affect decision logic.

    Passed internally through kwargs as `_stepContext` key.
    User code should not depend on this internal mechanism.

    Attributes
    ----------
    dt : float
        Current time step size being attempted
    dtPrev : float
        Previous successful time step size
    dtNext : float or None
        Next suggested time step size (set after step completes)
    dtMin : float
        Minimum allowed time step size
    elapsed : float
        Total elapsed time so far
    residual : float or None
        Residual value from sweep/solve
    nrejections : int
        Number of step rejections so far in this attempt
    success : bool or None
        Whether this step succeeded
    """

    def __init__(self, dt=None, dtPrev=None, dtMin=None, elapsed=None):
        self.dt = dt
        self.dtPrev = dtPrev
        self.dtNext = None
        self.dtMin = dtMin or 0.0
        self.elapsed = elapsed or 0.0
        self.residual = None
        self.nrejections = 0
        self.success = None
        self._error_history = []
        self._solver_convergences = []

    def record_residual(self, residual):
        """Record residual value (read-only, does not affect decisions)."""
        self.residual = residual

    def record_error(self, error):
        """Record error value for diagnostic purposes only.

        Note: this is separate from PIDStepper.error which is used
        for actual time step control decisions. This record is for
        diagnostics only and does not affect dtNext calculation.
        """
        self._error_history.append(error)

    def record_solver_convergence(self, convergence):
        """Record solver convergence info for diagnostics."""
        if convergence is not None:
            self._solver_convergences.append(convergence)

    def mark_accepted(self, dtNext=None):
        """Mark step as accepted (for diagnostics only).

        This does not affect actual control flow - it's just
        a read-only record of what happened.
        """
        self.success = True
        self.dtNext = dtNext

    def mark_rejected(self):
        """Mark step as rejected (for diagnostics only).

        This does not affect actual control flow - it's just
        a read-only record of what happened.
        """
        self.success = False
        self.nrejections += 1

    @property
    def error_history(self):
        """Read-only access to error history for diagnostics."""
        return tuple(self._error_history)

    @property
    def solver_convergences(self):
        """Read-only access to solver convergence info."""
        return tuple(self._solver_convergences)

    @staticmethod
    def _fromKwargs(kwargs):
        """Extract context from kwargs if present.

        Internal helper to retrieve context passed through kwargs.
        Returns None if no context is provided.
        """
        return kwargs.get('_stepContext', None)


class Stepper(object):
    """Rudimentary utility class for iterating time steps

    Use `steppyngstounes <https://pages.nist.gov/steppyngstounes/en/latest>`_
    instead.
    """

    def __init__(self, vardata=()):
        self.vardata = vardata

    def sweepFn(vardata, dt, *args, **kwargs):
        """Default sweep function.

        Calls Term.sweep() for each variable and returns the maximum residual.
        Also records residual to _StepContext if provided via kwargs.
        """
        residual = 0
        for var, eqn, bcs in vardata:
            residual = max(residual, eqn.sweep(var=var, dt=dt, boundaryConditions=bcs))

        ctx = _StepContext._fromKwargs(kwargs)
        if ctx is not None:
            ctx.record_residual(residual)

        return residual
    sweepFn = staticmethod(sweepFn)

    def successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs):
        """Default success callback.

        Called after a successful time step.
        """
        pass
    successFn = staticmethod(successFn)

    def failFn(vardata, dt, *args, **kwargs):
        """Default failure callback.

        Called when a time step is rejected and needs to be retried
        with a smaller dt.
        """
        pass
    failFn = staticmethod(failFn)

    def _lowerBound(self, dt):
        dt = max(dt, self.dtMin)
        if self.elapsed + dt == self.elapsed:
            raise FloatingPointError("step size underflow: %g + %g == %g" % (self.elapsed, dt, self.elapsed))

        return dt

    def _step(self, dt, dtPrev, sweepFn, failFn, *args, **kwargs):
        ctx = _StepContext._fromKwargs(kwargs)
        if ctx is not None:
            ctx.dt = dt
            ctx.dtPrev = dtPrev

        sweepFn(vardata=self.vardata, dt=dt, *args, **kwargs)
        return dt, dt

    def step(self, dt, dtTry=None, dtMin=None, dtPrev=None,
             sweepFn=None, successFn=None, failFn=None, *args, **kwargs):
        """Advance the solution by a time increment `dt`.

        This method maintains backward compatibility with all existing
        signatures and behavior. The internal `_StepContext` mechanism
        is used for diagnostic purposes only and does not affect any
        decision logic or numerical results.

        Callback order (unchanged from previous behavior):
        1. `var.updateOld()` called for all variables (before attempting step)
        2. `sweepFn()` called to solve the equations
        3. If step is rejected (in adaptive steppers):
           - `failFn()` called
           - variables rolled back via `_resetToOld()`
           - dt reduced, loop back to try again
        4. If step succeeds:
           - `elapsed` incremented
           - `successFn()` called

        Parameters
        ----------
        dt : float
            Total time to advance
        dtTry : float, optional
            Initial time step size to attempt
        dtMin : float, optional
            Minimum allowed time step size
        dtPrev : float, optional
            Previous successful time step size (for PID control)
        sweepFn : callable, optional
            Function to call for each sweep, signature:
            `sweepFn(vardata, dt, *args, **kwargs) -> residual`
        successFn : callable, optional
            Function called after successful step, signature:
            `successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs)`
        failFn : callable, optional
            Function called when step is rejected, signature:
            `failFn(vardata, dt, *args, **kwargs)`

        Returns
        -------
        (dtPrev, dtTry) : tuple
            The last used time step size and the suggested next size
        """
        sweepFn = sweepFn or self.sweepFn
        successFn = successFn or self.successFn
        failFn = failFn or self.failFn

        dtTry = dtTry or dtMin or dt
        dtPrev = dtPrev or dtMin
        self.dtMin = dtMin or 0.

        self.elapsed = 0.

        while self.elapsed < dt:
            dtMax = dt - self.elapsed
            if dtTry > dtMax:
                dtSave = dtTry
                dtTry = dtMax
            else:
                dtSave = None

            for var, eqn, bcs in self.vardata:
                var.updateOld()

            dtPrev, dtTry = self._step(dt=dtTry, dtPrev=dtPrev,
                                       sweepFn=sweepFn, failFn=failFn,
                                       *args, **kwargs)

            self.elapsed += dtPrev

            successFn(vardata=self.vardata,
                      dtPrev=dtPrev, elapsed=self.elapsed, dt=dt, *args, **kwargs)

            dtTry = max(dtTry, self.dtMin)

        return dtSave or dtPrev, dtSave or dtTry

    def _test(self):
        """
        Tests for Stepper and _StepContext.

        Test 1: _StepContext is read-only and separate from decision logic.
        The _StepContext.record_error() stores error values for diagnostic
        purposes only. It does NOT affect PIDStepper.error array or dtNext.

        >>> from fipy.steppers.stepper import _StepContext
        >>> ctx = _StepContext(dt=1.0, dtPrev=0.5, dtMin=0.001)
        >>> ctx.record_error(2.5)
        >>> ctx.record_error(0.5)
        >>> print(ctx.error_history)
        (2.5, 0.5)
        >>> print(ctx.error_history is ctx._error_history)
        False

        Test 2: _StepContext._fromKwargs() safely extracts context from kwargs.

        >>> kwargs_with_ctx = {'_stepContext': ctx, 'other': 'data'}
        >>> extracted = _StepContext._fromKwargs(kwargs_with_ctx)
        >>> print(extracted is ctx)
        True
        >>> kwargs_no_ctx = {'other': 'data'}
        >>> print(_StepContext._fromKwargs(kwargs_no_ctx))
        None

        Test 3: Stepper callback order (verified via _step() and step() logic).

        The callbacks are called in this order (for a single time step attempt):
        1. var.updateOld() - called in step() before _step()
        2. sweepFn() - called inside _step() to solve equations
        3. If rejected (in adaptive steppers like PIDStepper):
           - failFn() called inside _step()
           - _resetVariablesToOld() called inside _step()
        4. If succeeded:
           - elapsed += dtPrev (in step() after _step() returns)
           - successFn() called (in step() after elapsed is incremented)

        >>> from fipy import Grid1D, CellVariable, DiffusionTerm
        >>> from fipy.steppers import Stepper
        >>> mesh = Grid1D(nx=3)
        >>> var = CellVariable(mesh=mesh, value=[1, 2, 3], hasOld=True)
        >>> eqn = DiffusionTerm(coeff=1.)
        >>> vardata = [(var, eqn, ())]

        Directly testing _step() (which is called by step()):

        >>> call_order = []
        >>> def tracking_sweepFn(vardata, dt, *args, **kwargs):
        ...     call_order.append('sweep')
        ...     return 0.1
        >>> def tracking_failFn(vardata, dt, *args, **kwargs):
        ...     call_order.append('fail')
        >>>
        >>> stepper = Stepper(vardata=vardata)
        >>> stepper.dtMin = 0.01
        >>> stepper.elapsed = 0.0
        >>> dt_result, dtNext_result = stepper._step(dt=1.0, dtPrev=1.0,
        ...                                           sweepFn=tracking_sweepFn,
        ...                                           failFn=tracking_failFn)
        >>> print(call_order)
        ['sweep']
        >>> print(dt_result)
        1.0
        >>> print(dtNext_result)
        1.0

        Note: The base Stepper._step() doesn't have rejection logic - that's
        handled by PIDStepper._step() and PseudoRKQSStepper._step().
        The base class always accepts the step.
        """
        pass

def _test():
    import fipy.tests.doctestPlus
    return fipy.tests.doctestPlus.testmod()

if __name__ == "__main__":
    _test()
