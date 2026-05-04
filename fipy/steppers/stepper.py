__docformat__ = 'restructuredtext'

__all__ = ["Stepper"]

class Stepper(object):
    """Rudimentary utility class for iterating time steps

    Use `steppyngstounes <https://pages.nist.gov/steppyngstounes/en/latest>`_
    instead.
    """

    def __init__(self, vardata=()):
        self.vardata = vardata

    def sweepFn(vardata, dt, *args, **kwargs):
        residual = 0
        for var, eqn, bcs in vardata:
            residual = max(residual, eqn.sweep(var=var, dt=dt, boundaryConditions=bcs))

        return residual
    sweepFn = staticmethod(sweepFn)

    def successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs):
        pass
    successFn = staticmethod(successFn)

    def failFn(vardata, dt, *args, **kwargs):
        pass
    failFn = staticmethod(failFn)

    def _lowerBound(self, dt):
        dt = max(dt, self.dtMin)
        if self.elapsed + dt == self.elapsed:
            raise FloatingPointError("step size underflow: %g + %g == %g" % (self.elapsed, dt, self.elapsed))

        return dt

    def _step(self, dt, dtPrev, sweepFn, failFn, *args, **kwargs):
        sweepFn(vardata=self.vardata, dt=dt, *args, **kwargs)
        return dt, dt

    def step(self, dt, dtTry=None, dtMin=None, dtPrev=None,
             sweepFn=None, successFn=None, failFn=None, *args, **kwargs):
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
        Test Stepper behavior for transient PDE time stepping.

        Test 1: Verify successFn is called AFTER elapsed is updated in Stepper.step()
        From stepper.py:
        - Line 69: self.elapsed += dtPrev
        - Line 71-72: successFn(...) is called with the updated elapsed

        >>> from fipy import Grid1D, CellVariable, TransientTerm, DiffusionTerm
        >>> mesh = Grid1D(nx=2)
        >>> v = CellVariable(mesh=mesh, value=1.0, hasOld=1)
        >>> eq = TransientTerm() == DiffusionTerm()

        >>> class SuccessTracker:
        ...     def __init__(self):
        ...         self.sweep_count = 0
        ...         self.success_calls = []
        ...         self.elapsed_during_sweep = []
        ...         self.stepper_ref = None
        ...     def sweepFn(self, vardata, dt, *args, **kwargs):
        ...         self.sweep_count += 1
        ...         if self.stepper_ref is not None:
        ...             self.elapsed_during_sweep.append(self.stepper_ref.elapsed)
        ...         return 0.5
        ...     def successFn(self, vardata, dt, dtPrev, elapsed, *args, **kwargs):
        ...         self.success_calls.append({'dtPrev': dtPrev, 'elapsed': elapsed})

        Test with base Stepper class:
        >>> tracker = SuccessTracker()
        >>> stepper = Stepper(vardata=[(v, eq, ())])
        >>> tracker.stepper_ref = stepper

        Before step(), elapsed should be undefined (not set yet)
        >>> result = stepper.step(dt=1.0, dtTry=1.0, dtMin=0.1,
        ...                        sweepFn=tracker.sweepFn,
        ...                        successFn=tracker.successFn,
        ...                        failFn=lambda *a, **k: None)
        >>> print("success calls:", len(tracker.success_calls))
        success calls: 1
        >>> print("elapsed at successFn:", tracker.success_calls[0]['elapsed'])
        elapsed at successFn: 1.0

        The elapsed passed to successFn should be 1.0 (after elapsed += dtPrev),
        not 0.0 (before the update).

        Test 2: Verify multiple steps accumulate elapsed correctly
        >>> v2 = CellVariable(mesh=mesh, value=2.0, hasOld=1)
        >>> tracker2 = SuccessTracker()
        >>> stepper2 = Stepper(vardata=[(v2, eq, ())])
        >>> tracker2.stepper_ref = stepper2

        With dt=2.0 and dtTry=1.0, we should get 2 steps:
        >>> result2 = stepper2.step(dt=2.0, dtTry=1.0, dtMin=0.1,
        ...                         sweepFn=tracker2.sweepFn,
        ...                         successFn=tracker2.successFn,
        ...                         failFn=lambda *a, **k: None)
        >>> print("success calls:", len(tracker2.success_calls))
        success calls: 2
        >>> print("elapsed at 1st success:", tracker2.success_calls[0]['elapsed'])
        elapsed at 1st success: 1.0
        >>> print("elapsed at 2nd success:", tracker2.success_calls[1]['elapsed'])
        elapsed at 2nd success: 2.0

        This confirms successFn is called AFTER each elapsed update.

        """
        pass

def _test():
    import fipy.tests.doctestPlus
    return fipy.tests.doctestPlus.testmod()

if __name__ == "__main__":
    _test()
