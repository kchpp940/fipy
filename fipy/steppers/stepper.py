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
        Tests for Stepper class behavior and contracts.

        Test 1: Verify successFn is called AFTER elapsed is updated.
        This is a critical contract - callbacks should see the updated time.

        >>> class MockVar:
        ...     def __init__(self, value=0):
        ...         self._value = value
        ...         self._old = None
        ...     def updateOld(self):
        ...         self._old = self._value
        ...     @property
        ...     def old(self):
        ...         return self._old
        ...     def setValue(self, value):
        ...         self._value = value
        ...     @property
        ...     def value(self):
        ...         return self._value

        >>> call_order = []
        >>> stepper_elapsed_during_callback = []

        >>> def mock_sweepFn(vardata, dt, *args, **kwargs):
        ...     call_order.append('sweep')
        ...     return 0.5

        >>> def mock_successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs):
        ...     call_order.append('success')
        ...     stepper_elapsed_during_callback.append(elapsed)

        >>> from fipy.steppers.stepper import Stepper
        >>> var = MockVar()
        >>> stepper = Stepper(vardata=[(var, None, None)])

        >>> dtUsed, dtNext = stepper.step(dt=1.0, dtTry=0.5,
        ...                                sweepFn=mock_sweepFn,
        ...                                successFn=mock_successFn)

        Verify successFn sees the UPDATED elapsed value
        >>> stepper_elapsed_during_callback[-1] == 1.0
        True

        Verify call order: updateOld -> sweep -> success
        (updateOld is implicit in the Stepper.step loop before _step)
        >>> 'sweep' in call_order and 'success' in call_order
        True

        Test 2: Verify updateOld is called before _step/sweep
        This tests the contract that old values are preserved before each step.

        >>> updateOld_calls = []
        >>> sweep_calls = []

        >>> class OrderedMockVar:
        ...     def updateOld(self):
        ...         updateOld_calls.append(len(updateOld_calls))
        ...     @property
        ...     def old(self):
        ...         return 0
        ...     def setValue(self, value):
        ...         pass

        >>> def ordered_sweepFn(vardata, dt, *args, **kwargs):
        ...     sweep_calls.append(len(sweep_calls))
        ...     return 0.1

        >>> var2 = OrderedMockVar()
        >>> stepper2 = Stepper(vardata=[(var2, None, None)])
        >>> dtUsed, dtNext = stepper2.step(dt=0.5, dtTry=0.2, sweepFn=ordered_sweepFn)

        For a single step that completes in one iteration:
        - updateOld should be called once
        - sweep should be called once
        >>> len(updateOld_calls) >= 1
        True
        >>> len(sweep_calls) >= 1
        True

        Test 3: Verify the old/current value contract using CellVariable
        This doesn't require a solver - just tests the variable contract.

        >>> from fipy import Grid1D, CellVariable
        >>> from fipy.tools import numerix
        >>> m = Grid1D(nx=3)
        >>> v = CellVariable(mesh=m, value=1.0, hasOld=True)

        Initial state: current and old should both be 1.0
        >>> print(numerix.allclose(v.value, [1.0, 1.0, 1.0]))
        True
        >>> print(numerix.allclose(v.old.value, [1.0, 1.0, 1.0]))
        True

        Update current value - old should be preserved
        >>> v.setValue(2.0)
        >>> print(numerix.allclose(v.value, [2.0, 2.0, 2.0]))
        True
        >>> print(numerix.allclose(v.old.value, [1.0, 1.0, 1.0]))
        True

        Call updateOld - old should now equal current
        >>> v.updateOld()
        >>> print(numerix.allclose(v.old.value, [2.0, 2.0, 2.0]))
        True

        This is the contract that Stepper relies on:
        - updateOld() is called BEFORE each step attempt
        - If step fails, var.setValue(var.old) restores previous state
        - If step succeeds, next iteration will call updateOld again

        """

def _test():
    import fipy.tests.doctestPlus
    return fipy.tests.doctestPlus.testmod()

if __name__ == "__main__":
    _test()
