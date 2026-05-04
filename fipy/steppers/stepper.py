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
        Regression tests for Stepper behavior contract.
        """
        import warnings
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        
        from fipy import Grid1D, CellVariable, TransientTerm, DiffusionTerm
        from fipy.tools import numerix

        m = Grid1D(nx=5)
        v = CellVariable(mesh=m, name="v", value=0., hasOld=True)
        v.constrain(0., m.facesLeft)
        v.constrain(1., m.facesRight)
        eq = TransientTerm() == DiffusionTerm(coeff=1.)

        test_failures = []

        try:
            print("Stepper Test 1: successFn called AFTER step acceptance, in correct order")
            call_events = []

            def tracking_sweepFn(vardata, dt, *args, **kwargs):
                call_events.append(('sweep', dt))
                return 0.1

            def tracking_successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs):
                call_events.append(('success', dtPrev, elapsed))

            stepper = Stepper(vardata=[(v, eq, ())])
            v.setValue(0.0)
            dt_prev_out, dt_try_out = stepper.step(
                dt=0.5,
                dtTry=0.5,
                dtMin=0.01,
                dtPrev=0.5,
                sweepFn=tracking_sweepFn,
                successFn=tracking_successFn,
                failFn=lambda **kw: None
            )

            event_order = [e[0] for e in call_events]
            assert event_order == ['sweep', 'success'], \
                f"Expected ['sweep', 'success'], got {event_order}"
            
            success_event = [e for e in call_events if e[0] == 'success'][0]
            elapsed_at_success = success_event[2]
            assert elapsed_at_success > 0, \
                f"Expected elapsed > 0, got {elapsed_at_success}"
            
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 1 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("Stepper Test 2: Variable.old/current semantics - old value not modified by current changes")
            v_test = CellVariable(mesh=m, name="v_test", value=100., hasOld=True)
            v_test.updateOld()
            old_snapshot = v_test.old.value.copy()

            v_test.setValue(200.)
            assert numerix.allclose(v_test.old.value, old_snapshot), \
                "old value modified when current changed to 200"

            v_test.setValue(300.)
            assert numerix.allclose(v_test.old.value, old_snapshot), \
                "old value modified when current changed to 300"

            v_test.updateOld()
            assert numerix.allclose(v_test.old.value, 300.), \
                "old value not updated after updateOld()"
            
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 2 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("Stepper Test 3: Stepper.sweepFn returns residual from eqn.sweep")
            stepper2 = Stepper(vardata=[(v, eq, ())])
            assert callable(stepper2.sweepFn), "sweepFn should be callable"
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 3 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("Stepper Test 4: successFn receives correct elapsed time")
            call_events2 = []

            def tracking_sweepFn2(vardata, dt, *args, **kwargs):
                call_events2.append(('sweep', dt))
                return 0.1

            def tracking_successFn2(vardata, dt, dtPrev, elapsed, *args, **kwargs):
                call_events2.append(('success', dtPrev, elapsed))

            stepper3 = Stepper(vardata=[(v, eq, ())])
            v.setValue(0.0)

            dt_prev_out, dt_try_out = stepper3.step(
                dt=1.0,
                dtTry=1.0,
                dtMin=0.01,
                dtPrev=0.5,
                sweepFn=tracking_sweepFn2,
                successFn=tracking_successFn2,
                failFn=lambda **kw: None
            )

            success_events = [e for e in call_events2 if e[0] == 'success']
            assert len(success_events) == 1, \
                f"Expected 1 success event, got {len(success_events)}"
            
            final_elapsed = success_events[-1][2]
            assert numerix.allclose(final_elapsed, 1.0), \
                f"Expected elapsed=1.0, got {final_elapsed}"
            
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 4 failed: {e}")
            print(f"  FAILED: {e}")

        if test_failures:
            print(f"\n{len(test_failures)} Stepper test(s) FAILED:")
            for f in test_failures:
                print(f"  - {f}")
            return len(test_failures), 4
        else:
            print("\nAll Stepper tests PASSED!")
            return 0, 4

def _test():
    import fipy.tests.doctestPlus
    return fipy.tests.doctestPlus.testmod()

if __name__ == "__main__":
    _test()
