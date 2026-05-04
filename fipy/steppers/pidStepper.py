__docformat__ = 'restructuredtext'

from fipy.steppers.stepper import Stepper
from fipy.tools.decorators import deprecate

__all__ = ["PIDStepper"]

@deprecate(version="4.0",
           message="Use the :term:`steppyngstounes` package instead.")
class PIDStepper(Stepper):
    """
    Adaptive stepper using a PID controller, based on::

        @article{PIDpaper,
           author =  {A. M. P. Valli and G. F. Carey and A. L. G. A. Coutinho},
           title =   {Control strategies for timestep selection in finite element
                      simulation of incompressible flows and coupled
                      reaction-convection-diffusion processes},
           journal = {Int. J. Numer. Meth. Fluids},
           volume =  47,
           year =    2005,
           pages =   {201-231},
        }
    """
    def __init__(self, vardata=(), proportional=0.075, integral=0.175, derivative=0.01):
        Stepper.__init__(self, vardata=vardata)

        self.proportional = proportional
        self.integral = integral
        self.derivative = derivative

        self.error = [1., 1., 1.]
        self.nrej = 0

    def _step(self, dt, dtPrev, sweepFn, failFn, *args, **kwargs):
        while True:
            self.error[2] = sweepFn(vardata=self.vardata, dt=dt, *args, **kwargs)

            # omitting nsa > nsaMax check since it's unclear from
            # the paper what it's supposed to do
            if self.error[2] > 1. and dt > self.dtMin:
                # reject the timestep
                failFn(vardata=self.vardata, dt=dt, *args, **kwargs)

                self.nrej += 1

                for var, eqn, bcs in self.vardata:
                    var.setValue(var.old)

                factor = min(1. / self.error[2], 0.8)

                dt = self._lowerBound(factor * dt)

                dtPrev = dt**2 / dtPrev
            else:
                # step succeeded
                break

        dtNext = dtPrev * ((self.error[1] / self.error[2])**self.proportional
                           * (1. / self.error[2])**self.integral
                           * (self.error[1]**2 / (self.error[2] * self.error[0]))**self.derivative)

        self.error[0] = self.error[1]
        self.error[1] = self.error[2]

        return dt, dtNext

    def _test(self):
        """
        Regression tests for PIDStepper behavior contract.
        
        These tests use controlled sweepFn, failFn and tracked variable state
        to verify behavioral invariants.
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
            print("PIDStepper Test 1: Accept when sweepFn returns residual <= 1.0")
            
            class ResidualController:
                def __init__(self):
                    self.residuals = [0.5]
                    self.index = 0
                    self.call_count = 0
                
                def __call__(self, vardata, dt, *args, **kwargs):
                    self.call_count += 1
                    if self.index < len(self.residuals):
                        r = self.residuals[self.index]
                        self.index += 1
                        return r
                    return 0.1

            v.setValue(1.0)
            v.updateOld()
            
            controller = ResidualController()
            
            stepper = PIDStepper(vardata=[(v, eq, ())])
            stepper.dtMin = 0.1
            stepper.elapsed = 0.0

            class State1:
                fail_called = False
            
            def on_fail(**kw):
                State1.fail_called = True

            initial_nrej = stepper.nrej
            dtPrev, dtNext = stepper._step(dt=1.0, dtPrev=1.0,
                                            sweepFn=controller,
                                            failFn=on_fail)
            
            assert not State1.fail_called, f"failFn should not be called, but it was"
            assert stepper.nrej == initial_nrej, f"nrej should not increase, got {stepper.nrej}"
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 1 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("PIDStepper Test 2: Reject when sweepFn returns residual > 1.0 (and dt > dtMin)")
            
            class RejectThenAcceptController:
                def __init__(self):
                    self.residuals = [1.5, 0.3]
                    self.index = 0
                
                def __call__(self, vardata, dt, *args, **kwargs):
                    if self.index < len(self.residuals):
                        r = self.residuals[self.index]
                        self.index += 1
                        return r
                    return 0.1

            v.setValue(2.0)
            v.updateOld()
            current_value_before_step = 5.0
            v.setValue(current_value_before_step)
            
            controller = RejectThenAcceptController()
            
            stepper2 = PIDStepper(vardata=[(v, eq, ())])
            stepper2.dtMin = 0.1
            stepper2.elapsed = 0.0

            events = []
            def tracking_sweep(**kw):
                events.append(('sweep',))
                return controller(**kw)

            def tracking_fail(**kw):
                events.append(('fail',))

            initial_nrej2 = stepper2.nrej
            dtPrev, dtNext = stepper2._step(dt=1.0, dtPrev=1.0,
                                            sweepFn=tracking_sweep,
                                            failFn=tracking_fail)
            
            assert stepper2.nrej > initial_nrej2, f"nrej should increase, got {stepper2.nrej} <= {initial_nrej2}"
            assert ('fail',) in events, f"failFn should be called, events: {events}"
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 2 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("PIDStepper Test 3: failFn called BEFORE variable rollback")
            
            class RejectOnceController:
                def __init__(self):
                    self.rejected = False
                
                def __call__(self, vardata, dt, *args, **kwargs):
                    if not self.rejected:
                        self.rejected = True
                        return 2.0
                    return 0.5

            v.setValue(100.0)
            v.updateOld()
            old_val_3 = v.value.copy()
            modified_val_3 = 200.0
            v.setValue(modified_val_3)
            
            controller = RejectOnceController()
            
            stepper3 = PIDStepper(vardata=[(v, eq, ())])
            stepper3.dtMin = 0.1
            stepper3.elapsed = 0.0

            class State3:
                value_during_fail = None
            
            def capture_during_fail(**kw):
                State3.value_during_fail = v.value.copy()

            dtPrev, dtNext = stepper3._step(dt=1.0, dtPrev=1.0,
                                            sweepFn=controller,
                                            failFn=capture_during_fail)
            
            assert numerix.allclose(State3.value_during_fail, modified_val_3), \
                f"During failFn, value should be {modified_val_3}, got {State3.value_during_fail}"
            assert numerix.allclose(v.value, old_val_3), \
                f"After _step, value should be rolled back to {old_val_3}, got {v.value}"
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 3 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("PIDStepper Test 4: dtNext depends only on error history, not on solver.convergence")
            
            class FixedResidualController:
                def __init__(self, residual):
                    self.residual = residual
                
                def __call__(self, vardata, dt, *args, **kwargs):
                    return self.residual

            v.setValue(0.0)
            v.updateOld()
            
            controller = FixedResidualController(0.5)
            
            stepper5 = PIDStepper(
                vardata=[(v, eq, ())],
                proportional=0.075,
                integral=0.175,
                derivative=0.01
            )
            stepper5.dtMin = 0.1
            stepper5.elapsed = 0.0
            stepper5.error = [1.0, 1.0, 1.0]

            dtPrev_in = 1.0
            prop = 0.075
            integ = 0.175
            deriv = 0.01
            e0 = 1.0
            e1 = 1.0
            e2 = 0.5

            expected_dtNext = dtPrev_in * (
                (e1 / e2)**prop
                * (1.0 / e2)**integ
                * (e1**2 / (e2 * e0))**deriv
            )

            dtPrev_out, dtNext_out = stepper5._step(
                dt=1.0, dtPrev=dtPrev_in,
                sweepFn=controller,
                failFn=lambda **kw: None
            )
            
            assert numerix.allclose(dtNext_out, expected_dtNext, rtol=1e-10), \
                f"dtNext should be {expected_dtNext}, got {dtNext_out}"
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 4 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("PIDStepper Test 5: Variable.old is not modified during current value changes")
            v_test = CellVariable(mesh=m, name="v_test", value=10., hasOld=True)
            v_test.updateOld()
            old_snapshot = v_test.old.value.copy()

            v_test.setValue(20.)
            assert numerix.allclose(v_test.old.value, old_snapshot), \
                "old value modified when current changed to 20"

            v_test.setValue(30.)
            assert numerix.allclose(v_test.old.value, old_snapshot), \
                "old value modified when current changed to 30"

            v_test.updateOld()
            assert numerix.allclose(v_test.old.value, 30.), \
                "old value not updated after updateOld()"
            
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 5 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("PIDStepper Test 6: failFn readonly - rollback returns to var.old, not affected by failFn")
            
            class RejectOnceReadonlyController:
                def __init__(self):
                    self.rejected = False
                
                def __call__(self, vardata, dt, *args, **kwargs):
                    if not self.rejected:
                        self.rejected = True
                        return 3.0
                    return 0.2

            v.setValue(50.0)
            v.updateOld()
            old_val_6 = v.value.copy()
            modified_val_6 = 999.0
            v.setValue(modified_val_6)
            
            controller = RejectOnceReadonlyController()
            
            stepper6 = PIDStepper(vardata=[(v, eq, ())])
            stepper6.dtMin = 0.1
            stepper6.elapsed = 0.0

            class State6:
                old_value_during_fail = None
                current_value_during_fail = None
            
            def readonly_fail_fn(**kw):
                State6.old_value_during_fail = v.old.value.copy()
                State6.current_value_during_fail = v.value.copy()

            dtPrev, dtNext = stepper6._step(dt=1.0, dtPrev=1.0,
                                             sweepFn=controller,
                                             failFn=readonly_fail_fn)
            
            assert numerix.allclose(State6.old_value_during_fail, old_val_6), \
                f"During failFn, var.old should be {old_val_6}, got {State6.old_value_during_fail}"
            assert numerix.allclose(State6.current_value_during_fail, modified_val_6), \
                f"During failFn, current value should be {modified_val_6}, got {State6.current_value_during_fail}"
            assert numerix.allclose(v.value, old_val_6), \
                f"After _step, value should be rolled back to {old_val_6}, got {v.value}"
            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 6 failed: {e}")
            print(f"  FAILED: {e}")

        try:
            print("PIDStepper Test 7: Reject-then-Accept flow - verify nrej, error history, dtNext all correct")
            
            class RejectTwiceThenAcceptController:
                def __init__(self):
                    self.residuals = [2.5, 1.8, 0.4]
                    self.index = 0
                
                def __call__(self, vardata, dt, *args, **kwargs):
                    if self.index < len(self.residuals):
                        r = self.residuals[self.index]
                        self.index += 1
                        return r
                    return 0.1

            v.setValue(10.0)
            v.updateOld()
            
            controller = RejectTwiceThenAcceptController()
            
            stepper7 = PIDStepper(
                vardata=[(v, eq, ())],
                proportional=0.075,
                integral=0.175,
                derivative=0.01
            )
            stepper7.dtMin = 0.001
            stepper7.elapsed = 0.0
            stepper7.error = [1.0, 1.0, 1.0]

            initial_nrej = stepper7.nrej
            initial_error = stepper7.error[:]
            dtPrev_initial = 1.0

            class State7:
                fail_count = 0
            
            def tracking_fail(**kw):
                State7.fail_count += 1

            dtPrev_out, dtNext_out = stepper7._step(
                dt=1.0, dtPrev=dtPrev_initial,
                sweepFn=controller,
                failFn=tracking_fail
            )

            expected_nrej = initial_nrej + 2
            assert stepper7.nrej == expected_nrej, \
                f"nrej should be {expected_nrej}, got {stepper7.nrej}"
            assert State7.fail_count == 2, \
                f"failFn should be called 2 times, got {State7.fail_count}"

            expected_error_0 = initial_error[1]
            expected_error_1 = 0.4
            assert stepper7.error[0] == expected_error_0, \
                f"error[0] should be {expected_error_0}, got {stepper7.error[0]}"
            assert stepper7.error[1] == expected_error_1, \
                f"error[1] should be {expected_error_1}, got {stepper7.error[1]}"
            assert stepper7.error[2] == 0.4, \
                f"error[2] should be 0.4, got {stepper7.error[2]}"

            prop = 0.075
            integ = 0.175
            deriv = 0.01
            e0 = initial_error[1]
            e1 = initial_error[1]
            e2 = 0.4

            dt_rejected1 = 1.0 * min(1.0 / 2.5, 0.8)
            dtPrev_after_reject1 = dt_rejected1**2 / 1.0

            dt_rejected2 = dt_rejected1 * min(1.0 / 1.8, 0.8)
            dtPrev_after_reject2 = dt_rejected2**2 / dtPrev_after_reject1

            expected_dtNext = dtPrev_after_reject2 * (
                (e1 / e2)**prop
                * (1.0 / e2)**integ
                * (e1**2 / (e2 * e0))**deriv
            )

            assert numerix.allclose(dtPrev_out, dt_rejected2, rtol=1e-10), \
                f"dtPrev should be {dt_rejected2}, got {dtPrev_out}"
            assert numerix.allclose(dtNext_out, expected_dtNext, rtol=1e-10), \
                f"dtNext should be {expected_dtNext}, got {dtNext_out}"

            print("  PASSED")
        except AssertionError as e:
            test_failures.append(f"Test 7 failed: {e}")
            print(f"  FAILED: {e}")

        if test_failures:
            print(f"\n{len(test_failures)} PIDStepper test(s) FAILED:")
            for f in test_failures:
                print(f"  - {f}")
            return len(test_failures), 7
        else:
            print("\nAll PIDStepper tests PASSED!")
            return 0, 7

def _test():
    import fipy.tests.doctestPlus
    return fipy.tests.doctestPlus.testmod()

if __name__ == "__main__":
    _test()
