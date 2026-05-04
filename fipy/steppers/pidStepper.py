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
        Test PIDStepper behavior for transient PDE time stepping boundaries.

        Test 1: Accept when sweepFn returns error <= 1.0
        >>> from fipy import Grid1D, CellVariable, TransientTerm, DiffusionTerm
        >>> from fipy.tools import numerix
        >>> mesh = Grid1D(nx=2)
        >>> v = CellVariable(mesh=mesh, value=1.0, hasOld=1)
        >>> eq = TransientTerm() == DiffusionTerm()

        >>> sweep_calls = [0]
        >>> def controlledSweepFn(vardata, dt, *args, **kwargs):
        ...     sweep_calls[0] += 1
        ...     return 0.5

        >>> stepper = PIDStepper(vardata=[(v, eq, ())], proportional=0.0, integral=0.0, derivative=0.0)
        >>> stepper.dtMin = 0.1
        >>> stepper.error = [1.0, 1.0, 1.0]
        >>> dt_used, dt_next = stepper._step(dt=1.0, dtPrev=1.0,
        ...                                    sweepFn=controlledSweepFn,
        ...                                    failFn=lambda *a, **k: None)
        >>> print(sweep_calls[0])
        1
        >>> print(dt_used)
        1.0

        Test 2: Verify dtNext is calculated using PID formula and error history
        With proportional=0, integral=0, derivative=0, dtNext should equal dtPrev
        (since all exponents are 0, everything is 1.0)
        >>> print(numerix.allclose(dt_next, 1.0))
        True

        Test 3: Reject when error > 1.0 and dt > dtMin, then retry with smaller dt
        >>> sweep_calls = [0]
        >>> fail_called = [False]
        >>> fail_value_at_call = [None]
        >>> def controlledSweepFn2(vardata, dt, *args, **kwargs):
        ...     sweep_calls[0] += 1
        ...     for var, eqn, bcs in vardata:
        ...         var.setValue(var.value + 0.1)
        ...     if sweep_calls[0] == 1:
        ...         return 1.5
        ...     else:
        ...         return 0.5
        >>> def trackingFailFn(vardata, dt, *args, **kwargs):
        ...     fail_called[0] = True
        ...     for var, eqn, bcs in vardata:
        ...         fail_value_at_call[0] = float(var.value[0])

        >>> v2 = CellVariable(mesh=mesh, value=10.0, hasOld=1)
        >>> v2.updateOld()
        >>> stepper2 = PIDStepper(vardata=[(v2, eq, ())], proportional=0.0, integral=0.0, derivative=0.0)
        >>> stepper2.dtMin = 0.1
        >>> stepper2.error = [1.0, 1.0, 1.0]
        >>> dt_used2, dt_next2 = stepper2._step(dt=1.0, dtPrev=1.0,
        ...                                      sweepFn=controlledSweepFn2,
        ...                                      failFn=trackingFailFn)

        First sweep should be rejected, second should succeed
        >>> print(sweep_calls[0])
        2
        >>> print(fail_called[0])
        True

        failFn should be called BEFORE rollback (value is 10.1, not 10.0)
        >>> print(fail_value_at_call[0])
        10.1

        After rollback + successful step, value should be 10.1 (10.0 -> 10.1 after rollback, then +0.1 on successful sweep)
        >>> print(numerix.allclose(float(v2[0]), 10.1))
        True

        Test 4: Verify old value is preserved during rollback
        >>> v3 = CellVariable(mesh=mesh, value=100.0, hasOld=1)
        >>> v3.updateOld()
        >>> print("old:", float(v3.old[0]), "current:", float(v3[0]))
        old: 100.0 current: 100.0
        >>> v3.setValue(200.0)
        >>> print("old:", float(v3.old[0]), "current:", float(v3[0]))
        old: 100.0 current: 200.0
        >>> v3.setValue(v3.old)
        >>> print("old:", float(v3.old[0]), "current:", float(v3[0]))
        old: 100.0 current: 100.0

        Test 5: updateOld() copies current to old
        >>> v4 = CellVariable(mesh=mesh, value=5.0, hasOld=1)
        >>> v4.setValue(15.0)
        >>> print("before updateOld - old:", float(v4.old[0]), "current:", float(v4[0]))
        before updateOld - old: 5.0 current: 15.0
        >>> v4.updateOld()
        >>> print("after updateOld - old:", float(v4.old[0]), "current:", float(v4[0]))
        after updateOld - old: 15.0 current: 15.0

        Test 6: Verify successFn is called AFTER elapsed is updated when using PIDStepper.step()
        Note: successFn is only called in Stepper.step() (the outer loop), not in _step().
        PIDStepper inherits step() from Stepper, which:
        - Line 69: self.elapsed += dtPrev
        - Line 71-72: successFn(...) is called with the updated elapsed

        >>> class PIDSuccessTracker:
        ...     def __init__(self):
        ...         self.sweep_count = 0
        ...         self.success_calls = []
        ...         self.fail_calls = []
        ...         self.sweep_sequence = [0.5]
        ...         self.stepper_ref = None
        ...     def sweepFn(self, vardata, dt, *args, **kwargs):
        ...         self.sweep_count += 1
        ...         idx = min(self.sweep_count - 1, len(self.sweep_sequence) - 1)
        ...         return self.sweep_sequence[idx]
        ...     def successFn(self, vardata, dt, dtPrev, elapsed, *args, **kwargs):
        ...         self.success_calls.append({'dtPrev': dtPrev, 'elapsed': elapsed})
        ...     def failFn(self, vardata, dt, *args, **kwargs):
        ...         self.fail_calls.append(dt)

        Test with PIDStepper.step() - single successful step:
        >>> v5 = CellVariable(mesh=mesh, value=1.0, hasOld=1)
        >>> tracker5 = PIDSuccessTracker()
        >>> stepper5 = PIDStepper(vardata=[(v5, eq, ())], proportional=0.0, integral=0.0, derivative=0.0)

        >>> result5 = stepper5.step(dt=1.0, dtTry=1.0, dtMin=0.1,
        ...                          sweepFn=tracker5.sweepFn,
        ...                          successFn=tracker5.successFn,
        ...                          failFn=tracker5.failFn)
        >>> print("success calls:", len(tracker5.success_calls))
        success calls: 1
        >>> print("elapsed at successFn:", tracker5.success_calls[0]['elapsed'])
        elapsed at successFn: 1.0
        >>> print("fail calls:", len(tracker5.fail_calls))
        fail calls: 0

        Test with PIDStepper.step() - step that rejects then succeeds:
        >>> v6 = CellVariable(mesh=mesh, value=2.0, hasOld=1)
        >>> tracker6 = PIDSuccessTracker()
        >>> tracker6.sweep_sequence = [1.5, 0.5]
        >>> stepper6 = PIDStepper(vardata=[(v6, eq, ())], proportional=0.0, integral=0.0, derivative=0.0)

        Before step, let's verify the expected flow:
        1. step() calls updateOld() - old = 2.0
        2. _step() is called:
           - sweep #1: returns 1.5 (> 1.0), value modified to 2.1
           - failFn called with value=2.1 (BEFORE rollback)
           - rollback: value = old = 2.0
           - dt reduced
           - sweep #2: returns 0.5 (<= 1.0), value modified to 2.1
           - _step returns
        3. elapsed += dtPrev
        4. successFn called

        >>> result6 = stepper6.step(dt=1.0, dtTry=1.0, dtMin=0.1,
        ...                          sweepFn=tracker6.sweepFn,
        ...                          successFn=tracker6.successFn,
        ...                          failFn=tracker6.failFn)
        >>> print("sweep count:", tracker6.sweep_count)
        sweep count: 2
        >>> print("fail calls:", len(tracker6.fail_calls))
        fail calls: 1
        >>> print("success calls:", len(tracker6.success_calls))
        success calls: 1
        >>> print("elapsed at successFn:", tracker6.success_calls[0]['elapsed'])
        elapsed at successFn: 1.0

        The key assertions:
        - successFn is called AFTER elapsed is updated (elapsed = 1.0, not 0.0)
        - failFn is called in _step() BEFORE variable rollback
        - successFn is called in step() (outer loop), not in _step()

        """
        pass

def _test():
    import fipy.tests.doctestPlus
    return fipy.tests.doctestPlus.testmod()

if __name__ == "__main__":
    _test()
