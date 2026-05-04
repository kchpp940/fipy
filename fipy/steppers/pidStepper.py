from fipy.steppers.stepper import Stepper, _StepContext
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

    def _resetVariablesToOld(self):
        """Reset all variables to their old values.

        Uses Variable's internal _resetToOld() method rather than
        directly calling setValue(var.old), preserving encapsulation.

        This is called when a time step is rejected and needs to be
        retried with a smaller dt. The variables are rolled back to
        their state at the last updateOld() call.
        """
        for var, eqn, bcs in self.vardata:
            var._resetToOld()

    def _step(self, dt, dtPrev, sweepFn, failFn, *args, **kwargs):
        """Perform a single adaptive time step.

        Important: The `self.error` array is the **sole** source of truth
        for time step control decisions. The `_StepContext` (if provided)
        is only for diagnostic recording and does NOT affect dtNext,
        error history updates, or accept/reject decisions.

        Control flow (unchanged):
        1. Call sweepFn to get residual (stored in self.error[2])
        2. If error[2] > 1. and dt > dtMin:
           - Call failFn
           - Increment nrej
           - Reset variables via _resetVariablesToOld()
           - Reduce dt
           - Loop back to try again
        3. Otherwise:
           - Calculate dtNext using PID formula on self.error array
           - Update self.error history (error[0]=error[1], error[1]=error[2])
           - Return (dt, dtNext)
        """
        ctx = _StepContext._fromKwargs(kwargs)

        while True:
            self.error[2] = sweepFn(vardata=self.vardata, dt=dt, *args, **kwargs)

            if ctx is not None:
                ctx.record_error(self.error[2])
                ctx.dt = dt
                ctx.dtPrev = dtPrev

            # omitting nsa > nsaMax check since it's unclear from
            # the paper what it's supposed to do
            if self.error[2] > 1. and dt > self.dtMin:
                # reject the timestep
                failFn(vardata=self.vardata, dt=dt, *args, **kwargs)

                self.nrej += 1

                self._resetVariablesToOld()

                if ctx is not None:
                    ctx.mark_rejected()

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

        if ctx is not None:
            ctx.mark_accepted(dtNext=dtNext)

        return dt, dtNext

__test__ = {
    "PIDStepper_tests": """
Tests for PIDStepper rejection, rollback, and error independence.

Test 1: PIDStepper.error is independent of _StepContext.
The self.error array is the SOLE source of truth for:
- accept/reject decisions
- dtNext calculation
- error history updates
_StepContext is only for diagnostic recording.

>>> from fipy.steppers import PIDStepper
>>> from fipy.steppers.stepper import _StepContext
>>>
>>> error_values = [2.5, 0.5]  # first reject (2.5 > 1), then accept (0.5 < 1)
>>> call_count = [0]
>>>
>>> def mock_sweepFn(vardata, dt, *args, **kwargs):
...     idx = call_count[0]
...     call_count[0] += 1
...     return error_values[min(idx, len(error_values)-1)]
>>>
>>> def mock_failFn(vardata, dt, *args, **kwargs):
...     pass
>>>
>>> from fipy import Grid1D, CellVariable, DiffusionTerm
>>> mesh = Grid1D(nx=3)
>>> var = CellVariable(mesh=mesh, value=[1, 2, 3], hasOld=True)
>>> eqn = DiffusionTerm(coeff=1.)
>>> vardata = [(var, eqn, ())]
>>>
>>> stepper_with_ctx = PIDStepper(vardata=vardata)
>>> stepper_with_ctx.dtMin = 0.001
>>> stepper_with_ctx.elapsed = 0.0
>>> initial_error_with = stepper_with_ctx.error[:]
>>>
>>> stepper_without_ctx = PIDStepper(vardata=vardata)
>>> stepper_without_ctx.dtMin = 0.001
>>> stepper_without_ctx.elapsed = 0.0
>>> initial_error_without = stepper_without_ctx.error[:]
>>>
>>> print(initial_error_with == initial_error_without)
True
>>>
>>> ctx = _StepContext(dt=1.0, dtPrev=1.0, dtMin=0.001, elapsed=0.0)
>>> call_count[0] = 0
>>> dt1, dtNext1 = stepper_with_ctx._step(dt=1.0, dtPrev=1.0,
...                                       sweepFn=mock_sweepFn,
...                                       failFn=mock_failFn,
...                                       _stepContext=ctx)
>>>
>>> call_count[0] = 0
>>> dt2, dtNext2 = stepper_without_ctx._step(dt=1.0, dtPrev=1.0,
...                                           sweepFn=mock_sweepFn,
...                                           failFn=mock_failFn)
>>>
>>> print(stepper_with_ctx.error == stepper_without_ctx.error)
True
>>> print(dtNext1 == dtNext2)
True
>>> print(ctx.nrejections)
1
>>> print(ctx.success)
True
>>> print(ctx.error_history)
(2.5, 0.5)

Test 2: PIDStepper uses _resetVariablesToOld() for rollback.
When a step is rejected, variables are rolled back using the
encapsulated _resetToOld() method rather than directly calling
var.setValue(var.old).

>>> from fipy import Grid1D, CellVariable, DiffusionTerm
>>> from fipy.steppers import PIDStepper
>>>
>>> mesh = Grid1D(nx=3)
>>> var = CellVariable(mesh=mesh, value=[1, 2, 3], hasOld=True)
>>> var.updateOld()
>>>
>>> var.setValue([10, 20, 30])
>>> from fipy.tools import numerix
>>> print(numerix.allequal(var.value, [10, 20, 30]))
1
>>>
>>> eqn = DiffusionTerm(coeff=1.)
>>> vardata = [(var, eqn, ())]
>>> stepper = PIDStepper(vardata=vardata)
>>>
>>> stepper._resetVariablesToOld()
>>> print(numerix.allequal(var.value, [1, 2, 3]))
1
"""
}

def _test():
    import fipy.tests.doctestPlus
    return fipy.tests.doctestPlus.testmod()

if __name__ == "__main__":
    _test()
