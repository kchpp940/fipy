from fipy.steppers.stepper import Stepper, _get_stepper_diagnostics
from fipy.tools.decorators import deprecate

__all__ = ["PIDStepper"]


def _get_pid_dt_source():
    from fipy.tools.timeStepDiagnostics import TimeStepSource
    return TimeStepSource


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
        diagnostics = _get_stepper_diagnostics(self.vardata)
        substep_counter = 0

        while True:
            substep_counter += 1

            if diagnostics:
                TimeStepSource = _get_pid_dt_source()
                diagnostics.record_stepper_attempt(
                    dt_tried=dt,
                    substep_number=substep_counter
                )
                diagnostics.record_dt_source(TimeStepSource.STEPPER_RETRY if substep_counter > 1 else TimeStepSource.STEPPER)

            self.error[2] = sweepFn(vardata=self.vardata, dt=dt, *args, **kwargs)

            if diagnostics:
                diagnostics.record_residual(self.error[2])

            # omitting nsa > nsaMax check since it's unclear from
            # the paper what it's supposed to do
            if self.error[2] > 1. and dt > self.dtMin:
                # reject the timestep
                failFn(vardata=self.vardata, dt=dt, *args, **kwargs)

                self.nrej += 1

                for var, eqn, bcs in self.vardata:
                    var.setValue(var.old)

                if diagnostics:
                    TimeStepSource = _get_pid_dt_source()
                    diagnostics.record_stepper_reject(
                        dt_tried=dt,
                        error=self.error[2],
                        retry_count=substep_counter
                    )

                factor = min(1. / self.error[2], 0.8)

                dt = self._lowerBound(factor * dt)

                dtPrev = dt**2 / dtPrev
            else:
                # step succeeded
                break

        dtNext = dtPrev * ((self.error[1] / self.error[2])**self.proportional
                           * (1. / self.error[2])**self.integral
                           * (self.error[1]**2 / (self.error[2] * self.error[0]))**self.derivative)

        if diagnostics:
            TimeStepSource = _get_pid_dt_source()
            diagnostics.record_stepper_accept(
                dt_accepted=dt,
                dt_next=dtNext,
                error=self.error[2],
                error_history=self.error
            )

        self.error[0] = self.error[1]
        self.error[1] = self.error[2]

        return dt, dtNext
