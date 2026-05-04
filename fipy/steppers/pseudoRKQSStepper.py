from fipy.steppers.stepper import Stepper, _StepContext
from fipy.tools.decorators import deprecate

__all__ = ["PseudoRKQSStepper"]

@deprecate(version="4.0",
           message="Use the :term:`steppyngstounes` package instead.")
class PseudoRKQSStepper(Stepper):
    """
    Adaptive stepper based on the ``rkqs`` (Runge-Kutta
    "quality-controlled" stepper) algorithm of Numerical Recipes in C: 2nd
    Edition, Section 16.2.

    Not really appropriate, since we're not doing Runge-Kutta steps
    in the first place, but works OK.
    """
    def __init__(self, vardata=(), safety=0.9, pgrow=-0.2, pshrink=-0.25, errcon=1.89e-4):
        Stepper.__init__(self, vardata=vardata)
        self.safety = safety
        self.pgrow = pgrow
        self.pshrink = pshrink
        self.errcon = errcon

    def _resetVariablesToOld(self):
        """Reset all variables to their old values.

        Uses Variable's internal _resetToOld() method rather than
        directly calling setValue(var.old), preserving encapsulation.

        This is called when a time step is rejected and needs to be
        retried with a smaller dt.
        """
        for var, eqn, bcs in self.vardata:
            var._resetToOld()

    def _step(self, dt, dtPrev, sweepFn, failFn, *args, **kwargs):
        """Perform a single adaptive time step.

        Control flow (unchanged):
        1. Call sweepFn to get residual
        2. If residual > 1.:
           - Call failFn
           - Reset variables via _resetVariablesToOld()
           - Reduce dt
           - Loop back to try again
        3. Otherwise:
           - Calculate dtNext
           - Return (dt, dtNext)

        The `_StepContext` (if provided) is only for diagnostic
        recording and does NOT affect any decisions.
        """
        ctx = _StepContext._fromKwargs(kwargs)
        residual = 1e100

        while residual > 1.:
            residual = sweepFn(vardata=self.vardata, dt=dt, *args, **kwargs)

            if ctx is not None:
                ctx.record_residual(residual)
                ctx.dt = dt
                ctx.dtPrev = dtPrev

            if residual > 1.:
                # step failed
                failFn(vardata=self.vardata, dt=dt, *args, **kwargs)

                self._resetVariablesToOld()

                if ctx is not None:
                    ctx.mark_rejected()

                for var, eqn, bcs in self.vardata:
                    dt = max(self.safety * dt * residual**self.pgrow, 0.1 * dt)

                dt = self._lowerBound(dt)

        if residual > self.errcon:
            dtNext = dt * self.safety * residual**self.pshrink
        else:
            dtNext = 5 * dt

        if ctx is not None:
            ctx.mark_accepted(dtNext=dtNext)

        return dt, dtNext
