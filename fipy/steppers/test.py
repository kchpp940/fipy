__all__ = []

import unittest
import warnings

from fipy.tests.doctestPlus import _LateImportDocTestSuite
import fipy.tests.testProgram


class _BehavioralTestCase(unittest.TestCase):
    """
    Base class for behavioral regression tests.
    Tests verify behavior by observing side effects, not by checking source code.
    """
    def setUp(self):
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        
        from fipy import Grid1D, CellVariable, TransientTerm, DiffusionTerm
        from fipy.tools import numerix
        
        self.m = Grid1D(nx=5)
        self.v = CellVariable(mesh=self.m, name="v", value=0., hasOld=True)
        self.v.constrain(0., self.m.facesLeft)
        self.v.constrain(1., self.m.facesRight)
        self.eq = TransientTerm() == DiffusionTerm(coeff=1.)
        self.numerix = numerix


class StepperBehavioralTest(_BehavioralTestCase):
    """
    Behavioral tests for Stepper behavior contract.
    """
    
    def test_successFn_called_after_step_acceptance(self):
        """
        successFn should be called AFTER sweep and after elapsed time update.
        """
        from fipy.steppers.stepper import Stepper
        
        call_events = []
        
        def tracking_sweepFn(vardata, dt, *args, **kwargs):
            call_events.append(('sweep', dt))
            return 0.1
        
        def tracking_successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs):
            call_events.append(('success', dtPrev, elapsed))
        
        stepper = Stepper(vardata=[(self.v, self.eq, ())])
        self.v.setValue(0.0)
        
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
        self.assertEqual(event_order, ['sweep', 'success'])
        
        success_event = [e for e in call_events if e[0] == 'success'][0]
        elapsed_at_success = success_event[2]
        self.assertGreater(elapsed_at_success, 0)
    
    def test_variable_old_semantics(self):
        """
        Variable.old value should not be modified when current value changes.
        Only updateOld() should modify old value.
        """
        from fipy import CellVariable
        
        v_test = CellVariable(mesh=self.m, name="v_test", value=100., hasOld=True)
        v_test.updateOld()
        old_snapshot = v_test.old.value.copy()
        
        v_test.setValue(200.)
        self.assertTrue(self.numerix.allclose(v_test.old.value, old_snapshot))
        
        v_test.setValue(300.)
        self.assertTrue(self.numerix.allclose(v_test.old.value, old_snapshot))
        
        v_test.updateOld()
        self.assertTrue(self.numerix.allclose(v_test.old.value, 300.))
    
    def test_sweepFn_callable(self):
        """
        Stepper.sweepFn should be callable.
        """
        from fipy.steppers.stepper import Stepper
        
        stepper = Stepper(vardata=[(self.v, self.eq, ())])
        self.assertTrue(callable(stepper.sweepFn))
    
    def test_successFn_receives_correct_elapsed(self):
        """
        successFn should receive correct elapsed time.
        """
        from fipy.steppers.stepper import Stepper
        
        call_events = []
        
        def tracking_sweepFn(vardata, dt, *args, **kwargs):
            call_events.append(('sweep', dt))
            return 0.1
        
        def tracking_successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs):
            call_events.append(('success', dtPrev, elapsed))
        
        stepper = Stepper(vardata=[(self.v, self.eq, ())])
        self.v.setValue(0.0)
        
        dt_prev_out, dt_try_out = stepper.step(
            dt=1.0,
            dtTry=1.0,
            dtMin=0.01,
            dtPrev=0.5,
            sweepFn=tracking_sweepFn,
            successFn=tracking_successFn,
            failFn=lambda **kw: None
        )
        
        success_events = [e for e in call_events if e[0] == 'success']
        self.assertEqual(len(success_events), 1)
        
        final_elapsed = success_events[-1][2]
        self.assertTrue(self.numerix.allclose(final_elapsed, 1.0))


class PIDStepperBehavioralTest(_BehavioralTestCase):
    """
    Behavioral tests for PIDStepper behavior contract.
    """
    
    def test_accept_when_residual_le_1(self):
        """
        When sweepFn returns residual <= 1.0, step should be accepted.
        failFn should NOT be called, nrej should NOT increase.
        """
        from fipy.steppers.pidStepper import PIDStepper
        
        class ResidualController:
            def __init__(self):
                self.residuals = [0.5]
                self.index = 0
            
            def __call__(self, vardata, dt, *args, **kwargs):
                if self.index < len(self.residuals):
                    r = self.residuals[self.index]
                    self.index += 1
                    return r
                return 0.1
        
        self.v.setValue(1.0)
        self.v.updateOld()
        
        controller = ResidualController()
        
        stepper = PIDStepper(vardata=[(self.v, self.eq, ())])
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        
        class State:
            fail_called = False
        
        def on_fail(**kw):
            State.fail_called = True
        
        initial_nrej = stepper.nrej
        dtPrev, dtNext = stepper._step(
            dt=1.0, dtPrev=1.0,
            sweepFn=controller,
            failFn=on_fail
        )
        
        self.assertFalse(State.fail_called)
        self.assertEqual(stepper.nrej, initial_nrej)
    
    def test_reject_when_residual_gt_1_and_dt_gt_dtMin(self):
        """
        When sweepFn returns residual > 1.0 and dt > dtMin, step should be rejected.
        failFn should be called, nrej should increase.
        """
        from fipy.steppers.pidStepper import PIDStepper
        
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
        
        self.v.setValue(2.0)
        self.v.updateOld()
        self.v.setValue(5.0)
        
        controller = RejectThenAcceptController()
        
        stepper = PIDStepper(vardata=[(self.v, self.eq, ())])
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        
        events = []
        def tracking_sweep(**kw):
            events.append(('sweep',))
            return controller(**kw)
        
        def tracking_fail(**kw):
            events.append(('fail',))
        
        initial_nrej = stepper.nrej
        dtPrev, dtNext = stepper._step(
            dt=1.0, dtPrev=1.0,
            sweepFn=tracking_sweep,
            failFn=tracking_fail
        )
        
        self.assertGreater(stepper.nrej, initial_nrej)
        self.assertIn(('fail',), events)
    
    def test_failFn_called_before_rollback(self):
        """
        failFn should be called BEFORE variable rollback.
        During failFn, variable should have modified value, not old value.
        After _step, variable should be rolled back to old value.
        """
        from fipy.steppers.pidStepper import PIDStepper
        
        class RejectOnceController:
            def __init__(self):
                self.rejected = False
            
            def __call__(self, vardata, dt, *args, **kwargs):
                if not self.rejected:
                    self.rejected = True
                    return 2.0
                return 0.5
        
        self.v.setValue(100.0)
        self.v.updateOld()
        old_val = self.v.value.copy()
        modified_val = 200.0
        self.v.setValue(modified_val)
        
        controller = RejectOnceController()
        
        stepper = PIDStepper(vardata=[(self.v, self.eq, ())])
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        
        class State:
            value_during_fail = None
        
        def capture_during_fail(**kw):
            State.value_during_fail = self.v.value.copy()
        
        dtPrev, dtNext = stepper._step(
            dt=1.0, dtPrev=1.0,
            sweepFn=controller,
            failFn=capture_during_fail
        )
        
        self.assertTrue(self.numerix.allclose(State.value_during_fail, modified_val))
        self.assertTrue(self.numerix.allclose(self.v.value, old_val))
    
    def test_failFn_readonly_rollback_to_var_old(self):
        """
        If failFn is read-only (only records state), rollback should return to var.old.
        failFn should not affect the rollback target.
        """
        from fipy.steppers.pidStepper import PIDStepper
        
        class RejectOnceReadonlyController:
            def __init__(self):
                self.rejected = False
            
            def __call__(self, vardata, dt, *args, **kwargs):
                if not self.rejected:
                    self.rejected = True
                    return 3.0
                return 0.2
        
        self.v.setValue(50.0)
        self.v.updateOld()
        old_val = self.v.value.copy()
        modified_val = 999.0
        self.v.setValue(modified_val)
        
        controller = RejectOnceReadonlyController()
        
        stepper = PIDStepper(vardata=[(self.v, self.eq, ())])
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        
        class State:
            old_value_during_fail = None
            current_value_during_fail = None
        
        def readonly_fail_fn(**kw):
            State.old_value_during_fail = self.v.old.value.copy()
            State.current_value_during_fail = self.v.value.copy()
        
        dtPrev, dtNext = stepper._step(
            dt=1.0, dtPrev=1.0,
            sweepFn=controller,
            failFn=readonly_fail_fn
        )
        
        self.assertTrue(self.numerix.allclose(State.old_value_during_fail, old_val))
        self.assertTrue(self.numerix.allclose(State.current_value_during_fail, modified_val))
        self.assertTrue(self.numerix.allclose(self.v.value, old_val))
    
    def test_dtNext_depends_only_on_error_history(self):
        """
        dtNext should depend only on error history, not on solver.convergence.
        dtNext = dtPrev * ((e1/e2)^prop * (1/e2)^integ * (e1^2/(e2*e0))^deriv)
        """
        from fipy.steppers.pidStepper import PIDStepper
        
        class FixedResidualController:
            def __init__(self, residual):
                self.residual = residual
            
            def __call__(self, vardata, dt, *args, **kwargs):
                return self.residual
        
        self.v.setValue(0.0)
        self.v.updateOld()
        
        controller = FixedResidualController(0.5)
        
        stepper = PIDStepper(
            vardata=[(self.v, self.eq, ())],
            proportional=0.075,
            integral=0.175,
            derivative=0.01
        )
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        stepper.error = [1.0, 1.0, 1.0]
        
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
        
        dtPrev_out, dtNext_out = stepper._step(
            dt=1.0, dtPrev=dtPrev_in,
            sweepFn=controller,
            failFn=lambda **kw: None
        )
        
        self.assertTrue(self.numerix.allclose(dtNext_out, expected_dtNext, rtol=1e-10))
    
    def test_reject_then_accept_full_flow(self):
        """
        Full flow: reject twice, then accept.
        Verify nrej count, error history update, and dtNext calculation.
        
        Sequence:
        1. dt=1.0, residual=2.5 (>1.0) -> reject, nrej++, dt=1.0*min(1/2.5,0.8)=0.4
        2. dt=0.4, residual=1.8 (>1.0) -> reject, nrej++, dt=0.4*min(1/1.8,0.8)≈0.2222
        3. dt≈0.2222, residual=0.4 (<=1.0) -> accept, compute dtNext
        
        Error history after accept:
        - error[0] = previous error[1] = 1.0
        - error[1] = error[2] = 0.4 (accepted residual)
        """
        from fipy.steppers.pidStepper import PIDStepper
        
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
        
        self.v.setValue(10.0)
        self.v.updateOld()
        
        controller = RejectTwiceThenAcceptController()
        
        stepper = PIDStepper(
            vardata=[(self.v, self.eq, ())],
            proportional=0.075,
            integral=0.175,
            derivative=0.01
        )
        stepper.dtMin = 0.001
        stepper.elapsed = 0.0
        stepper.error = [1.0, 1.0, 1.0]
        
        initial_nrej = stepper.nrej
        initial_error = stepper.error[:]
        dtPrev_initial = 1.0
        
        class State:
            fail_count = 0
        
        def tracking_fail(**kw):
            State.fail_count += 1
        
        dtPrev_out, dtNext_out = stepper._step(
            dt=1.0, dtPrev=dtPrev_initial,
            sweepFn=controller,
            failFn=tracking_fail
        )
        
        expected_nrej = initial_nrej + 2
        self.assertEqual(stepper.nrej, expected_nrej)
        self.assertEqual(State.fail_count, 2)
        
        expected_error_0 = initial_error[1]
        expected_error_1 = 0.4
        self.assertEqual(stepper.error[0], expected_error_0)
        self.assertEqual(stepper.error[1], expected_error_1)
        self.assertEqual(stepper.error[2], 0.4)
        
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
        
        self.assertTrue(self.numerix.allclose(dtPrev_out, dt_rejected2, rtol=1e-10))
        self.assertTrue(self.numerix.allclose(dtNext_out, expected_dtNext, rtol=1e-10))


def _suite():
    """
    Return test suite containing:
    1. Behavioral tests (unittest.TestCase based)
    2. Doctest-based tests
    """
    suite = unittest.TestSuite()
    
    loader = unittest.TestLoader()
    suite.addTests(loader.loadTestsFromTestCase(StepperBehavioralTest))
    suite.addTests(loader.loadTestsFromTestCase(PIDStepperBehavioralTest))
    
    doctest_suite = _LateImportDocTestSuite(
        docTestModuleNames=('stepper', 'pidStepper'),
        base=__name__
    )
    suite.addTests(doctest_suite)
    
    return suite


if __name__ == '__main__':
    fipy.tests.testProgram.main(defaultTest='_suite')
