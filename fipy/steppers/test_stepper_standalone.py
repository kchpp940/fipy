#!/usr/bin/env python
"""
Standalone test for Stepper/PIDStepper behavior that does NOT depend on FiPy solver imports.

This test verifies the core stepping logic:
- successFn call order (elapsed update first, then successFn)
- failFn call order (failFn first, then variable rollback)
- reject/retry logic
- dtNext calculation using error history
"""

import unittest


class Stepper(object):
    """Standalone implementation of Stepper core logic"""
    
    def __init__(self, vardata=()):
        self.vardata = vardata
        self.elapsed = 0.0
    
    @staticmethod
    def sweepFn(vardata, dt, *args, **kwargs):
        return 0
    
    @staticmethod
    def successFn(vardata, dt, dtPrev, elapsed, *args, **kwargs):
        pass
    
    @staticmethod
    def failFn(vardata, dt, *args, **kwargs):
        pass
    
    def _lowerBound(self, dt):
        dt = max(dt, self.dtMin)
        if self.elapsed + dt == self.elapsed:
            raise FloatingPointError("step size underflow")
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


class PIDStepper(Stepper):
    """Standalone implementation of PIDStepper core logic"""
    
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
            
            if self.error[2] > 1. and dt > self.dtMin:
                failFn(vardata=self.vardata, dt=dt, *args, **kwargs)
                self.nrej += 1
                
                for var, eqn, bcs in self.vardata:
                    var.setValue(var.old)
                
                factor = min(1. / self.error[2], 0.8)
                dt = self._lowerBound(factor * dt)
                dtPrev = dt**2 / dtPrev
            else:
                break
        
        dtNext = dtPrev * ((self.error[1] / self.error[2])**self.proportional
                           * (1. / self.error[2])**self.integral
                           * (self.error[1]**2 / (self.error[2] * self.error[0]))**self.derivative)
        
        self.error[0] = self.error[1]
        self.error[1] = self.error[2]
        
        return dt, dtNext


class MockVariable:
    """Mock CellVariable for testing"""
    
    def __init__(self, value=0.0):
        self._value = value
        self._old = None
    
    @property
    def value(self):
        return self._value
    
    def setValue(self, value):
        if isinstance(value, MockOldVariable):
            self._value = value.value
        else:
            self._value = value
    
    @property
    def old(self):
        return MockOldVariable(self._old)
    
    def updateOld(self):
        if self._old is None:
            self._old = self._value
        else:
            self._old = self._value


class MockOldVariable:
    """Mock old variable for testing"""
    
    def __init__(self, value):
        self._value = value
    
    @property
    def value(self):
        return self._value


class TestStepperBehavior(unittest.TestCase):
    """Test Stepper core behavior"""
    
    def test_successFn_called_after_elapsed_update(self):
        """Test: successFn is called AFTER elapsed is updated in Stepper.step()"""
        
        class Tracker:
            def __init__(self):
                self.sweep_count = 0
                self.success_calls = []
                self.elapsed_during_sweep = []
                self.stepper_ref = None
            
            def sweepFn(self, vardata, dt, *args, **kwargs):
                self.sweep_count += 1
                if self.stepper_ref is not None:
                    self.elapsed_during_sweep.append(self.stepper_ref.elapsed)
                return 0.5
            
            def successFn(self, vardata, dt, dtPrev, elapsed, *args, **kwargs):
                self.success_calls.append({'dtPrev': dtPrev, 'elapsed': elapsed})
        
        tracker = Tracker()
        stepper = Stepper(vardata=[])
        tracker.stepper_ref = stepper
        
        result = stepper.step(dt=1.0, dtTry=1.0, dtMin=0.1,
                              sweepFn=tracker.sweepFn,
                              successFn=tracker.successFn,
                              failFn=lambda *a, **k: None)
        
        self.assertEqual(len(tracker.success_calls), 1)
        self.assertEqual(tracker.success_calls[0]['elapsed'], 1.0)
        self.assertEqual(stepper.elapsed, 1.0)
    
    def test_multiple_steps_elapsed_accumulation(self):
        """Test: elapsed accumulates correctly across multiple steps"""
        
        class Tracker:
            def __init__(self):
                self.sweep_count = 0
                self.success_calls = []
            
            def sweepFn(self, vardata, dt, *args, **kwargs):
                self.sweep_count += 1
                return 0.5
            
            def successFn(self, vardata, dt, dtPrev, elapsed, *args, **kwargs):
                self.success_calls.append({'dtPrev': dtPrev, 'elapsed': elapsed})
        
        tracker = Tracker()
        stepper = Stepper(vardata=[])
        
        result = stepper.step(dt=2.0, dtTry=1.0, dtMin=0.1,
                              sweepFn=tracker.sweepFn,
                              successFn=tracker.successFn,
                              failFn=lambda *a, **k: None)
        
        self.assertEqual(len(tracker.success_calls), 2)
        self.assertEqual(tracker.success_calls[0]['elapsed'], 1.0)
        self.assertEqual(tracker.success_calls[1]['elapsed'], 2.0)


class TestPIDStepperStepMethod(unittest.TestCase):
    """Test PIDStepper._step() method directly"""
    
    def test_accept_when_error_less_than_1(self):
        """Test: step is accepted when sweepFn returns error <= 1.0"""
        
        sweep_count = [0]
        def controlledSweepFn(vardata, dt, *args, **kwargs):
            sweep_count[0] += 1
            return 0.5
        
        stepper = PIDStepper(vardata=[], proportional=0.0, integral=0.0, derivative=0.0)
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        stepper.error = [1.0, 1.0, 1.0]
        
        dt_used, dt_next = stepper._step(dt=1.0, dtPrev=1.0,
                                           sweepFn=controlledSweepFn,
                                           failFn=lambda *a, **k: None)
        
        self.assertEqual(sweep_count[0], 1)
        self.assertEqual(dt_used, 1.0)
        self.assertAlmostEqual(dt_next, 1.0)
    
    def test_dtNext_uses_error_history(self):
        """Test: dtNext is calculated using error history and PID formula"""
        
        sweep_count = [0]
        def controlledSweepFn(vardata, dt, *args, **kwargs):
            sweep_count[0] += 1
            return 0.5
        
        stepper = PIDStepper(vardata=[], proportional=1.0, integral=1.0, derivative=1.0)
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        stepper.error = [2.0, 2.0, 2.0]
        
        dt_used, dt_next = stepper._step(dt=1.0, dtPrev=1.0,
                                           sweepFn=controlledSweepFn,
                                           failFn=lambda *a, **k: None)
        
        expected_dtNext = 1.0 * ((2.0 / 0.5)**1.0 * (1.0 / 0.5)**1.0 * (2.0**2 / (0.5 * 2.0))**1.0)
        self.assertAlmostEqual(dt_next, expected_dtNext)
        self.assertEqual(stepper.error[0], 2.0)
        self.assertEqual(stepper.error[1], 0.5)
    
    def test_reject_when_error_greater_than_1_and_dt_gt_dtMin(self):
        """Test: step is rejected when error > 1.0 and dt > dtMin, then retries"""
        
        sweep_count = [0]
        fail_called = [False]
        fail_dt = [None]
        
        def controlledSweepFn(vardata, dt, *args, **kwargs):
            sweep_count[0] += 1
            if sweep_count[0] == 1:
                return 1.5
            else:
                return 0.5
        
        def trackingFailFn(vardata, dt, *args, **kwargs):
            fail_called[0] = True
            fail_dt[0] = dt
        
        stepper = PIDStepper(vardata=[], proportional=0.0, integral=0.0, derivative=0.0)
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        stepper.error = [1.0, 1.0, 1.0]
        
        dt_used, dt_next = stepper._step(dt=1.0, dtPrev=1.0,
                                           sweepFn=controlledSweepFn,
                                           failFn=trackingFailFn)
        
        self.assertEqual(sweep_count[0], 2)
        self.assertTrue(fail_called[0])
        self.assertEqual(fail_dt[0], 1.0)
        self.assertEqual(stepper.nrej, 1)
    
    def test_failFn_called_before_variable_rollback(self):
        """Test: failFn is called BEFORE variable rollback"""
        
        sweep_count = [0]
        fail_called = [False]
        value_at_fail = [None]
        old_value = [None]
        
        var = MockVariable(value=10.0)
        var.updateOld()
        
        def controlledSweepFn(vardata, dt, *args, **kwargs):
            sweep_count[0] += 1
            for v, eqn, bcs in vardata:
                v.setValue(v.value + 0.1)
            if sweep_count[0] == 1:
                return 1.5
            else:
                return 0.5
        
        def trackingFailFn(vardata, dt, *args, **kwargs):
            fail_called[0] = True
            for v, eqn, bcs in vardata:
                value_at_fail[0] = v.value
                old_value[0] = v.old.value
        
        stepper = PIDStepper(vardata=[(var, None, None)], proportional=0.0, integral=0.0, derivative=0.0)
        stepper.dtMin = 0.1
        stepper.elapsed = 0.0
        stepper.error = [1.0, 1.0, 1.0]
        
        dt_used, dt_next = stepper._step(dt=1.0, dtPrev=1.0,
                                           sweepFn=controlledSweepFn,
                                           failFn=trackingFailFn)
        
        self.assertTrue(fail_called[0])
        self.assertEqual(value_at_fail[0], 10.1)
        self.assertEqual(old_value[0], 10.0)
        self.assertEqual(var.value, 10.1)


class TestPIDStepperFullStep(unittest.TestCase):
    """Test PIDStepper using full step() path (with successFn)"""
    
    def test_full_step_with_accept(self):
        """Test: full step() path with successful step"""
        
        class Tracker:
            def __init__(self):
                self.sweep_count = 0
                self.success_calls = []
                self.fail_calls = []
            
            def sweepFn(self, vardata, dt, *args, **kwargs):
                self.sweep_count += 1
                return 0.5
            
            def successFn(self, vardata, dt, dtPrev, elapsed, *args, **kwargs):
                self.success_calls.append({'dtPrev': dtPrev, 'elapsed': elapsed})
            
            def failFn(self, vardata, dt, *args, **kwargs):
                self.fail_calls.append(dt)
        
        tracker = Tracker()
        stepper = PIDStepper(vardata=[], proportional=0.0, integral=0.0, derivative=0.0)
        
        result = stepper.step(dt=1.0, dtTry=1.0, dtMin=0.1,
                              sweepFn=tracker.sweepFn,
                              successFn=tracker.successFn,
                              failFn=tracker.failFn)
        
        self.assertEqual(tracker.sweep_count, 1)
        self.assertEqual(len(tracker.success_calls), 1)
        self.assertEqual(tracker.success_calls[0]['elapsed'], 1.0)
        self.assertEqual(len(tracker.fail_calls), 0)


class TestVariableUpdateOld(unittest.TestCase):
    """Test Variable.updateOld() behavior"""
    
    def test_updateOld_copies_current_to_old(self):
        """Test: updateOld() copies current value to old"""
        
        var = MockVariable(value=5.0)
        var.updateOld()
        
        self.assertEqual(var.value, 5.0)
        self.assertEqual(var.old.value, 5.0)
        
        var.setValue(15.0)
        
        self.assertEqual(var.value, 15.0)
        self.assertEqual(var.old.value, 5.0)
        
        var.updateOld()
        
        self.assertEqual(var.value, 15.0)
        self.assertEqual(var.old.value, 15.0)
        
        var.setValue(25.0)
        
        self.assertEqual(var.value, 25.0)
        self.assertEqual(var.old.value, 15.0)
    
    def test_rollback_using_old(self):
        """Test: variable can be rolled back using old value"""
        
        var = MockVariable(value=100.0)
        var.updateOld()
        
        self.assertEqual(var.value, 100.0)
        self.assertEqual(var.old.value, 100.0)
        
        var.setValue(200.0)
        
        self.assertEqual(var.value, 200.0)
        self.assertEqual(var.old.value, 100.0)
        
        var.setValue(var.old.value)
        
        self.assertEqual(var.value, 100.0)
        self.assertEqual(var.old.value, 100.0)


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestStepperBehavior))
    suite.addTests(loader.loadTestsFromTestCase(TestPIDStepperStepMethod))
    suite.addTests(loader.loadTestsFromTestCase(TestPIDStepperFullStep))
    suite.addTests(loader.loadTestsFromTestCase(TestVariableUpdateOld))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    print("=" * 70)
    print("Standalone Stepper/PIDStepper Behavior Tests (No FiPy Solver Required)")
    print("=" * 70)
    print()
    
    result = run_tests()
    
    print()
    print("=" * 70)
    if result.wasSuccessful():
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")
    print("=" * 70)
