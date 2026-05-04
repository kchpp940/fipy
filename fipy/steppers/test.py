__docformat__ = 'restructuredtext'

__all__ = []

from fipy.tests.doctestPlus import _LateImportDocTestSuite
import fipy.tests.testProgram

def _suite():
    return _LateImportDocTestSuite(
        docTestModuleNames = (
            'fipy.steppers.stepper',
            'fipy.steppers.pidStepper',
            'fipy.steppers.pseudoRKQSStepper'
        ))

if __name__ == '__main__':
    fipy.tests.testProgram.main(defaultTest='_suite')
