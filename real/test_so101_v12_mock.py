"""Run the existing fake-bus safety suite with the actual V12 model; no hardware IO."""
import unittest
from unittest.mock import patch
import test_so101_neural_mock as existing
import so101_neural_policy_gui as gui

class V12Runner(existing.MockRunner):
    def setUp(self):
        super().setUp()
        for name,value in dict(POLICY_VERSION='V12',
            CHECKPOINT=gui.ROOT/'logs/rsl_rl/so101_soft_recovery_v12/2026-12-16_18-10-06_soft_slew_physical_effort/model_399.pt',
            HASH='d9fd4d10cd7ea4f3cbb7e6c79483d2df919450312695f8ce2369ef955ec15409').items():
            p=patch.object(gui,name,value);p.start();self.addCleanup(p.stop)

if __name__=='__main__':unittest.main()
