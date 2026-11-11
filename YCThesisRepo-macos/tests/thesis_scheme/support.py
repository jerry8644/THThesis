import os
import unittest
from bindings import IMPLEMENTATIONS

class SchemeTestCase(unittest.TestCase):
    def sut(self, name):
        if name not in IMPLEMENTATIONS:
            reason = f"待接上正式功能：{name}"
            if os.environ.get("THESIS_SCHEME_STRICT") == "1":
                self.fail(reason)
            self.skipTest(reason)
        function = IMPLEMENTATIONS[name]
        if not callable(function):
            self.fail(f"Binding is not callable: {name}")
        return function
