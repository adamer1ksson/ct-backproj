import unittest
import numpy as np
from main import *

class Test(unittest.TestCase):
    def test1(self):
        arr1 = np.zeros((2,1))
        arr1[0] = 0
        arr1[1] = 1
        arr2 = np.zeros((2,1))
        arr2[0] = 1
        arr2[1] = -1
        np.testing.assert_allclose(disc_ft(arr1), arr2)
