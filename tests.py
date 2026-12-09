import unittest
import numpy as np
from main import *

class Test(unittest.TestCase):
    def test_dft(self):
        arr1 = np.zeros((2,1), dtype=complex)
        arr1[0] = 0
        arr1[1] = 1
        arr2 = np.zeros((2,1), dtype=complex)
        arr2[0] = 1
        arr2[1] = -1
        np.testing.assert_allclose(disc_ft(arr1), arr2, rtol=1e-12, atol=1e-12)

    def test_inv_dft(self):
        arr1 = np.zeros((2,1), dtype=complex)
        arr1[0] = 0
        arr1[1] = 1
        arr2 = np.zeros((2,1), dtype=complex)
        arr2[0] = 1
        arr2[1] = -1
        np.testing.assert_allclose(arr1, inv_disc_ft(arr2), rtol=1e-12, atol=1e-12)

    def test_unity_dft(self):
        inp = np.zeros((2,1), dtype=complex)
        inp[0] = 0
        inp[1] = 1
        np.testing.assert_allclose(inv_disc_ft(disc_ft(inp)), inp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(disc_ft(inv_disc_ft(inp)), inp, rtol=1e-12, atol=1e-12)
