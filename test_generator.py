import struct
import unittest
import generate as generator

class TestGenerator(unittest.TestCase):
    def test_latent(self):
        im=generator.sample(generator.fit())
        self.assertEqual(im.shape,(4,24,24))
        self.assertTrue(((im>=0)&(im<=1)).all())
        self.assertFalse((im[0]==im[1]).all())
