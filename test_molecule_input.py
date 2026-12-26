"""Unit tests for SMILES 3D structure generation and validation."""

import unittest

import numpy as np

from molecule_input import from_smiles


class MoleculeInputTest(unittest.TestCase):
    def test_ethanol_and_charge_preservation(self):
        ethanol = from_smiles("CCO")
        self.assertEqual(ethanol["charge"], 0)
        self.assertEqual(len(ethanol["elements"]), 9)
        self.assertEqual(ethanol["formula"], "C2H6O")
        ion = from_smiles("C[NH3+]")
        self.assertEqual(ion["charge"], 1)
        self.assertEqual(len(ion["elements"]), 8)

    def test_disconnected_fragments_separated_cleanly(self):
        dimer = from_smiles("O.O")
        coords = np.asarray(dimer["coordinates"])
        diffs = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diffs, axis=-1)
        np.fill_diagonal(dist, np.inf)
        self.assertGreater(float(dist.min()), 0.8)
        self.assertIn("3.5 Å apart", dimer["source"])

    def test_rejects_invalid_wildcard_and_isotope_smiles(self):
        for bad in ("", "not_a_smiles", "C*", "[13CH4]", "CCO extra"):
            with self.subTest(smiles=bad), self.assertRaises(ValueError):
                from_smiles(bad)


if __name__ == "__main__":
    unittest.main()
