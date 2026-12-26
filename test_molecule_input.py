"""Unit tests for SMILES 3D structure generation and validation."""

import unittest

import numpy as np

from molecule_input import from_smiles


class MoleculeInputTest(unittest.TestCase):
    def test_ethanol_determinism_centering_and_charge_preservation(self):
        ethanol = from_smiles("CCO")
        self.assertEqual(ethanol, from_smiles("CCO"))
        self.assertEqual(ethanol["charge"], 0)
        self.assertEqual(ethanol["multiplicity"], 1)
        self.assertEqual(len(ethanol["elements"]), 9)
        self.assertEqual(ethanol["formula"], "C2H6O")
        np.testing.assert_allclose(np.mean(ethanol["coordinates"], axis=0), [0.0, 0.0, 0.0], atol=1e-6)
        ion = from_smiles("C[NH3+]")
        self.assertEqual(ion["charge"], 1)
        self.assertEqual(ion["multiplicity"], 1)
        self.assertEqual(len(ion["elements"]), 8)
        radical = from_smiles("[CH3]")
        self.assertEqual(radical["charge"], 0)
        self.assertEqual(radical["multiplicity"], 2)
        self.assertEqual(len(radical["elements"]), 4)

    def test_disconnected_fragments_separated_cleanly(self):
        dimer = from_smiles("O.O")
        coords = np.asarray(dimer["coordinates"])
        # RDKit orders heavy atoms first (O0, O1) followed by added hydrogens.
        frag0 = [i for i in range(len(coords)) if np.linalg.norm(coords[i] - coords[0]) < 1.5]
        frag1 = [i for i in range(len(coords)) if i not in frag0]
        self.assertEqual((len(frag0), len(frag1)), (3, 3))
        cross_dist = np.linalg.norm(coords[frag0, None, :] - coords[None, frag1, :], axis=-1)
        self.assertGreaterEqual(float(cross_dist.min()), 3.49)
        self.assertGreaterEqual(float(coords[frag1, 0].min() - coords[frag0, 0].max()), 3.49)
        self.assertIn("3.5 Å apart", dimer["source"])

    def test_preserves_chirality_and_truncates_long_names(self):
        r_mol = from_smiles("C[C@H](O)F")
        s_mol = from_smiles("C[C@@H](O)F")
        self.assertNotEqual(r_mol["smiles"], s_mol["smiles"])
        long_alkane = from_smiles("C" * 35)
        self.assertEqual(long_alkane["name"], "SMILES molecule")

    def test_rejects_invalid_wildcard_isotope_and_boundary_smiles(self):
        for bad in ("", 123, "not_a_smiles", "C*", "[13CH4]", "CCO extra", "[He]", "[Rn]", "C" * 90, "[O-]" * 11, "C" * 4097):
            with self.subTest(smiles=bad), self.assertRaises(ValueError):
                from_smiles(bad)


if __name__ == "__main__":
    unittest.main()
