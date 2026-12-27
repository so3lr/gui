// Standard atomic data (H through At, Z = 1..85): ASE masses, element names, CPK/Jmol colors,
// Cordero covalent radii (Å), and Bondi/Mantina/Alvarez van der Waals radii (Å).
export const symbols = [
  "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
  "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
  "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
  "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
  "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
  "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
  "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At",
];

export const masses = [
  1.0, 1.008, 4.002602, 6.94, 9.0121831, 10.81, 12.011, 14.007, 15.999, 18.998403163, 20.1797,
  22.98976928, 24.305, 26.9815385, 28.085, 30.973761998, 32.06, 35.45, 39.948, 39.0983, 40.078,
  44.955908, 47.867, 50.9415, 51.9961, 54.938044, 55.845, 58.933194, 58.6934, 63.546, 65.38,
  69.723, 72.63, 74.921595, 78.971, 79.904, 83.798, 85.4678, 87.62, 88.90584, 91.224,
  92.90637, 95.95, 97.90721, 101.07, 102.9055, 106.42, 107.8682, 112.414, 114.818, 118.71,
  121.76, 127.6, 126.90447, 131.293, 132.90545196, 137.327, 138.90547, 140.116, 140.90766, 144.242,
  144.91276, 150.36, 151.964, 157.25, 158.92535, 162.5, 164.93033, 167.259, 168.93422, 173.054,
  174.9668, 178.49, 180.94788, 183.84, 186.207, 190.23, 192.217, 195.084, 196.966569, 200.592,
  204.38, 207.2, 208.9804, 208.98243, 209.98715,
];

const _names = [
  "Dummy", "Hydrogen", "Helium", "Lithium", "Beryllium", "Boron", "Carbon", "Nitrogen", "Oxygen", "Fluorine", "Neon",
  "Sodium", "Magnesium", "Aluminum", "Silicon", "Phosphorus", "Sulfur", "Chlorine", "Argon", "Potassium", "Calcium",
  "Scandium", "Titanium", "Vanadium", "Chromium", "Manganese", "Iron", "Cobalt", "Nickel", "Copper", "Zinc",
  "Gallium", "Germanium", "Arsenic", "Selenium", "Bromine", "Krypton", "Rubidium", "Strontium", "Yttrium", "Zirconium",
  "Niobium", "Molybdenum", "Technetium", "Ruthenium", "Rhodium", "Palladium", "Silver", "Cadmium", "Indium", "Tin",
  "Antimony", "Tellurium", "Iodine", "Xenon", "Cesium", "Barium", "Lanthanum", "Cerium", "Praseodymium", "Neodymium",
  "Promethium", "Samarium", "Europium", "Gadolinium", "Terbium", "Dysprosium", "Holmium", "Erbium", "Thulium", "Ytterbium",
  "Lutetium", "Hafnium", "Tantalum", "Tungsten", "Rhenium", "Osmium", "Iridium", "Platinum", "Gold", "Mercury",
  "Thallium", "Lead", "Bismuth", "Polonium", "Astatine",
];

// py2Dmol colors for organic/biomolecular elements + standard Jmol CPK colors for all Z = 1..85.
const _hex = [
  "#a0a0a0",
  "#e6e6e6", "#d9ffff", "#cc80ff", "#c2ff00", "#ddacaa", "#a0a0a0", "#3333ff", "#ff4c4c", "#b3ffff", "#b3e3f5",
  "#ab5cf2", "#8aff00", "#bfa6a6", "#d3b496", "#ff8000", "#e5c640", "#1ff01f", "#80d1e3", "#8f40d4", "#3dff00",
  "#e6e6e6", "#bfc2c7", "#a6a6ab", "#8a99c7", "#9c7ac7", "#e06633", "#f090a0", "#50d050", "#c88033", "#7d80b0",
  "#c28f8f", "#668f8f", "#bd80e3", "#f0a136", "#a62929", "#5cb8d1", "#702eb0", "#00ff00", "#94ffff", "#94e0e0",
  "#73c2c9", "#54b5b5", "#3b9e9e", "#248f8f", "#0a7d8c", "#006985", "#c0c0c0", "#ffd98f", "#a67573", "#668080",
  "#9e63b5", "#d47a00", "#940094", "#429eb0", "#57178f", "#00c900", "#70d4ff", "#ffffc7", "#d9ffc7", "#c7ffc7",
  "#a3ffc7", "#8fffc7", "#61ffc7", "#45ffc7", "#30ffc7", "#1fffc7", "#00ff9c", "#00e675", "#00d452", "#00bf38",
  "#00ab24", "#4dc2ff", "#4da6ff", "#2194d6", "#267dab", "#266696", "#175487", "#d0d0e0", "#ffd123", "#b8b8d0",
  "#a6544d", "#575961", "#9e4fb5", "#ab5c00", "#754f45",
];

// Cordero et al. (2008) covalent radii (Å), indexed by atomic number.
const _covalent = [
  0.88,
  0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
  1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76,
  1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,
  1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75,
  1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39,
  1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01,
  1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87,
  1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
  1.45, 1.46, 1.48, 1.40, 1.50,
];

// Bondi / Mantina / Alvarez van der Waals radii (Å), indexed by atomic number.
const _vdw = [
  1.80,
  1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
  2.27, 1.73, 2.00, 2.10, 1.80, 1.80, 1.75, 1.88, 2.75, 1.80,
  2.11, 2.00, 2.00, 2.00, 2.00, 1.80, 2.00, 1.63, 1.40, 1.39,
  1.87, 2.11, 1.85, 1.90, 1.85, 2.02, 3.03, 2.49, 2.19, 2.06,
  2.07, 2.09, 2.09, 2.07, 1.95, 1.63, 1.72, 1.58, 1.93, 2.17,
  2.06, 2.06, 1.98, 2.16, 3.43, 2.68, 2.40, 2.35, 2.39, 2.29,
  2.36, 2.29, 2.33, 2.37, 2.21, 2.29, 2.16, 2.35, 2.27, 2.42,
  2.21, 2.12, 2.17, 2.10, 2.05, 2.16, 2.02, 1.75, 1.66, 1.55,
  1.96, 2.02, 2.07, 1.97, 2.02,
];

export const elementNames = Object.fromEntries(symbols.slice(1).map((s, i) => [s, _names[i + 1]]));
export const elementHex = Object.fromEntries(symbols.slice(1).map((s, i) => [s, _hex[i + 1]]));
export const covalentRadii = Object.fromEntries(symbols.slice(1).map((s, i) => [s, _covalent[i + 1]]));
export const vdwRadii = Object.fromEntries(symbols.slice(1).map((s, i) => [s, _vdw[i + 1]]));

export function elementName(symbol) {
  return elementNames[symbol] ?? symbol;
}

export function electronCount(elements, charge = 0) {
  let electrons = -Math.trunc(Number(charge) || 0);
  for (const el of elements ?? []) {
    const z = symbols.indexOf(el);
    if (z > 0) electrons += z;
  }
  return electrons;
}

export function defaultMultiplicity(elements, charge = 0) {
  return Math.abs(electronCount(elements, charge)) % 2 === 1 ? 2 : 1;
}

export function validateMultiplicity(elements, charge, multiplicity, periodic = false) {
  if (!Number.isInteger(multiplicity) || multiplicity < 1 || multiplicity > 11) {
    throw new Error('Spin multiplicity must be a whole number from 1 to 11.');
  }
  if (periodic && multiplicity !== 1) {
    throw new Error('Periodic calculations require spin multiplicity 1.');
  }
  const electrons = electronCount(elements, charge);
  if (electrons < 0 || multiplicity - 1 > electrons || ((electrons + multiplicity) & 1) !== 1) {
    throw new Error(`Spin multiplicity ${multiplicity} is incompatible with ${electrons} electrons.`);
  }
  return multiplicity;
}

// Ionic alkali / heavy alkaline-earth cations (coordination shells are electrostatic, not covalent sticks).
const IONIC_METALS = new Set(["Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba"]);

export function isCovalentBond(elA, elB, d2, rA, rB) {
  if (d2 <= 0.0625) return false;
  if (IONIC_METALS.has(elA) || IONIC_METALS.has(elB)) return false;
  if (elA === "H" && elB === "H") return d2 <= 0.81;      // H-H <= 0.90 Å (catches stretched H2, rejects H2O/CH2 H..H)
  if (elA === "F" && elB === "F") return d2 <= 2.4025;    // F-F <= 1.55 Å (catches F2 at 1.41 Å)
  // Avoid spurious Zn-C sticks to bidentate carboxylate carbons (d ~ 2.33 Å) while keeping organozinc Zn-C (1.93-2.05 Å)
  if ((elA === "Zn" && elB === "C") || (elA === "C" && elB === "Zn")) return d2 <= 4.7524;
  const cut = 1.19 * (rA + rB);
  return d2 <= cut * cut;
}

// Hill system: carbon first, then hydrogen, then the rest alphabetically (plain alphabetical if no carbon).
export function hillFormula(elements) {
  const counts = new Map();
  for (const el of elements) counts.set(el, (counts.get(el) ?? 0) + 1);
  const alpha = [...counts.keys()].sort();
  const order = counts.has('C')
    ? ['C', ...alpha.filter((x) => x === 'H'), ...alpha.filter((x) => x !== 'C' && x !== 'H')]
    : alpha;
  return order.map((el) => el + (counts.get(el) > 1 ? counts.get(el) : '')).join('');
}
