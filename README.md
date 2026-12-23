# SO3LR

Optimize a molecule, run molecular dynamics, or explore a saved trajectory in your browser. The opening view plays 500 ps of three polyalanine helices side by side. To start your own calculation, open an XYZ file, build a structure from SMILES, or choose an example. [Open the SO3LR GUI](https://so3lr.github.io/gui/)

## Start the workbench

From the directory containing this README, run the following command. On first launch, uv downloads the pinned public dependencies into an isolated environment. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv run --locked serve.py --port 8773
```

Open the workbench in your browser. The first view plays the three-polyalanine recording. Playback starts paused when the browser requests reduced motion. During optimization and molecular dynamics, the viewer follows the latest saved geometry and shows its step. Periodic optimization updates the unit cell too. The local server can reconnect to an active calculation after a page refresh and supports trajectory import and periodic cell relaxation. A browser-only calculation runs while its tab stays open. [Open SO3LR](http://127.0.0.1:8773/)

## Explore the opening trajectories

The opening recording shows three gas-phase peptides side by side at a target of 300 K, 522 atoms in all: Ala15 (Ac-(Ala)₁₅-NHMe, left), Ac-(Ala)₁₅-LysH⁺ (middle) and Ac-LysH⁺-(Ala)₁₅ (right). Ala15 is neutral and the two lysine peptides carry charge +1 each. They come from three separate SO3LR-Tauri M runs and never interacted. With the lysine at the C-terminus the helix holds; with it at the N-terminus the helix unfolds within the first 500 ps. Each peptide is fitted on its heavy atoms, the two that stay helical to their starts and the one that unfolds to the frame before, and the analysis shows each peptide's secondary structure. **Ala15**, **Ac-(Ala)₁₅-LysH⁺** and **Ac-LysH⁺-(Ala)₁₅** in the Examples menu open the same runs one at a time ([the lysine peptides' preparation](benchmarks/prepare_lys_recordings.py)). On this page a run starts on one peptide: each of its three buttons opens that peptide's page with the settings chosen here (its own charge) and starts the run there, so, as in the recording, the peptides never interact. The structure shows while the recording downloads; [its preparation](benchmarks/prepare_polyala_trio.py) packs the frames, losslessly, to half the size of JSON ([format](recording_pack.py))

The Ala15 recording shows the 162-atom capped peptide Ac-(Ala)₁₅-NHMe in the gas phase at a target of 300 K. It comes from replica 1 (run `r2`) of the Tauri paper’s folded Ala15 study. The original SO3LR-Tauri M production run used JAX-MD with a Nosé–Hoover chain and a 0.5 fs integration step. The replay covers the first 500 ps in 501 snapshots, starting at 0.5 ps and then every 1 ps. The viewer aligns heavy atoms to the first frame to remove overall tumbling. Exported coordinates retain their original orientation. [Tauri, Figure S16](https://arxiv.org/html/2611.06237v1) · [Recording preparation](benchmarks/prepare_ala15_recording.py)

Playback advances at 30 saved frames per second at 1×. Use the speed selector beside Play to slow down or speed up any trajectory, or drag the slider to inspect a frame. Clicking or dragging in an analysis chart moves the structure and the other chart cursors to the same frame. Use the arrow keys when a chart has keyboard focus. Choose **Restart recording** to return to the first frame, or **Open 500 ps recording** to switch back from a calculation on Ala15.

- **Secondary structure** reports the fraction of all 15 alanine residues assigned to each DSSP class at every displayed time. Legend percentages average over all saved frames and all 15 residues. The chart follows the population at each frame. Caps are excluded. Toggle α-helix, 3₁₀-helix, turn, coil or another observed state in the legend. The GUI computes DSSP from the coordinates. The paper used STRIDE. Transitions faster than the display sampling interval can fall between snapshots. Peptide-specific analysis appears for Ala15, including recognized imported trajectories. [MDTraj DSSP](https://mdtraj.org/1.9.4/api/generated/mdtraj.compute_dssp.html)
- **Kinetic energy** and **instantaneous temperature** use the archived momenta and the paper run’s 3N temperature convention. The two raw trajectory segments omit potential energy, so the opening replay has no potential-energy curve.
- **Save trajectory** exports the displayed snapshots as extended XYZ. The replay’s timestamps preserve the original sampling times.

## Find an example

Choose **Examples**, first in the bar above the viewer; each entry gives the structure's name and atom count. The menu at the top right of the viewer sets how atoms are drawn: ball and stick, sticks, space-filling, wireframe or colored points.

Peptides and proteins with a chain of ten residues or more, Ala15 among them, also have **Cartoon**, which opens first. The viewer finds the chain from bonds alone and assigns each frame's secondary structure with DSSP, as the trajectory analysis does: α- and 3₁₀-helices are drawn as ribbons in the analysis plots' colors and everything else as a plain tube, without side chains; other molecules, such as water or a ligand, stay ball and stick. The legend under the viewer counts the residues in each helix for the frame shown. Saved trajectories are smoothed for playback, so the cartoon does not flicker: each residue takes the most common class in the five frames around it and changes only to a class that lasts five frames. The analysis plots keep each frame's own DSSP, and a running calculation shows each frame's own.

## Enter your own structure

- **Open XYZ** accepts an XYZ file or pasted coordinates in ångströms. An integer `charge=` in the comment sets the molecular charge.
- **Build from SMILES** accepts strings such as `CCO` and `C[NH3+]`. The browser uses OpenChemLib to build a seeded conformer and run up to 500 MMFF94 minimization steps. The local service uses RDKit to preserve specified stereochemistry and formal charge, add hydrogens, and generate a seeded ETKDGv3 conformer. Where parameters are available, it refines the geometry using MMFF94 or UFF. For disconnected inputs, the local builder places fragments 3.5 Å apart along x. [OpenChemLib](https://github.com/cheminfo/openchemlib-js)
- **Open trajectory** imports consistently ordered XYZ or extended XYZ frames through the local service. Fully periodic frames use three lattice vectors and three periodic axes. For molecular MD without `time_fs`, enter the time between saved frames. Imports support up to 5,000 frames and 500,000 atom positions, with up to 256 atoms in an isolated frame or 50,000 in a periodic frame. Charts use the available data. Coordinates suffice for molecular RMSD, lattice vectors for cell volume, and archived kinetic energies or momenta for kinetic energy.

## Run a calculation

Choose a calculation type and Tauri model; every example starts with Tauri M, as the recordings were run, and a structure of your own with Tauri S, or with Tauri M over 256 atoms. Press **Optimize geometry** or **Run dynamics** to start from the input geometry. **Download code**, beside the device note, saves a Python script with the input and settings. To return to a previous result, open **Run history**.

The browser runs isolated structures of 2–256 atoms on the device, and up to 10,000 atoms where the browser can run the model on the GPU. It uses the GPU through WebGPU where the browser and GPU can run its kernels; otherwise it uses the C++ kernels of SO3LR’s CPU engine compiled to WebAssembly. Add `?engine=kernels` to the address to force the CPU kernels. It uses L-BFGS optimization or BAOAB Langevin dynamics, with float32 energies and forces. On the GPU a dynamics run stays there between the frames it keeps. Large or dense structures take longer. The first run with a model downloads its files from the site. Input coordinates stay on the device. [Engine build](browser-engine/README.md) · [Model attribution and licenses](web/browser-engine/NOTICE.txt)

The optional local service queues one job at a time and accepts 2–256 atoms. Isolated systems support L-BFGS geometry optimization and Langevin MD with integer total charge from −10 to +10 e. Neutral three-dimensionally periodic cells support relaxation of both atom positions and cell vectors using LBFGS. Periodic calculations use exact real-space neighbors with a 12 Å cutoff and particle-mesh Ewald electrostatics. Isolated calculations use a 100 Å long-range cutoff. Energies are in eV and forces in eV/Å. [SO3LR ASE calculator](https://so3lr.github.io/usage/ase/)

For **Geometry optimization**, the default force tolerance is 0.01 eV/Å. For isolated molecules, convergence means every atom’s force magnitude is at or below the threshold. Benzimidazole–indazole has a budget of 2,000 steps. Its starting geometry is the original twisted benchmark conformer. Other structures start with 100 steps, and the budget is adjustable up to 2,000. The optimizer stops early when it converges.

**Molecular dynamics** is the default calculation for every isolated structure; periodic cells open in geometry optimization. Its default is 1.0 fs steps at 300 K: 20,000 steps (20 ps) for structures under 100 atoms and 10,000 steps (10 ps) from 100 atoms on. Each new MD run draws an integer seed from 0 through 100. The saved MD trajectory includes the seed used. **Continue this run** takes a finished browser MD run on from its last frame and velocities, with its model, charge, temperature and time step and a seed the run has not used, for the time picked beside the button (+10, 50, 100 or 200 ps; after a new run it offers the nearest to that run's own length); the trajectory and its analysis then cover the whole run. It keeps as many frames as one run of all those steps would, dropping every other frame past that, and its saved trajectory lists the seeds in order. The local service and the downloaded Python script use the same JAX BAOAB Langevin integrator with friction 0.01 fs⁻¹. A fixed center of mass leaves 3N−3 thermal degrees of freedom for live dynamics. Jobs of up to 2,000 steps retain up to 101 frames and longer jobs retain up to 1,001. The local service stops at an integration block boundary. Browser jobs share one worker, which keeps each loaded model for the next run. **Stop run** ends a browser job early and keeps the frames so far, as does a run that fails; a stopped MD run can be continued. Closing or reloading the page during a browser job asks first. The temperature, kinetic energy and pressure are taken before each step's second half kick, where BAOAB samples them at the target temperature. Periodic cells cut dispersion at 12 Å, as the SO3LR calculator does, with every image within it, and sum electrostatics by Ewald.

Live MD results include potential energy, kinetic energy, instantaneous temperature and heavy-atom RMSD. **Save trajectory** beside the playback controls writes available frame properties. The downloaded Python script can stream snapshots to disk.

## Optional CUDA support

Downloaded Python scripts with Automatic or GPU device selection include CUDA 12 dependencies on Linux x86-64. For the local GUI on Linux x86-64 with a compatible NVIDIA driver, use the CUDA 12 extra. Browser and server can run on different computers through SSH port forwarding. The server host performs the calculation. [JAX installation](https://docs.jax.dev/en/latest/installation.html)

```sh
uv run --locked --extra cuda12 serve.py --port 8773
```

## Sources and attribution

The core molecular inputs include aspirin imported from the SMILES `CC(=O)Oc1ccccc1C(=O)O` (PubChem CID 2244; the same seeded conformer is bundled for offline use), the stacked JSCH-71 guanine–cytosine pair, the first MD22 frame of docosahexaenoic acid, and two capped peptides. **Ala4** is the MD22 42-atom Ac-(Ala)₃-NHMe example with 100 conformers from the SO3LR test file. Use **Source XYZ** for the original peptide files. [MD22 data](https://www.sgdml.org/) · [MD22 paper](https://doi.org/10.1126/sciadv.adf0873) · [Ala4 source](https://github.com/general-molecular-simulations/so3lr/blob/e13d51b094bd7e2e7b8a4758aacdbafea9e82819/tests/test_data/ac.xyz) · [Ala15 source](https://github.com/general-molecular-simulations/so3lr/blob/e13d51b094bd7e2e7b8a4758aacdbafea9e82819/examples/data/ala15_folded.xyz)

The browser SMILES builder uses OpenChemLib 9.25.1 (BSD-3-Clause), bundled with its licence in `web/vendor/openchemlib/`; `resources.json` keeps only its `cod/` and `forcefield/` entries. [OpenChemLib](https://github.com/cheminfo/openchemlib-js)

Kabylda and coauthors released the Tauri paper data under CC BY 4.0. The examples include representative geometries for larger benchmark collections. The catalog identifies the selected archive members and frames. Additional upstream attributions are listed in the coverage notes. The header and favicon use the orbital mark from the SO3LR documentation. [Zenodo release](https://doi.org/10.5281/zenodo.22920714) · [Molecular benchmark catalog](web/paper-catalog.json) · [Coverage and upstream credits](benchmarks/paper-examples.md) · [SO3LR documentation](https://so3lr.github.io/)

The model is pinned to SO3LR 0.2.0 at commit `e13d51b094bd7e2e7b8a4758aacdbafea9e82819`. Upstream code is MIT-licensed. The Tauri model weights are licensed under CC BY-NC 4.0. [SO3LR source](https://github.com/general-molecular-simulations/so3lr/tree/e13d51b094bd7e2e7b8a4758aacdbafea9e82819) · [Upstream notices](https://github.com/general-molecular-simulations/so3lr/blob/e13d51b094bd7e2e7b8a4758aacdbafea9e82819/NOTICES.md) · [SO3LR Tauri paper and supporting information](https://arxiv.org/html/2611.06237v1)
