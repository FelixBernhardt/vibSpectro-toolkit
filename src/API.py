#!/usr/bin/env python

#
# contains the phonon class storing all needed information
#
import os
import numpy as np
import itertools
from numpy.typing import NDArray
from src.Symmetries import getAcoustics, getRotations, getDegenerates, getDecomposition, getRamanSilent, getRamanActiveOvertones, analyzeDielectricTensor, analyzeRamanTensors, RamanSelection, IRSelection, getIrrepsSymbols, flatten
from src.IO import writeData, writeRaman, writeRamanSpectrum, writeConstantRaman, writeRamanIntensity, writeIRSpectrum, writeReflectanceSpectrum, loadSymmetryData, loadPhononsData, loadRamanTensor, loadConstantRaman, loadRamanIntensity, loadSpectrum, loadIR, loadReflectance
from src.IR import calcIR, calcReflectance
from src.LoTo import getLOFreqs, calcLST
from src.displace import calcDisplace, calcDisplaceOvertones
from src.calcTensors import calcTensors
from src.calcSpectrum import calcSpectrum
from src.plotSpectrum import plotRamanSpectrum, plotPolarRaman, plotIRSpectrum, plotReflectanceSpectrum
from src.parser.parser import Parser

class Phonon:
    """
    Attributes:
    _nat -> the number of atoms in the unit cell
    _modelist -> the number of expected phonon modes, 3*_nat
    _labels_tmp -> the labels for all modes in _modelist, as output by phonopy
    _dataset -> the spglib object used to extract the symmetry configuration
    _norms -> euclidean norms of the phonon eigenvectors, should be 1 for all modes

    path -> the folder path where the calculated phonon eigenmodes can be found, and where the subsequent calculations are run
    modelist -> the modes the user wants to calculate, the ordering of modes is the same as used in the "file" software
                if symmetries are considered, only the relevant modes are kept
    IRmodelist -> same as modelist, unaffected by symmetries (excpet acoustics and rotations)
    Ramanmodelist -> same as modelist, but degenerate modes are added back in 
    modelistovertones -> the combinations of modes needed for overtones at Gamma, generated from modelist
    parser -> defines what codes are used to read and write datafiles
    vib_out -> software that wrote the vibrational eigenvectors and frequencies
    code_out -> software to be used to calculate the spectra
    vib_model_path -> path to MACE model for phonon calculation
    polar_model_path -> path to MACE model for polar calculation

    ordering -> are the phonons ordered by ascending/descending frequency?
    born -> do we need effective charges?
    dipole -> do we need the dipole moment?
    molecule -> can we consider pure rotations?

    atoms -> ase atoms object of the unit cell
    basis -> basis vectors of unit cell in angstrom
    cartesian -> positions of ions in cartesian coords. (angstrom)
    direct -> position of ions in direct coords.
    elements -> element identifier for the ions
    masses -> atomic masses of the ions in amu
    eigenvectors -> phononic eigenvectors that have been found in "file", displacements in cartesian coords. and angstrom, mass weighted
    eigenfreqs -> phononic eigenfrequencies in cm^-1

    nosym -> do we want to ignore symmetries? Symmetries require a FORCE_CONSTANTS file, as well as all 3*_nat phonon modes to be present in "file"
    symprec -> the tolerance for symmetry search used for phonopy
    degeneracy_tolerance -> the tolerance for degenerate mode search for phonopy
    pointgroup -> pointgroup of the unit cell
    ramantensors -> general raman tensor associated with the point group
    dielectrictensor -> general dielectric tensor associated with the point group
    labels -> symetry labels of the phonon modes
    decomposition -> phonon decomposition at Gamma point

    acoustic -> indices of acoustic phonon modes
    rotations -> indices of (almost) pure rotational modes, only relevant for isolated molecules (molecule keyword)
    silent -> indices of raman silent phonon modes
    degenerates -> groupings for degenerate phonon modes

    stepsize -> scaling factor for the finite-differences method used to displace the ions along the phononic eigenvectors
    smearing -> the smearing to be applied to the spectra in, cm⁻1
    temperature -> the temperature to calculate the specrta for, in Kelvin
    photon_freq -> the photon energy of the laser light used to simulate the Raman spectra, in eV
    stokes -> True for stokes scattering, False for anti-stokes
    
    qdir_cartesian -> the momentum direction of the incoming photon in cartesian coordinates. This defines the outermost values in Porto's notation. Make sure to correctly account for LO modes via the selection rules!
    qdir_direct -> the momentum direction of the incoming photon in reciprocal direct coordinates. Needed for phonopy
    LOcorr -> do we need to correct for LO modes in geometry setup with qdir?

    version -> the version number
    """

    def __init__(
        self,
        name: str = "MySystem",
        path: str = "./",
        file: str = "phonopy.yaml",
        vib_out: str = "VASP",
        code_out: str = "VASP",
        modelist: NDArray[int] = [],
        nosym: bool = False,
        symprec: float = 1.e-3,
        degeneracy_tolerance: float = 1.e-3,
        molecule: bool = False,
        stepsize: float = 0.01,
        smearing: NDArray[float] = None,
        temperature: float = 300,
        stokes: str = "stokes",
        photon_freq: float = 2.0,
        born: bool = False,
        dipoles: bool = False,
        qdir: tuple = (1, 0, 0),
        LOcorr: bool = False,
        vib_model_path: str = "",
        polar_model_path: str = "",
        cuda: bool = False
    ) -> None:

        self.version = "1.0.1"

        ###############
        # general setup
        ###############
        if name == "phonopy" or name.split("_")[0] == "qpoints":
            print("[__init__]: System name cannot be "+name+", resorting to default")
            self.name = "MySystem"
        else:
            self.name = name

        if path.endswith("/"):
            self.path = path
        else:
            self.path = path + "/"
        #
        self.file = file
        self.nosym = nosym
        self.symprec = symprec
        self.degeneracy_tolerance = degeneracy_tolerance
        self.stepsize = stepsize

        # just in case
        if type(modelist) != list and type(modelist) != NDArray:
            modelist = [modelist]
        #
        if len(modelist) == 0:   
            # clean reset for clearly invalid modelists
            print("[__init__]: WARNING: invalid or no modes requested, restoring default...")
            modelist = np.array(None)
        else:
            modelist = np.array(modelist, dtype=int)
            # remove duplicates if occured
            modelist = np.array(list(dict.fromkeys(modelist)))
        #
        smearing = np.array(smearing)

        # setup the parsers to utilize
        self.parser = Parser(path=self.path,
                                file=self.file, 
                                modelist=modelist,
                                vib_out=vib_out,
                                code_out=code_out,
                                stepsize=stepsize,
                                vib_model_path=vib_model_path,
                                polar_model_path=polar_model_path,
                                cuda=cuda)

        self.polar_model_path = polar_model_path
        self.vib_model_path = vib_model_path
        self.cuda = cuda
        
        # get the structure
        atoms = self.parser.get_structure()
        self.atoms = atoms
        self._nat = len(atoms)
        self.elements = atoms.get_chemical_symbols()
        self.cartesian = atoms.get_positions()
        self.direct = atoms.get_scaled_positions()
        self.basis = atoms.get_cell()
        self.masses = atoms.get_masses()

        if np.all(self.basis == 0) or molecule == True:
            self.molecule = True
            print("[__init__]: Molecule calculation, qdir is ignored!")
        else:
            self.molecule = molecule
        #

        # get the phonon modes
        # first check which modes to calculate
        if self.parser.vib_parser.__class__.__name__ == "OwnParser":
            _, _, calcmodes = loadPhononsData(self.path+self.file)
            self._modelist = calcmodes
        else:
            self._modelist = np.array(range(1,3*self._nat+1))
        
        if np.all(modelist == None):
            modelist = self._modelist
        if any(mode not in self._modelist for mode in modelist):
            print("[__init__]: WARNING: not all requested modes are present in "+self.path+self.file+", restoring default...")
            modelist = [mode for mode in modelist if mode in self._modelist]
       
        eigenfreqs, eigenvecs = self.parser.get_vibrations(self)

        # set values for smearing
        if np.all(smearing == None):
            self.smearing = dict(zip(modelist, [5.0]*len(modelist)))
        else:
            if isinstance(smearing, float):
                self.smearing = dict(zip(modelist, [smearing]*len(modelist)))
            elif isinstance(smearing, list) and len(smearing) == len(modelist):
                self.smearing = dict(zip(modelist, [smearing[mode-1] for mode in modelist]))
            else:
                print("[__init__]: WARNING: inconsistent modelist and smearing list, resorting to default.")
                self.smearing = dict(zip(modelist, [5.0]*len(modelist)))
            #
        #

        # setup for q-direction
        # phonopy uses q-direction in reciprocal direct coords, input qdir is assumed to be cartesian
        # only the direction is important, not the length of the vector
        if qdir != (1,0,0) and qdir != (0,1,0) and qdir != (0,0,1) and qdir != (1,1,0) and qdir != (1,0,1) and qdir != (0,1,1) and qdir != (1,1,1):
            print("[__init__]: Invalid q-direction specified, resorting to default.")
            qdir = (1,0,0)
        #
        
        if np.all(self.basis == 0) or self.molecule == True:
            # temporary dummys
            self.basis = np.eye(3)
            self.qdir_direct = (1,0,0)
            self.qdir_cartesian = (1,0,0)
        else:
            self.qdir_direct = np.linalg.solve(atoms.cell.reciprocal().T, np.array(qdir))
            self.qdir_cartesian = qdir
        #

        self.eigenvecs = dict(zip(modelist, [eigenvecs[mode-1] for mode in modelist]))
        self.eigenfreqs = dict(zip(modelist, [eigenfreqs[mode-1] for mode in modelist]))
        self._norms = dict(zip(modelist, np.array([np.linalg.norm(self.eigenvecs[mode]) for mode in modelist])))

        # check for pure translations and rotations, these can be safelx ignored in all calculations
        self.acoustics = getAcoustics(modelist, self.eigenvecs, self.eigenfreqs, self.masses)
        if self.molecule == True:
            self.rotations = getRotations(modelist, self.masses, self.cartesian, self.eigenvecs)
        else:
            self.rotations = []
        #
        self.modelist = np.array([mode for mode in modelist if mode not in self.acoustics 
                                                            and mode not in self.rotations
                                                            and self.eigenfreqs[mode] > 0], dtype=int)

        # check the mode's ordering
        #print([eigenfreqs[mode] for mode in self.modelist])
        if self.parser.vib_parser.__class__.__name__ == "VASPParser":
            self.ordering = "descending"
        else:
            self.ordering = "ascending"
        #        

        # symmetry analysis of modes and pointgroup
        if self.nosym == False:
            if os.path.isfile(self.path+"FORCE_CONSTANTS") and self.parser.vib_parser.__class__.__name__ != "OwnParser" and np.all(self.basis != 0):
                self._labels_tmp, self.pointgroup = getIrrepsSymbols(self.path, self.basis, self.direct, self.elements, self.symprec, self.degeneracy_tolerance)
                #
                if self.ordering == "ascending":
                    self.labels = dict(enumerate([self._labels_tmp[i-1] for i in self._modelist], start=1))
                elif self.ordering == "descending":
                    self.labels = dict(enumerate([self._labels_tmp[3*self._nat-i] for i in self._modelist], start=1))
                #
                self.set_symmetries(modelist)
            elif self.parser.vib_parser.__class__.__name__ == "OwnParser":
                system, symmetry, pointgroup, labels = loadSymmetryData(self.path+self.file)
                self.name = system
                if symmetry == True:
                    self.nosym = False
                    self.pointgroup = pointgroup
                    self.labels = dict(zip(self._modelist, labels))
                    self.set_symmetries(modelist)
                else:
                    self.nosym = True
            else:
                print("[__init__]: Could not find FORCE_CONSTANTS in "+self.path+". Symmetry analysis is disabled.")
                self.nosym = True
            #
        #
        if self.nosym == True:
            print("[__init__]: Symmetry analysis is disabled.")
            #
            self._dataset = []
            self.pointgroup = ""
            self.ramantensors = []
            self.dielectrictensor = []
            self._labels_tmp = []
            self.labels = dict(zip(modelist, ["A" for x in range(len(modelist))]))
            self.degenerates = []
            self.silent = []
            self.IRmodelist = self.modelist
            self.Ramanmodelist = self.modelist
            self.modelistovertones = [list(combinations) for combinations in itertools.combinations(self.IRmodelist, 2)]
        #

        # effective charges for LO or IR
        if LOcorr == True or born == True:
            if self.parser.calc_parser.__class__.__name__ == "MACEParser":
                print("[__init__]: effective charges are not supported for the MACE parser, ignoring")
                self.born = np.zeros((self._nat, 3, 3))
                self.eps_inf = np.zeros((3, 3))
            else:
                print("[__init__]: reading effective charges")
                self.born = self.parser.get_born_charges()
                self.eps_inf = self.parser.get_epsilon_inf()
        else:
            self.born = np.zeros((self._nat, 3, 3))
            self.eps_inf = np.zeros((3, 3))
        if dipoles == True:
            if self.parser.calc_parser.__class__.__name__ != "MACEParser":
                print("[__init__]: dipoles are only supported for the MACE parser, ignoring")
                self.dipoles = np.zeros((self._nat*3, 2, 3))
            else:
                self.dipoles = self.parser.get_dipoles(self)
        else:
            self.dipoles = np.zeros((self._nat*3, 2, 3))
        #
        self.eps_zero = np.zeros((3, 3))

        # final calculation parameters
        self.code_out = code_out
        self.temperature = temperature
        self.photon_freq = photon_freq
        self.stokes = stokes
        self.LOcorr = LOcorr

        if self.LOcorr == True:
            print("[__init__]: applying LO correction")
        #
    #

    ###########################
    # Symmetry related fuctions
    ###########################
    def set_symmetries(self, modelist):
        self.ramantensors = analyzeRamanTensors(self.pointgroup, varprint=False)
        self.dielectrictensor = analyzeDielectricTensor(self.pointgroup, varprint=False)    
        self.degenerates = getDegenerates(self.modelist, self.eigenfreqs, self.labels, prec=1e0)
        self.silent = getRamanSilent(self._modelist, self.labels, self.pointgroup)
        self.IRmodelist = np.array([mode for mode in modelist if mode not in self.acoustics and mode not in self.rotations], dtype=int)
        self.Ramanmodelist = np.array([mode for mode in modelist if mode not in self.silent and mode not in self.acoustics and mode not in self.rotations], dtype=int)
        self.modelist = np.array([mode for mode in modelist if mode not in self.silent and mode not in self.acoustics and mode not in self.rotations and mode not in [x[1] for x in self.degenerates if len(x) > 1] and mode not in [x[2] for x in self.degenerates if len(x) > 2]], dtype=int)
        self.modelistovertones = getRamanActiveOvertones(self.pointgroup, self.ramantensors, self.IRmodelist, self.labels)
        #
    #
    def print_pointgroup(self):
        print("Pointgroup: ", self.pointgroup)

    def print_decomposition(self):
        if self.pointgroup == "":
            print("[print_ramantensors]: ERROR, need pointgroup")
        else:
            labellist = [self.labels[mode] for mode in self._modelist if mode not in self.acoustics and mode not in self.rotations]
            getDecomposition(labellist)
        #
    #
    def print_ramantensors(self):
        if self.pointgroup == "":
            print("[print_ramantensors]: ERROR, need pointgroup")
        else:
            analyzeRamanTensors(self.pointgroup, varprint=True)
        #
    #
    def print_dielectrictensor(self):
        if self.pointgroup == "":
            print("[print_dielectritensor]: ERROR, need pointgroup")
        else:
            analyzeDielectricTensor(self.pointgroup, varprint=True)
        # 
    #
    def print_ramanselection(self):
        if self.pointgroup == "" or self.ramantensors == []:
            print("[print_ramanselection]: ERROR, need pointgroup and corresponding general Ramantensors")
        else:
            RamanSelection(self.pointgroup, self.ramantensors)
        #
    #
    def print_irselection(self):
        if self.pointgroup == "":
            print("[print_irselection]: ERROR, need pointgroup")
        else:
            IRSelection(self.pointgroup)
        #
    #

    ########################
    # Infrared spectroscopy
    ########################
    def calc_ir(self):
        if np.all(self.born == 0) and np.all(self.dipoles == 0):
            if self.parser.backend.__class__.__name__ != "MACEParser":
                self.born = self.parser.get_born_charges()
                print("[calc_ir]: reading effective charges")
            else:
                self.dipoles = self.parser.get_dipoles(self)
                print("[calc_ir]: calculating dipoles")
            #
        if np.all(self.born == 0) and np.all(self.dipoles == 0):
            print("[calc_ir]: ERROR, need effective charges or dipoles")
        else:
            self.IR_data = calcIR(self)
        #
    #
    def write_ir(self):
        writeIRSpectrum(self)
    #
    def plot_ir(self, lualatex=False):
        plotIRSpectrum(self.IR_data, self.path, lualatex)
    #
    def calc_reflectance(self):
        if not hasattr(self, "IR_data"):
            if self.parser.backend.__class__.__name__ != "MACEParser":
                self.born = self.parser.get_born_charges()
                print("[calc_reflectance]: reading effective charges")
            else:
                self.dipoles = self.parser.get_dipoles(self)
                print("[calc_ir]: calculating dipoles")
            if np.all(self.born == 0) and np.all(self.dipoles == 0):
                print("[calc_reflectance]: ERROR, need effective charges or dipoles")            
            else:
                self.IR_data = calcIR(self)
            #
        #
        self.reflectance_data = calcReflectance(self.IR_data)
    #
    def write_reflectance(self):
        writeReflectanceSpectrum(self)
    #
    def plot_reflectance(self, lualatex=False):
        plotReflectanceSpectrum(self.reflectance_data, self.path, lualatex)
    #
    def calc_LST(self):
        self.eps_zero = calcLST(self)
    #

    ####################
    # Raman spectroscopy
    ####################
    def calc_raman_displace(self, scffile="scf.in"):
        calcDisplace(self, scffile)
    #
    def calc_raman_displace_overtones(self, scffile="scf.in"):
        #print(self.modelistovertones)
        print(len(self.modelistovertones))
        print(self.modelist)
        print(len(self.modelist))
        #calcDisplaceOvertones(self, scffile)
    #
    def calc_raman_tensors(self):
        # format [mode_index][[w, xx, yy, zz, xy, yz, xz, perp, back]]
        self.ramantensors_data = calcTensors(self)
    #
    def calc_raman_tensors_overtones(self):
        # format [mode_index][[w, xx, yy, zz, xy, yz, xz, perp, back]]
        self.ramantensors_data = calcTensors(self)
    #
    def write_raman_tensors(self):
        writeRaman(self)
    #
    def calc_raman_spectrum(self):
        # check for LO
        if self.LOcorr == True:
            self.eigenfreqs_LO = getLOFreqs(self.path, self.IRmodelist, self.qdir_cartesian, self.qdir_direct, self.ordering, self.eigenvecs, self.degenerates, self.labels)
        else:
            self.eigenfreqs_LO = self.eigenfreqs
        #
        self.constantraman_data, self.ramanintensity_data, self.ramanspectrum_data = calcSpectrum(self.ramantensors_data, self.Ramanmodelist, self.eigenfreqs_LO, self.photon_freq, self.temperature, self.smearing, self.stokes)        
    #
    def write_raman_spectrum(self):
        writeConstantRaman(self)
        writeRamanIntensity(self)
        writeRamanSpectrum(self)
    #
    def plot_raman(self, porto=["xx", "yy", "zz", "xy", "yz", "xz", "perp", "back"], lualatex=False):
        plotRamanSpectrum(self.ramanspectrum_data, self.path, self.photon_freq, self.qdir_cartesian, porto, lualatex)
    #

    def plot_polar_raman(self, zero_axis=np.array([1,0,0]), rotation_axis=np.array([0,0,1]), modes=None):
        if modes == None:
            modes = self.modelist[-1]
        plotPolarRaman(self.ramanintensity_data, self.path, zero_axis, rotation_axis, modes, self.photon_freq, self.qdir_cartesian)
    #

    ########
    # IO
    ########
    def write_system(self):
        writeData(self)
    #
    def load_raman_tensors(self):
        if not hasattr(self, "ramantensors_data"):
            self.ramantensors_data = {}
        for mode in self.Ramanmodelist:
            self.ramantensors_data[mode] = loadRamanTensor(self.path, mode)
    #
    def load_raman_tensors_const(self, filename="Ramantensors.yaml"):
        self.constantraman_data = loadConstantRaman(self.path+filename)
    #
    def load_raman_intensity(self, filename="Ramanintensity.yaml"):
        self.ramanintensity_data = loadRamanIntensity(self.path+filename)
    #
    def load_raman_spectrum(self, filename="Ramanspectrum.yaml"):
        self.ramanspectrum_data, self.qdir = loadSpectrum(self.path+filename)
    #
    def load_ir(self, filename="IR.yaml"):
        self.IR_data = loadIR(self.path+filename)
    #
    def load_reflectance(self, filename="Reflectance.yaml"):
        self.reflectance_data = loadReflectance(self.path+filename)
    #
#