#!/usr/bin/env python

#
# the wrapper for the parsers, using ase wherever possible
#

import os
from ase.io import read
from ase import Atoms
import numpy as np

class CalculatorParser:
    def __init__(self, path, filename, modelist=None):
        self.path = path
        self.filename = filename
        self.modelist = modelist
    
    def parse_structure(self):
        raise NotImplementedError

    def parse_vibrations(self, Phonon):
        return None, None
    
    def parse_eps_inf(self):
        return None
    
    def parse_born_charges(self):
        return None

    def parse_dipoles(self, Phonon):
        return None
    #
#

# Own format
from src.IO import loadAtomsData, loadPhononsData, loadBornData, loadEpsInfData

class OwnParser(CalculatorParser):
    def parse_structure(self):
        symbols, positions, cell = loadAtomsData(self.filename)
        atoms = Atoms(symbols=symbols, positions=positions, cell=cell)
        return atoms

    def parse_vibrations(self, Phonon):
        freqs, modes, modelist = loadPhononsData(self.filename)
        return freqs, modes
    
    def parse_eps_inf(self):
        eps_inf = loadEpsInfData(self.filename)
        return eps_inf

    def parse_born_charges(self):
        born = loadBornData(self.filename)
        return born
    #
#

# VASP
from src.parser.parserVASP import getModesVASP, getBornVASP, getEpsInfVASP, getOpticsVASP, writePOSCAR, linkVASP

class VASPParser(CalculatorParser):
    def parse_structure(self):
        atoms = read(self.filename, format="vasp-out")
        return atoms

    def parse_vibrations(self, Phonon):
        try:
            atoms = read(self.filename)
            nat = len(atoms)
            if np.all(self.modelist == None):
                modelist = range(1,3*nat+1)
            else:
                if any(self.modelist > 3*nat):
                    modelist = range(1,3*nat+1)
                else:
                    modelist = self.modelist
            #
            freqs, modes, norms = getModesVASP(self.filename, modelist, nat)
            return freqs, modes      
        except IOError:
            return None, None

    def parse_eps_inf(self):
        try:
            epsInf = getEpsInfVASP(self.filename)
            return epsInf
        except Exception:
            return np.zeros((3, 3))

    def parse_born_charges(self):
        try:
            atoms = read(self.filename)
            nat = len(atoms)
            born = getBornVASP(self.filename, nat)
            return born
        except Exception:
            atoms = read(self.filename)
            nat = len(atoms)
            return np.zeros((nat, 3, 3))
    
    def parse_epsilon(self, Phonon, folder):
        return getOpticsVASP(self.path+folder+"/vasprun.xml")
    
    def write_file(self, nat, basis, positions, elements, file, mode, disp, stepsize, eigvec, norm, filename):
        return writePOSCAR(nat, basis, positions, elements, file, mode, disp, stepsize, eigvec, norm)
    
    def link_file(self, file):
        return linkVASP(file)
    #
#

# QE
from src.parser.parserQE import getOpticsQE, getModesQE, getEpsInfQE, getBornQE, linkQE, writeSCF

class QEParser(CalculatorParser):
    def parse_structure(self):
        return read(self.filename, format="espresso-out")

    def parse_vibrations(self, Phonon):
        return getModesQE(self.path, self.filename)
    
    def parse_epsilon(self, Phonon, folder):
        return getOpticsQE(self.path+folder)
    
    def parse_eps_inf(self):
        try:
            epsInf = getEpsInfQE(self.path, self.filename)
            return epsInf
        except Exception:
            return np.zeros((3, 3))

    def parse_born_charges(self):
        try:
            atoms = read(self.filename)
            nat = len(atoms)
            born = getBornQE(self.path, self.filename, nat)
            return born
        except Exception:
            atoms = read(self.filename)
            nat = len(atoms)
            return np.zeros((nat, 3, 3))
    
    def write_file(self, nat, basis, positions, elements, file, mode, disp, stepsize, eigvec, norm, scffile):
        return writeSCF(nat, basis, positions, elements, file, mode, disp, stepsize, eigvec, norm, self.path+scffile)
    
    def link_file(self, file):
        return linkQE(file)
    #
#

# phonopy
from src.parser.parserPhonopy import parsePhonopy
from phonopy.interface.phonopy_yaml import PhonopyYaml

class PhonopyParser(CalculatorParser):
    def parse_structure(self):
        frequencies, eigvecs, norms, qpoint, basis, nat, elements, cPos, masses = parsePhonopy(self.filename, None)

        cell = basis
        symbols = elements
        positions = cPos

        return Atoms(symbols=symbols, positions=positions, cell=cell)

    def parse_vibrations(self, Phonon):
        frequencies, eigvecs, norms, qpoint, basis, nat, elements, cPos, masses = parsePhonopy(self.filename, None)

        return np.array(frequencies), np.array(eigvecs)
    
    def parse_eps_inf(self):
        yaml = PhonopyYaml().read(self.filename)
        epsilon = yaml.nac_params["dielectric"]
        
        return epsilon
    
    def parse_born_charges(self):
        yaml = PhonopyYaml().read(self.filename)
        born = yaml.nac_params["born"]
        
        return born
    #
#

# MACE
from src.parser.parserMACE import getModesMACE, getEpsilonMACE, getDipolesMACE, calcModesMACE, calcDipolesMACE
class MACEParser(CalculatorParser):
    def parse_structure(self):
        return read(self.filename)

    def parse_vibrations(self, Phonon):
        if not os.path.isfile(self.path+"/Vibrations.yaml"):
            calcModesMACE(Phonon)
        return getModesMACE(self.path)

    def parse_epsilon(self, Phonon, folder):
        return getEpsilonMACE(Phonon, folder)

    def parse_dipoles(self, Phonon):
        if not os.path.isfile(self.path+"/Dipoles.yaml"):
            calcDipolesMACE(Phonon)
        return getDipolesMACE(self.path)
    #
#

# ASE
class ASEParser(CalculatorParser):
    def parse_structure(self):
        return read(self.filename)
    #
#

# wrapper code
class Parser:
    def __init__(self, path, file, modelist, vib_out, code_out, stepsize, polar_model_path, vib_model_path, cuda):
        self.file = file
        self.path = path
        self.filename = self.path + self.file
        self.modelist = modelist
        self.vib_out = vib_out
        self.code_out = code_out
        self.stepsize = stepsize
        self.polar_model_path = polar_model_path
        self.vib_model_path = vib_model_path
        self.cuda = cuda

        self.struct_parser = self.detect_struct()
        self.vib_parser = self.detect_vib()
        self.calc_parser = self.detect_calc()

    def detect_struct(self):
        fn = self.file.lower()

        if "poscar" in fn or "contcar" in fn or "outcar" in fn:
            return VASPParser(self.path, self.filename, self.modelist)

        if fn.endswith(".pwo") or fn.endswith(".out") or "qe" in fn:
            return QEParser(self.path, self.filename, self.modelist)

        if "phonopy" in fn:
            return PhonopyParser(self.path, self.filename, self.modelist)
        
        if ".yaml" in fn:
            return OwnParser(self.path, self.filename, self.modelist)

        return ASEParser(self.path, self.filename)

    def detect_vib(self):
        vib_out = self.vib_out.lower()
        fn = self.file.lower()

        if vib_out == "mace":
            return MACEParser(self.path, self.filename, self.modelist)
    
        if "poscar" in fn or "contcar" in fn or "outcar" in fn or vib_out == "vasp":
            return VASPParser(self.path, self.filename, self.modelist)
    
        if fn.endswith(".pwo") or fn.endswith(".out") or "qe" in fn or vib_out == "qe":
            return QEParser(self.path, self.filename, self.modelist)
    
        if "phonopy" in fn or vib_out == "phonopy":
            return PhonopyParser(self.path, self.filename, self.modelist)
            
        return OwnParser(self.path, self.filename, self.modelist)
    
    def detect_calc(self):
        fn = self.code_out.lower()

        if "vasp" in fn:
            return VASPParser(self.path, self.filename, self.modelist)

        if "qe" in fn:
            return QEParser(self.path, self.filename, self.modelist)

        if "mace" in fn:
            return MACEParser(self.path, self.filename, self.modelist)

        raise ValueError("Unknown calculator format")

    def get_structure(self):
        return self.struct_parser.parse_structure()

    def get_vibrations(self, Phonon):
        return self.vib_parser.parse_vibrations(Phonon)
    
    def get_born_charges(self):
        return self.calc_parser.parse_born_charges()

    def get_dipoles(self, Phonon):
        return self.calc_parser.parse_dipoles(Phonon)
    
    def get_epsilon_inf(self):
        return self.calc_parser.parse_eps_inf()
    
    def get_epsilon(self, Phonon, folder):
        return self.calc_parser.parse_epsilon(Phonon, folder)
    
    def write_file(self, nat, basis, positions, elements, file, mode, disp, stepsize, eigvec, norm, filename):
        return self.calc_parser.write_file(nat, basis, positions, elements, file, mode, disp, stepsize, eigvec, norm, filename)
            
    def link_file(self, file):
        return self.calc_parser.link_file(file)

    #
#