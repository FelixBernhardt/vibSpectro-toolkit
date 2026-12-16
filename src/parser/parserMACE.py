#!/usr/bin/env python

#
# Mace parsers
#

import os
import numpy as np
from ase import units
import yaml
from mace.calculators.mace import MACECalculator

def setup_MACE(Phonon):
    if Phonon.cuda == True:
        device = "cuda"
    else:
        device = "cpu"

    vib_calc = MACECalculator(
        model_paths=Phonon.vib_model_path,
        default_dtype="float64",
        device=device)
    polar_calc = MACECalculator(
        model_paths=Phonon.polar_model_path,
        model_type="DipolePolarizabilityMACE",
        device=device,
        default_dtype="float64",)

    return polar_calc, vib_calc
#

def calcModesMACE(Phonon):
    polar_calc, vib_calc = setup_MACE(Phonon)
    n_atoms = len(Phonon.atoms)
    masses = Phonon.atoms.get_masses()

    H = vib_calc.get_hessian(Phonon.atoms).reshape(3 * Phonon._nat, 3 * Phonon._nat)
    H = 0.5 * (H + H.T)

    mw = np.repeat(masses ** -0.5, 3)
    Hmw = (H * mw).T * mw
    omega2, vecs = np.linalg.eigh(Hmw)

    conv = units._hbar * units.m / np.sqrt(units._e * units._amu)
    energies = conv * np.sqrt(np.abs(omega2)) * np.sign(omega2)
    freq_cm1 = np.real(energies) / units.invcm

    modes = vecs.T.reshape(3 * n_atoms, n_atoms, 3)
    modes *= masses[np.newaxis, :, np.newaxis] ** -0.5
    
    lines = []
    lines.append("System: " + Phonon.name)
    lines.append("Calculator: " + Phonon.vib_model_path)
    lines.append("Units:")
    lines.append(" Frequency: cm⁻1")
    lines.append("Modes:")
    for mode in range(1, len(modes)+1):
        lines.append("- Mode: "+str(mode))
        lines.append("  Frequency: {: .6f}".format(freq_cm1[mode-1]))
        lines.append("  Eigenvector:")
        for atom in range(Phonon._nat):
            lines.append("  - [ {: .6f},  {: .6f},  {: .6f} ]".format(modes[mode-1][atom][0], modes[mode-1][atom][1], modes[mode-1][atom][2]))
        #
    #

    with open(Phonon.path+"Vibrations.yaml", "w") as w:
        w.write("\n".join(lines))
    #
#

def calcEpsilonMACE(Phonon):
    polar_calc, vib_calc = setup_MACE(Phonon)
    pos0 = Phonon.atoms.get_positions().copy()
    tmp = Phonon.atoms.copy()

    if not os.path.isdir(Phonon.path+"displacements"):
        os.mkdir(Phonon.path+"displacements")
    #

    for mode in Phonon.modelist:
        for disp in [-1, 1]:
            dpos = Phonon.eigenvecs[mode] * Phonon.stepsize
            tmp.set_positions(pos0 + disp*dpos)
            epsilon = polar_calc.get_property("polarizability", tmp)

            lines = []
            lines.append("System: " + Phonon.name)
            lines.append("Calculator: " + Phonon.polar_model_path)
            lines.append("Units:")
            lines.append(" Length: \"angstrom\"")
            lines.append(" Coordinates: \"direct\"")

            lines.append("Lattice:") 
            for j in range(3):
                lines.append("- [ {: .6f},  {: .6f},  {: .6f} ]".format(Phonon.basis[j][0], Phonon.basis[j][1], Phonon.basis[j][2]))
                
            lines.append("Points:")
            for atom in range(Phonon._nat):
                lines.append("- Symbol: "+Phonon.elements[atom]+" # "+str(atom+1))
                lines.append("  Coordinates: [ {: .6f},  {: .6f},  {: .6f} ]".format(Phonon.direct[atom][0], Phonon.direct[atom][1], Phonon.direct[atom][2]))

            lines.append("- Mode: "+str(mode))
            lines.append("  Label: \"" + Phonon.labels[mode] +"\"")
            lines.append("  Frequency: {: .6f}".format(Phonon.eigenfreqs[mode]))

            lines.append("Dielectric Tensor:")
            for i in range(3):
                lines.append("- [ {: .6f},  {: .6f},  {: .6f} ]".format(epsilon[i,0], epsilon[i,1], epsilon[i,2]))
            #

            if not os.path.isdir(Phonon.path+"displacements/mode"+str(mode)+"_"+str(disp)):
                os.mkdir(Phonon.path+"displacements/mode"+str(mode)+"_"+str(disp))
            #
            with open(Phonon.path+"displacements/mode"+str(mode)+"_"+str(disp)+"/Epsilon.yaml", "w") as w:
                w.write("\n".join(lines))
            #
        #
    #
#

def calcDipolesMACE(Phonon):
    polar_calc, vib_calc = setup_MACE(Phonon)
    dipoles = np.zeros((len(Phonon.IRmodelist), 2, 3))
    pos0 = Phonon.atoms.get_positions().copy()
    tmp = Phonon.atoms.copy()
    idx = 0
    for mode in Phonon.IRmodelist:   
        dpos = Phonon.eigenvecs[mode] * Phonon.stepsize

        tmp.set_positions(pos0 + dpos)
        mu_plus = polar_calc.get_property("dipole", tmp)

        tmp.set_positions(pos0 - dpos)
        mu_minus = polar_calc.get_property("dipole", tmp)

        dipoles[idx, 0] = mu_plus
        dipoles[idx, 1] = mu_minus
        idx += 1

    #
    lines = []
    lines.append("System: " + Phonon.name)
    lines.append("Calculator: " + Phonon.polar_model_path)
    lines.append("Units:")
    lines.append(" Length: \"angstrom\"")
    lines.append(" Coordinates: \"direct\"")
    
    lines.append("Lattice:") 
    for j in range(3):
        lines.append("- [ {: .6f},  {: .6f},  {: .6f} ]".format(Phonon.basis[j][0], Phonon.basis[j][1], Phonon.basis[j][2]))
                    
    lines.append("Points:")
    for atom in range(Phonon._nat):
        lines.append("- Symbol: "+Phonon.elements[atom]+" # "+str(atom+1))
        lines.append("  Coordinates: [ {: .6f},  {: .6f},  {: .6f} ]".format(Phonon.direct[atom][0], Phonon.direct[atom][1], Phonon.direct[atom][2]))

    idx = 0
    lines.append("Modes:")
    for mode in Phonon.IRmodelist:
        lines.append("- Mode: "+str(mode))
        lines.append("  Label: \"" + Phonon.labels[mode] +"\"")
        lines.append("  Frequency: {: .6f}".format(Phonon.eigenfreqs[mode]))
        lines.append("  Dipole plus:")
        lines.append("  - [ {: .6f},  {: .6f},  {: .6f} ]".format(dipoles[idx, 0][0], dipoles[idx, 0][1], dipoles[idx, 0][2]))
        lines.append("  Dipole minus:")
        lines.append("  - [ {: .6f},  {: .6f},  {: .6f} ]".format(dipoles[idx, 1][0], dipoles[idx, 1][1], dipoles[idx, 1][2]))
        idx += 1
    #
    with open(Phonon.path+"Dipoles.yaml", "w") as w:
        w.write("\n".join(lines))
    # 
#

def getModesMACE(path):
    with open(path+"Vibrations.yaml", "r") as f:
        Data = yaml.safe_load(f)

    modes = Data["Modes"]
    freqs = [modes[x]["Frequency"] for x in range(len(modes))]
    eigenvecs = np.array([modes[x]["Eigenvector"] for x in range(len(modes))])
    
    return freqs, eigenvecs
#

def getEpsilonMACE(Phonon, folder):
    if not os.path.isfile(folder+"/Epsilon.yaml"):
        calcEpsilonMACE(Phonon)
    #

    with open(folder+"/Epsilon.yaml", "r") as f:
        Data = yaml.safe_load(f)

    Re = np.array([[Data["Dielectric Tensor"][0][0]],
                  [Data["Dielectric Tensor"][1][1]],
                  [Data["Dielectric Tensor"][2][2]],
                  [Data["Dielectric Tensor"][0][1]],
                  [Data["Dielectric Tensor"][1][2]],
                  [Data["Dielectric Tensor"][0][2]]], dtype=float)
    Im = np.zeros((6,1))
    w = np.array([0])

    return w, Im, Re
#

def getDipolesMACE(path):
    with open(path+"Dipoles.yaml", "r") as f:
        Data = yaml.safe_load(f)

    dipoles = {}
    modes = Data["Modes"]

    for i in range(len(modes)):
        dipoles[modes[i]["Mode"]] = {}
        dipoles[modes[i]["Mode"]]["plus"] = modes[i]["Dipole plus"]
        dipoles[modes[i]["Mode"]]["minus"] = modes[i]["Dipole minus"]
    #

    return dipoles
#
