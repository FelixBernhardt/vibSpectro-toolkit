#!/usr/bin/env python

#
# calculates the Raman tensors
#

import os, re
import numpy as np
from src.Symmetries import eps0, findInListOfList

def placzeckInvs(Intensity, col):
    # get Placzeck-invariants
    G0 = np.abs(Intensity[0][col-1] + Intensity[1][col-1] + Intensity[2][col-1])**2/3.0
    G1 = 0
    G2 = (np.abs(Intensity[0][col-1] - Intensity[1][col-1])**2 \
          + np.abs(Intensity[0][col-1] - Intensity[2][col-1])**2 \
          + np.abs(Intensity[1][col-1] - Intensity[2][col-1])**2)/3.0 \
          + 2*(np.abs(Intensity[3][col-1])**2 + np.abs(Intensity[4][col-1])**2 + np.abs(Intensity[5][col-1])**2)
    perp = np.sqrt(5*G1 + 3*G2)
    back = np.sqrt(10*G0 + 4*G2)
    #avg = np.sqrt(10*G0 + 5*G1 + 7*G2) # parallel and perpendicular components added together
    return perp, back
#

def alignOmega(w1, w2, Im1_tmp, Re1_tmp, Im2_tmp, Re2_tmp):
    w = np.linspace(0, w1[-1], num=len(w1))

    Im1 = np.empty((6, len(w)))
    Re1 = np.empty((6, len(w)))
    Im2 = np.empty((6, len(w)))
    Re2 = np.empty((6, len(w)))

    for j in range(6):
        Im1[j] = np.interp(w, w1, Im1_tmp[j])
        Re1[j] = np.interp(w, w1, Re1_tmp[j])
        Im2[j] = np.interp(w, w2, Im2_tmp[j])
        Re2[j] = np.interp(w, w2, Re2_tmp[j])
    #
    return w, Im1, Re1, Im2, Re2
#

def calcRaman(w, Im1, Re1, Im2, Re2, stepsize, basis):
    # get the derivative with respect to phonon-mode
    ramantensor = []
    V0 = np.linalg.det(basis) # angst^3

    I = np.empty((6, len(w)), dtype=complex)
    for i in range(len(w)):
        for j in range(6):
            I[j][i] = (complex(Re1[j][i]-Re2[j][i], Im1[j][i]-Im2[j][i]))/( 2*stepsize*10**(-10) ) * eps0 * V0
        #
        perp, back = placzeckInvs(I, i)
        ramantensor.append([w[i], I[0][i-1], I[1][i-1], I[2][i-1], I[3][i-1], I[4][i-1], I[5][i-1], perp, back])
    #
    return np.array(ramantensor)
#

def calcRamanOvertones(w, Im1, Re1, Im2, Re2, Im3, Re3, Im4, Re4, stepsize, basis):
    # get the second derivative with respect to phonon-modes
    ramantensor = []
    V0 = np.linalg.det(basis) # angst^3

    I = np.empty((6, len(w)), dtype=complex)
    for i in range(len(w)):
        for j in range(6):
            I[j][i] = (complex(Re1[j][i]-Re2[j][i]-Re3[j][i]+Re4[j][i], Im1[j][i]-Im2[j][i]-Im3[j][i]+Im4[j][i]))/( 4*stepsize*10**(-10) ) * eps0 * V0
        #
        perp, back = placzeckInvs(I, i)
        ramantensor.append([w[i], I[0][i-1], I[1][i-1], I[2][i-1], I[3][i-1], I[4][i-1], I[5][i-1], perp, back])
    #
    return np.array(ramantensor)
#

def symmetrizeTensors(modes, labels, ramantensors, ramandata):
    # get the corresponding general ramantensors
    Rn = []
    indx = []

    label = labels[modes[0]]
    for i in range(int(len(ramantensors)/2)):
        if label in ramantensors[2*i] and "'" not in label.replace(ramantensors[2*i], "", 1):
            indx.append(i)
            Rn.append(ramantensors[2*i+1])
        #
    #
    
    Rb = []
    Rb3 = []
    # decompose general tensors into their coefficients
    for letter in ["a", "b", "c", "d", "e", "f"]:
        for R in Rn:
            foundOne = False
            tmp_R = np.zeros((3,3))
            for i in range(3):
                for j in range(3):
                    tmp = re.findall(letter, R[i,j])
                    if tmp != []:
                        foundOne = True
                        tmp = re.split(letter, R[i,j])
                    
                        if tmp[0] == "":
                            tmp_R[i,j] = 1
                        elif tmp[0] == "-":
                            tmp_R[i,j] = -1
                        elif len(tmp[0]) == 2:
                            if tmp[0][0] == "\u221A":
                                tmp_R[i,j] = np.sqrt(float(tmp[0][1]))
                            elif tmp[0][1] == "\u221A" and tmp[0][0] == "-":
                                tmp_R[i,j] = -np.sqrt(float(tmp[0][2]))
                            else:
                                tmp_R[i,j] = -float(tmp[0][-1])
                            #
                        elif len(tmp[0]) > 2:
                            if tmp[0][0] == "\u221A":
                                tmp_R[i,j] = np.sqrt(float(tmp[0][1]))
                            elif tmp[0][1] == "\u221A" and tmp [0][0] == "-":
                                tmp_R[i,j] = -np.sqrt(float(tmp[0][2]))
                            elif tmp[0][2] == "\u221A" and tmp[0][1] == "+":
                                tmp_R[i,j] = np.sqrt(float(tmp[0][3]))
                            elif tmp[0][2] == "\u221A" and tmp[0][1] == "-":
                                tmp_R[i,j] = -np.sqrt(float(tmp[0][3]))
                            #
                        else:
                            tmp_R[i,j] = float(tmp[0][-1])
                        #
                    #
                #
            #
        
            if foundOne == True:
                Rb.append(np.array(tmp_R))
                Rb3.append([letter, np.array(tmp_R)])
            #
        #
    #

    # reorder matrices by letters
    E = []
    for letter in ["a", "b", "c", "d", "e", "f"]:
        for j in range(len(Rb)):
            if letter == Rb3[j][0]:
                E.append(Rb3[j][1])
            #
        #
    #

    # get the calculated, degenerate raman tensor
    data = ramandata

    w = []
    I = []
    for i in range(len(data)):
        w.append(np.real(data[i,0]))
        A = np.zeros((3,3), dtype=complex)
        A[0,0] = data[i,1]
        A[1,1] = data[i,2]
        A[2,2] = data[i,3]
        A[0,1] = data[i,4]
        A[1,2] = data[i,5]
        A[0,2] = data[i,6]
        A[1,0] = A[0,1]
        A[2,1] = A[1,2]
        A[2,0] = A[0,2]
        A = np.nan_to_num(A, nan=0.0)

        # decompose calculated tensor into its general tensor components, only mode-mixing included
        x = np.array( np.linalg.lstsq( np.column_stack([tmp.reshape(-1) for tmp in E]), A.reshape(-1), rcond=1.e-5)[0] )

        lenmodes = len(modes)
        
        # construct Raman tensors in high symmetry form
        degenerates = np.zeros((lenmodes,9,1), dtype=complex)
        for j in range(lenmodes):
            R_degen = np.zeros((3,3), dtype=complex)
            # get general Raman tensor components
            if lenmodes == 1:
                for k in range(len(E)):
                    R_degen += x[k]*E[k]
            #
            elif lenmodes == 2:
                for k in range(int(len(E)/lenmodes)):
                    R_degen += np.sqrt(x[2*k]**2+x[2*k+1]**2)*E[j+2*k]
                #
            elif lenmodes == 3:
                for k in range(int(len(E)/lenmodes)):
                    R_degen += np.sqrt(x[3*k]**2+x[3*k+1]**2+x[3*k+2]**2)*E[j+3*k]
                #
            #
            #print(R_degen)
            degenerates[j] = [[data[i,0]], [R_degen[0,0]], [R_degen[1,1]], [R_degen[2,2]], [R_degen[0,1]], [R_degen[1,2]], [R_degen[0,2]], [data[i,7]], [data[i,8]]]
        #
        I.append(degenerates)
    #
    I = np.swapaxes(np.array(I, dtype=complex), 1, 3)
    I = np.swapaxes(np.array(I, dtype=complex), 0, 1)

    return I[0,:,:,:]
#
        
def calcTensors(Phonon):
    disps = [-1, 1]
    ramantensor = {}

    print("[calcTensors]: Calculating Raman tensors of modes " + str(Phonon.modelist))
    if os.path.isdir(Phonon.path+"Ramantensors") == False:
        os.system("mkdir "+Phonon.path+"Ramantensors")
    #
    for mode in Phonon.modelist:
        w1, Im1, Re1 = Phonon.parser.get_epsilon(Phonon, "displacements/mode"+str(mode)+"_"+str(disps[0]))
        w2, Im2, Re2 = Phonon.parser.get_epsilon(Phonon, "displacements/mode"+str(mode)+"_"+str(disps[1]))

        if len(w1) > 1 and len(w2) > 1:
            w, Im1, Re1, Im2, Re2 = alignOmega(w1, w2, Im1, Re1, Im2, Re2)
        else:
            # static calculation, off-resonance limit
            w = w1
        #
        ramantensor[mode] = calcRaman(w, Im1, Re1, Im2, Re2, Phonon.stepsize, Phonon.basis) # the unsymmetrized Raman tensor

        # symmetrize tensors and calculate degenerate ones
        if Phonon.nosym == False:
            idx = findInListOfList(Phonon.degenerates, mode)
            degeneratetensors = symmetrizeTensors(Phonon.degenerates[idx[0]], Phonon.labels, Phonon.ramantensors, ramantensor[mode])
            counter = 0
            for degen in Phonon.degenerates[idx[0]]:
                ramantensor[degen] = degeneratetensors[:,:,counter]
                counter += 1
            #
        #
    #
    print("[calcTensors]: Done.")
    return ramantensor
#

def calcTensorsOvertones(path, modelist, parser, basis, degenerates, labels, ramantensors, stepsize, nosym):
    disps1 = [-1, 1]
    disps2 = [-1, 1]
    ramantensor = {}

    print("[calcTensors]: Calculating Raman overtone tensors...")
    if os.path.isdir(path+"Ramantensors") == False:
        os.system("mkdir "+path+"Ramantensors")
    #
    for mode in modelist:
        w1, Im1, Re1 = parser.get_epsilon("displacements/mode"+str(mode[0])+"_"+str(mode[1])+"_"+str(disps1[0])+"_"+str(disps2[0]))
        w2, Im2, Re2 = parser.get_epsilon("displacements/mode"+str(mode[0])+"_"+str(mode[1])+"_"+str(disps1[0])+"_"+str(disps2[1]))
        w3, Im3, Re3 = parser.get_epsilon("displacements/mode"+str(mode[0])+"_"+str(mode[1])+"_"+str(disps1[1])+"_"+str(disps2[0]))
        w4, Im4, Re4 = parser.get_epsilon("displacements/mode"+str(mode[0])+"_"+str(mode[1])+"_"+str(disps1[1])+"_"+str(disps2[1]))

        # align three times for consistency
        w, Im1, Re1, Im2, Re2 = alignOmega(w1, w2, Im1, Re1, Im2, Re2)
        w, Im1, Re1, Im3, Re3 = alignOmega(w1, w3, Im1, Re1, Im3, Re3)
        w, Im1, Re1, Im4, Re4 = alignOmega(w1, w4, Im1, Re1, Im4, Re4)

        ramantensor[mode] = calcRamanOvertones(w, Im1, Re1, Im2, Re2, Im3, Re3, Im4, Re4, stepsize, basis) # the unsymmetrized Raman tensor

        # symmetrize tensors and calculate degenerate ones
        if nosym == False:
            idx = findInListOfList(degenerates, mode)
            degeneratetensors = symmetrizeTensors(degenerates[idx[0]], labels, ramantensors, ramantensor[mode])
            counter = 0
            for degen in degenerates[idx[0]]:
                ramantensor[degen] = degeneratetensors[:,:,counter]
                counter += 1
            #
        #
    #
    print("[calcTensorsOvertones]: Done.")
    return ramantensor
#