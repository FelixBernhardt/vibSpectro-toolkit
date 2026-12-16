#!/usr/bin/env python

#
# create input files for different DFT codes
#

import os
import numpy as np

def calcDisplace(Phonon, scffile):
    
    # write unit cells with displacements
    disps = [-1, 1]
    print("[calcDisplace]: Generating displacements...")
    if os.path.isdir(Phonon.path+"displacements") == False:
        os.system("mkdir "+Phonon.path+"displacements")
    #
    # df/dx = 1/2h [ f(x+h)-f(x-h) ]
    for mode in Phonon.modelist:
        
        eigvec = np.real(Phonon.eigenvecs[mode])
        
        norm = Phonon._norms[mode]
        for disp in disps:
            file = Phonon.path + "displacements/mode" + str(mode) + "_" + str(disp)
            if os.path.isdir(file) == False:
                os.system("mkdir "+file)
            #
            Phonon.parser.write_file(Phonon._nat, Phonon.basis, Phonon.cartesian, Phonon.elements, file, mode, disp, Phonon.stepsize, eigvec, norm, scffile)
            Phonon.parser.link_file(file)
        #
    #
    print("[calcDisplace]: Done.")
#

def calcDisplaceOvertones(Phonon, scffile):
    
    # write unit cells with displacements
    disps1 = [-1, 1]
    disps2 = [-1, 1]
    print("[calcDisplaceOvertones]: Generating displacements...")
    if os.path.isdir(Phonon.path+"displacements") == False:
        os.system("mkdir "+Phonon.path+"displacements")
    #
    for mode in Phonon.combinedmodelist:
        
        eigvec1 = np.real(Phonon.eigenvecs[mode[0]])
        eigvec2 = np.real(Phonon.eigenvecs[mode[1]])

        # df/dxdy = 1/4hk [ f(x+k,y+h)-f(x-k,y+h)-f(x+k,y-h)+f(x-k,y-h) ]
        for disp1 in disps1:
            for disp2 in disps2:
                file=Phonon.path+"displacements/mode"+str(mode[0])+"_"+str(mode[1])+"_"+str(disp1)+"_"+str(disp2)
                if os.path.isdir(file) == False:
                    os.system("mkdir "+file)
                #
                displacement = disp1*eigvec1+disp2*eigvec2
                norm = np.linalg.norm(displacement)
                Phonon.parser.write_file(Phonon._nat, Phonon.basis, Phonon.positions, Phonon.elements, file, mode, 1, Phonon.stepsize, displacement, norm, scffile)
                Phonon.parser.link_file(file)
            #
        #
    #

    print("[calcDisplaceOvertones]: Done.")
#