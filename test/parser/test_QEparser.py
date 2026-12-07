#!/usr/bin/env python

import numpy as np
from src.API import Phonon
from src.parser.parserPhonopy import au2angstrom

def test_qeparser_struct(path, file, reference_structure):

    test = Phonon("test", path, file)

    if reference_structure == "LiNbO3.pwo":
        basis =  au2angstrom*10.356556*np.array([[0.468773,   0.270646,   0.840834],
                   [-0.468773,   0.270646,   0.840834],  
                   [0.000000,  -0.541292,   0.840834]])
        elements = ["Li", "Li", "Nb", "Nb", "O", "O", "O", "O", "O", "O"]
        masses = [6.941, 6.941, 92.9064, 92.9064, 15.9994, 15.9994, 15.9994, 15.9994, 15.9994, 15.9994]
        _nat = 10
        cartesian = au2angstrom*10.356556*np.array([[0.0000000,  -0.0000000,   1.8110314],
        [0.0000000,  -0.0000000,   0.5497798],
        [0.0000000,  -0.0000000,   0.0014561],
        [0.0000000,  -0.0000000,   1.2627077],
        [0.2853380,  -0.0298864,   1.5201335],
        [-0.1685514,  -0.2321667,   1.5201335],
        [-0.1167866,   0.2620532,   1.5201335],
        [-0.3002216,   0.0384795,   1.0997163],
        [0.1834351,   0.2407598,   1.0997163],
        [0.1167866,  -0.2792393,   1.0997163]])
        direct = [cartesian[x].dot(np.linalg.inv(basis)) for x in range(_nat)]

    #
    # since ase uses somewhat crude calculations (?) to extract atomic positions, quite high tolerance values
    # masses can be defined with a quite large error as well, depending on the source
    np.testing.assert_allclose(test.basis, basis, atol=1e-8)
    np.testing.assert_array_equal(test.elements, elements)
    np.testing.assert_allclose(test.masses, masses, atol=1e-3)
    np.testing.assert_allclose(test._nat, _nat, atol=0)
    np.testing.assert_allclose(test.direct, direct, atol=5e-6)
    np.testing.assert_allclose(test.cartesian, cartesian, atol=5e-6)
#

def test_qeparser_phon(path, file, reference_phonons):
    
    test = Phonon("test", path, file)

    if reference_phonons == "LiNbO3.pho":
        eigenfreqs = np.array([-3.663808,
      -3.663808,
      18.967595,
     147.999468,
     147.999468,
     214.985037,
     219.904386,
     219.904386,
     241.800349,
     259.277072,
     259.277072,
     274.323107,
     289.122500,
     316.274056,
     316.274056,
     333.542398,
     353.635435,
     353.635435,
     366.345183,
     366.345183,
     397.023264,
     420.658710,
     420.658710,
     441.117588,
     563.349091,
     563.349091,
     604.399307,
     656.767472,
     656.767472,
     874.150875])
        eigenvecs = np.array([])

    if test.ordering == "descending":
        for mode in test.modelist:
            np.testing.assert_allclose(test.eigenfreqs[3*test._nat-mode+1], eigenfreqs[mode-1], atol=1e-3)
            np.testing.assert_allclose(test.eigenvecs[3*test._nat-mode+1], eigenvecs[mode-1], atol=1e-8)
        #
    #
    elif test.ordering == "ascending":
        for mode in test.modelist:
            np.testing.assert_allclose(test.eigenfreqs[mode], eigenfreqs[mode-1], atol=1e-3)
            np.testing.assert_allclose(test.eigenvecs[mode], eigenvecs[mode-1], atol=1e-8)
        #
    #
#

def test_qeparser_born(path, file, reference_born):

    test = Phonon("test", path, file, born=True)

    if reference_born == "LiNbO3.pho":
        eps_inf = np.array([[5.535330995334,          0.000000000000,          0.000000000000],
         [-0.000000000000,          5.535330995334,          0.000000000000],
         [ 0.000000000000,          0.000000000000,          5.368163636456]])
        born = np.array([ [[1.199029332033,          0.248959750334,         -0.000000000000],
         [-0.248959750334,          1.199029332033,         -0.000000000000],
         [-0.000000000000,          0.000000000000,          1.027837499881]],

         [[1.199029332033,         -0.248959750334,          0.000000000000],
          [0.248959750334,          1.199029332033,         -0.000000000000],
          [0.000000000000,         -0.000000000000,          1.027837499881]],
     
          [[7.299549595629,         -1.605569566976,         -0.000000000000],
          [1.605569566976,          7.299549595629,         -0.000000000000],
          [0.000000000000,         -0.000000000000,          6.789478593121]],
     
          [[7.299549595629,          1.605569566976,          0.000000000000],
         [-1.605569566976,          7.299549595629,         -0.000000000000],
         [-0.000000000000,         -0.000000000000,          6.789478593121]],
     
         [[-3.220404678970,          1.271083078432,         -1.541476268826],
          [1.180260476111,         -2.442911315986,          1.044359478843],
         [-1.455876603617,          1.025937380508,         -2.605689656267]],
     
         [[-3.698747552551,         -0.904089089284,          1.675179973775],
         [-0.994911691605,         -1.964568442405,          0.812777868713],
          [1.616426136021,          0.747857433254,         -2.605689656267]],
     
         [[-1.575821760913,         -0.230760085666,         -0.133703704948],
         [-0.321582687987,         -4.087494234043,         -1.857137347556],
         [-0.160549532404,         -1.773794813762,         -2.605689656267]],
     
         [[-3.698747552551,          0.904089089284,         -1.675179973775],
          [0.994911691605,         -1.964568442405,          0.812777868713],
         [-1.616426136021,          0.747857433254,         -2.605689656267]],
     
         [[-3.220404678970,         -1.271083078432,          1.541476268826],
         [-1.180260476111,         -2.442911315986,          1.044359478843],
          [1.455876603617,          1.025937380508,         -2.605689656267]],
     
         [[-1.575821760913,          0.230760085666,          0.133703704948],
          [0.321582687987,         -4.087494234043,         -1.857137347556],
          [0.160549532404,         -1.773794813762,         -2.605689656267]]])

    np.testing.assert_allclose(test.eps_inf, eps_inf, atol=1.e-8)
    np.testing.assert_allclose(test.born, born, atol=1.e-8)
#

######################################################################
# Running the tests
#####################################################################

##############################
# test different structures
# LiNbO3
test_qeparser_struct("./", "LiNbO3.pwo", "LiNbO3.pwo") # TODO
# add some more....

##############################
# test phonons with different modelists
# LiNbO3
#test_qeparser_phon("./", "LiNbO3.pwo", 12, "OUTCAR_LiNbO3")


##############################
# test born
test_qeparser_born("./", "LiNbO3.pwo", "LiNbO3.pho")

##############################
# test dielectric function
#test_qeparser_epsilon("./", "LiNbO3.pwo", "LiNbO3")
