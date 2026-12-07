#!/usr/bin/env python

import numpy as np
from src.API import Phonon
from src.calcTensors import symmetrizeTensors
from src.Symmetries import CHAR_TABLES, HM_TO_SCHOENFLIES, analyzeRamanTensors, getRamanSilent

def setup_pointgroup(pointgroup):
    labels = [x for x in CHAR_TABLES[HM_TO_SCHOENFLIES[pointgroup]]["irreps"].keys()]
    ramantensors = analyzeRamanTensors(pointgroup, varprint=False)
    silents = getRamanSilent([0], labels, pointgroup)
    ramandata = np.array([[10, complex(1,1), complex(2,2), complex(3,3), complex(4,4), complex(5,5), complex(6,6), 7, 8]])
    return labels, ramantensors, silents, ramandata
#

########################
# Test the Raman tensor symmetrization
# including calculation of degenerates
# each point group and associated modes separately
print("Testing the symmetrization of Raman tensors for each point group and mode symmetry")


################################
print("1:")
labels, ramantensors, silents, ramandata = setup_pointgroup("1")

print("1: A1")
degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
refdata = np.array([[10, complex(1,1), complex(2,2), complex(3,3), complex(4,4), complex(5,5), complex(6,6), 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("1: A1 Ok")
####################################
print("3m:")
labels, ramantensors, silents, ramandata = setup_pointgroup("3m")

print("3m: A1")
degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
refdata = np.array([[10, complex(1.5,1.5), complex(1.5,1.5), complex(3,3), 0, 0, 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("3m: A1 Ok")

print("3m: E")
degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
c = np.sqrt(4**2+0.5**2)
d = np.sqrt(5**2+6**2)
refdata0 = np.array([[10, 0, 0, 0, complex(c,c), 0, complex(d,d), 7, 8]])
refdata1 = np.array([[10, complex(c,c), -complex(c,c), 0, 0, complex(d,d), 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata0, atol=1e-12)
np.testing.assert_allclose(degentensor[:,:,1], refdata1, atol=1e-12)
print("3m: E Ok")
##########################################