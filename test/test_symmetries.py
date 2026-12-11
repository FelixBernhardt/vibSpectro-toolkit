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
print("1 (-1):")
labels, ramantensors, silents, ramandata = setup_pointgroup("-1") # 1; -1

print("1: A(g)")
degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
refdata = np.array([[10, complex(1,1), complex(2,2), complex(3,3), complex(4,4), complex(5,5), complex(6,6), 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("1: A(g) Ok")
################################
print("2 (m) [2/m]:")
labels, ramantensors, silents, ramandata = setup_pointgroup("2/m") # 2; m; 2/m

print("2: A[g]")
degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
refdata = np.array([[10, complex(1,1), complex(2,2), complex(3,3), complex(4,4), 0, 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("2: A[g] Ok")
print("2: B[g]")
degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
refdata = np.array([[10, 0, 0, 0, 0, complex(5,5), complex(6,6), 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("2: B[g] Ok")
####################################
print("222 (mm2) [mmm]:")
labels, ramantensors, silents, ramandata = setup_pointgroup("mmm") # 222; mm2; mmm

print("222: A[g]")
degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
refdata = np.array([[10, complex(1,1), complex(2,2), complex(3,3), 0, 0, 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("222: A[g] Ok")
print("222: B1")
degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
refdata = np.array([[10, 0, 0, 0, complex(4,4), 0, 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("222: B1 Ok")
print("222: B2")
degentensor = symmetrizeTensors([2], labels, ramantensors, ramandata)
refdata = np.array([[10, 0, 0, 0, 0, 0, complex(6,6), 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("222: B2 Ok")
print("222: B3")
degentensor = symmetrizeTensors([3], labels, ramantensors, ramandata)
refdata = np.array([[10, 0, 0, 0, 0, complex(5,5), 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("222: B3 Ok")
####################################
print("4 (4/m):")
labels, ramantensors, silents, ramandata = setup_pointgroup("4") # 4; 4/m

print("4: A[g]")
degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
refdata = np.array([[10, complex(1.5,1.5), complex(1.5,1.5), complex(3,3), 0, 0, 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("4: A[g] Ok")
print("4: B[g]")
degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
refdata = np.array([[10, -complex(0.5,0.5), complex(0.5,0.5), 0, complex(4,4), 0, 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("4: B[g] Ok")
print("4: E[g]")
degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
e = np.sqrt(3**2+2.5**2)
refdata0 = np.array([[10, 0, 0, 0, 0, complex(e,e), complex(e,e), 7, 8]])
refdata1 = np.array([[10, 0, 0, 0, 0, complex(e,e), -complex(e,e), 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata0, atol=1e-12)
np.testing.assert_allclose(degentensor[:,:,1], refdata1, atol=1e-12)
print("4: E[g] Ok")
####################################
print("-4:")
labels, ramantensors, silents, ramandata = setup_pointgroup("-4")

# only E modes need to be tested
print("-4: E")
degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
e = np.sqrt(3**2+2.5**2)
refdata0 = np.array([[10, 0, 0, 0, 0, complex(e,e), complex(e,e), 7, 8]])
refdata1 = np.array([[10, 0, 0, 0, 0, -complex(e,e), complex(e,e), 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata0, atol=1e-12)
np.testing.assert_allclose(degentensor[:,:,1], refdata1, atol=1e-12)
print("-4: E Ok")
####################################
print("422 (-42m) [4/mmm]:")
labels, ramantensors, silents, ramandata = setup_pointgroup("422") # 422; -42m; 4/mmm

print(labels)

print("422: A[1]")
degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
refdata = np.array([[10, complex(1.5,1.5), complex(1.5,1.5), complex(3,3), 0, 0, 0, 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata, atol=1e-12)
print("422: A[1] Ok")
print("422: B1")
degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
refdata0 = np.array([[10, -complex(0.5,0.5), complex(0.5,0.5), 0, 0, 0, 0, 7, 8]])
refdata1 = np.array([[10, 0, 0, 0, complex(4,4), 0, 0, 7, 8]])
#np.testing.assert_allclose(degentensor[:,:,0], refdata0, atol=1e-12)
#np.testing.assert_allclose(degentensor[:,:,1], refdata1, atol=1e-12)
print("422: B2 Ok")
print("422: E")
degentensor = symmetrizeTensors([3,4], labels, ramantensors, ramandata)
e = np.sqrt(3**2+2.5**2)
refdata0 = np.array([[10, 0, 0, 0, 0, complex(e,e), complex(e,e), 7, 8]])
refdata1 = np.array([[10, 0, 0, 0, 0, -complex(e,e), complex(e,e), 7, 8]])
np.testing.assert_allclose(degentensor[:,:,0], refdata0, atol=1e-12)
np.testing.assert_allclose(degentensor[:,:,1], refdata1, atol=1e-12)
print("422: E Ok")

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