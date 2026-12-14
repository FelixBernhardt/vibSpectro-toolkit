#!/usr/bin/env python

import numpy as np
from src.API import Phonon
from src.calcTensors import symmetrizeTensors
from src.Symmetries import CHAR_TABLES, HM_TO_SCHOENFLIES, analyzeRamanTensors, getRamanSilent

def setup_pointgroup(pointgroup):
    labels = [x for x in CHAR_TABLES[HM_TO_SCHOENFLIES[pointgroup]]["irreps"].keys()]
    ramantensors = analyzeRamanTensors(pointgroup, varprint=False)
    silents = getRamanSilent([0], labels, pointgroup)
    ramandata = np.array([[np.random.rand(), complex(np.random.rand(),np.random.rand()), complex(np.random.rand(),np.random.rand()), complex(np.random.rand(),np.random.rand()), complex(np.random.rand(),np.random.rand()), complex(np.random.rand(),np.random.rand()), complex(np.random.rand(),np.random.rand()), np.random.rand(), np.random.rand()]])
    return labels, ramantensors, silents, ramandata
#

def run_test(pointgroup, label, refdata, degentensor):
    print(pointgroup+": "+label)
    for j in range(len(refdata)):
        np.testing.assert_allclose(degentensor[:,:,j], refdata[j], atol=1e-12)
    #
#


########################
# Test the Raman tensor symmetrization
# including calculation of degenerates
# each point group and associated modes separately
# pointgruops with same raman tensors are grouped together
# the placzeck invariants are not recalculated as in the real code (they should be invariant)
print("Testing the symmetrization of Raman tensors for each point group and mode symmetry")


################################
for pg in ["1", "-1"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)
    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    refdata = [ramandata]
    run_test(pg, labels[0], refdata, degentensor)

################################
for pg in["2", "m", "2/m"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)
    
    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], ramandata[0][1], ramandata[0][2], ramandata[0][3], ramandata[0][4], 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], 0, 0, 0, 0, ramandata[0][5], ramandata[0][6], ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[1], refdata, degentensor)

####################################
for pg in ["222", "mm2", "mmm"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], ramandata[0][1], ramandata[0][2], ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], 0, 0, 0, ramandata[0][4], 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[1], refdata, degentensor)

    degentensor = symmetrizeTensors([2], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], 0, 0, 0, 0, 0, ramandata[0][6], ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[2], refdata, degentensor)

    degentensor = symmetrizeTensors([3], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], 0, 0, 0, 0, ramandata[0][5], 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[3], refdata, degentensor)

####################################
for pg in ["4", "4/m"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
    c = (ramandata[0][1]-ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], c, -c, 0, ramandata[0][4], 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[1], refdata, degentensor)

    degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
    e = np.sqrt((ramandata[0][5]/2)**2+(ramandata[0][6]/2)**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, e, e, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, e, -e, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[2], [refdata0, refdata1], degentensor)

####################################
for pg in ["-4"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    # only E modes need to be tested
    degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
    e = np.sqrt((ramandata[0][5]/2)**2+(ramandata[0][6]/2)**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, e, e, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, -e, e, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[2], [refdata0, refdata1], degentensor)

####################################
for pg in ["422", "-42m"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
    c = (ramandata[0][1]-ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], c, -c, 0, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[1], refdata, degentensor)

    degentensor = symmetrizeTensors([2], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], 0, 0, 0, ramandata[0][4], 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[2], refdata, degentensor)

    degentensor = symmetrizeTensors([3,4], labels, ramantensors, ramandata)
    e = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, e, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, 0, e, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[3], [refdata0, refdata1], degentensor)

####################################
for pg in ["4/mmm"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1], labels, ramantensors, ramandata)
    c = (ramandata[0][1]-ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], c, -c, 0, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[1], refdata, degentensor)

    degentensor = symmetrizeTensors([2], labels, ramantensors, ramandata)
    refdata = [np.array([[ramandata[0][0], 0, 0, 0, ramandata[0][4], 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[2], refdata, degentensor)

    degentensor = symmetrizeTensors([3,4], labels, ramantensors, ramandata)
    e = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, e, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, 0, -e, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[3], [refdata0, refdata1], degentensor)

####################################
for pg in ["3", "-3"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    c = np.sqrt(ramandata[0][4]**2+((ramandata[0][1]-ramandata[0][2])/2)**2)/2
    e = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)/2
    refdata0 = np.array([[ramandata[0][0], c, -c, 0, c, e, e, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], c, -c, 0, -c, e, -e, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

####################################
for pg in ["3m"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    c = np.sqrt(ramandata[0][4]**2+((ramandata[0][1]-ramandata[0][2])/2)**2)
    d = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, c, 0, d, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], c, -c, 0, 0, d, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

##########################################
for pg in ["32", "-3m"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    c = np.sqrt(ramandata[0][4]**2+((ramandata[0][1]-ramandata[0][2])/2)**2)
    d = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], c, -c, 0, 0, d, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, -c, 0, -d, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

####################################
for pg in ["6", "-6", "6/m"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    c = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)/2
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, c, c, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, c, -c, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

    degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
    e = np.sqrt(ramandata[0][4]**2+((ramandata[0][1]-ramandata[0][2])/2)**2)/2
    refdata0 = np.array([[ramandata[0][0], e, -e, 0, e, 0, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], e, -e, 0, -e, 0, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[2], [refdata0, refdata1], degentensor)

####################################
for pg in ["622", "-62m", "6/mmm"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    c = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, c, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, 0, -c, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

    degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
    e = np.sqrt(ramandata[0][4]**2+((ramandata[0][1]-ramandata[0][2])/2)**2)
    refdata0 = np.array([[ramandata[0][0], e, -e, 0, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, -e, 0, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[2], [refdata0, refdata1], degentensor)

####################################
for pg in ["6mm"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2])/2
    refdata = [np.array([[ramandata[0][0], a, a, ramandata[0][3], 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    c = np.sqrt(ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, 0, c, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, c, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

    degentensor = symmetrizeTensors([2,3], labels, ramantensors, ramandata)
    e = np.sqrt(ramandata[0][4]**2+((ramandata[0][1]-ramandata[0][2])/2)**2)
    refdata0 = np.array([[ramandata[0][0], e, -e, 0, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, -e, 0, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[2], [refdata0, refdata1], degentensor)

####################################

for pg in ["23", "m-3"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2]+ramandata[0][3])/3
    refdata = [np.array([[ramandata[0][0], a, a, a, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    b1 = -ramandata[0][3]/2
    b2 = (ramandata[0][1]-ramandata[0][2])/12*np.sqrt(3)
    b3 = (ramandata[0][1]+ramandata[0][2]+ramandata[0][3])/2
    b = np.sqrt(b1**2+b2**2)
    c = np.sqrt(b2**2+b3**2)

    refdata0 = np.array([[ramandata[0][0], b+np.sqrt(3)*c, b-np.sqrt(3)*c, -2*b, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], c-np.sqrt(3)*b, c+np.sqrt(3)*b, 0, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

    degentensor = symmetrizeTensors([2,3,4], labels, ramantensors, ramandata)
    d = np.sqrt(ramandata[0][4]**2+ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, d, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, 0, d, ramandata[0][7], ramandata[0][8]]])
    refdata2 = np.array([[ramandata[0][0], 0, 0, 0, d, 0, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[2], [refdata0, refdata1, refdata2], degentensor)

####################################
for pg in ["432", "-43m", "m-3m"]:
    labels, ramantensors, silents, ramandata = setup_pointgroup(pg)

    degentensor = symmetrizeTensors([0], labels, ramantensors, ramandata)
    a = (ramandata[0][1]+ramandata[0][2]+ramandata[0][3])/3
    refdata = [np.array([[ramandata[0][0], a, a, a, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])]
    run_test(pg, labels[0], refdata, degentensor)

    degentensor = symmetrizeTensors([1,2], labels, ramantensors, ramandata)
    b0 = (ramandata[0][1]+ramandata[0][2]-2*ramandata[0][3])/6
    b1 = (-np.sqrt(3)*ramandata[0][1]+np.sqrt(3)*ramandata[0][2])/6
    b = np.sqrt(b0**2+b1**2)
    refdata0 = np.array([[ramandata[0][0], b, b, -2*b, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], -np.sqrt(3)*b, np.sqrt(3)*b, 0, 0, 0, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[1], [refdata0, refdata1], degentensor)

    degentensor = symmetrizeTensors([2,3,4], labels, ramantensors, ramandata)
    d = np.sqrt(ramandata[0][4]**2+ramandata[0][5]**2+ramandata[0][6]**2)
    refdata0 = np.array([[ramandata[0][0], 0, 0, 0, 0, d, 0, ramandata[0][7], ramandata[0][8]]])
    refdata1 = np.array([[ramandata[0][0], 0, 0, 0, 0, 0, d, ramandata[0][7], ramandata[0][8]]])
    refdata2 = np.array([[ramandata[0][0], 0, 0, 0, d, 0, 0, ramandata[0][7], ramandata[0][8]]])
    run_test(pg, labels[2], [refdata0, refdata1, refdata2], degentensor)

####################################