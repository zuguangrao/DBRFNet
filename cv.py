#!/usr/bin/env python
# coding: utf-8
"""

10 fold cross-validation classification analysis of BCI Comp IV-2a and Korea datasets
@author: Ravikiran Mane

"""
import numpy as np
import torch
import sys
import os
import time
import csv
import random
import math
import copy
import xlwt
from statistics import mean
masterPath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(masterPath, 'centralRepo'))
sys.path.insert(1, os.path.join(masterPath, 'models'))
from eegDataset import eegDataset
from baseModel import baseModel
import networks
import transforms
from saveData import fetchData
import warnings
from sklearn.exceptions import UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
from braindecode.preprocessing import *
from my_utils import *

# reporting settings
debug = False

def cv(datasetId = None, network = None, nGPU = None, subTorun=None,argument=False):

    #%% Set the defaults use these to quickly run the network
    datasetId = datasetId or 0
    network = network or 'DBRFNet'
    nGPU = nGPU or 0
    subTorun= subTorun or None
    selectiveSubs = False
    argument = False
    
    # decide which data to operate on:
    # datasetId ->  0:BCI-IV-2a data,    1: BCI-IV-2a data   2: HighGamma
    datasets = ['BCICIV-2A', 'BCICIV-2B','HighGamma']
    
    #%% Define all the model and training related options here.
    config = {}

    # Data load options:
    config['preloadData'] = False # whether to load the complete data in the memory

    # Random seed
    config['randSeed']  = 20190821

    # Network related details
    config['network'] = network
    config['batchSize'] = 64

    if datasetId == 0:
        config['modelArguments'] = {'n_chans': 22, 'n_times': 1000,'n_outputs': 4}
        modeInFol = 'rawPython'
    elif datasetId == 1:
        config['modelArguments'] = {'n_chans': 3, 'n_times': 1000, 'n_outputs': 2}
        modeInFol = 'rawPython'
    elif datasetId == 2:
        config['modelArguments']= {'n_chans': 44, 'n_times': 1000,'n_outputs': 4}
        modeInFol = 'multiviewPython'

    # Training related details
    config['modelTrainArguments'] = {'stopCondi':  {'c': {'Or': {'c1': {'MaxEpoch': {'maxEpochs': 1500, 'varName' : 'epoch'}},
                                                       'c2': {'NoDecrease': {'numEpochs' : 200, 'varName': 'valInacc'}} } }},
          'classes': [0,1,2,3], 'sampler' : 'RandomSampler', 'loadBestModel': True,
          'bestVarToCheck': 'valInacc', 'continueAfterEarlystop':True,'lr': 1e-3,'network':network}
    if datasetId ==1:
        config['modelTrainArguments']['classes'] = [0,1] # 2 class data

    config['transformArguments'] = None
    # add some more run specific details.
    config['cv'] = 'subSpecific-Kfold'
    config['kFold'] = 5
    config['data'] = 'raw'
    config['subTorun'] = subTorun

    # CV fold details.
    # These files have been written to achieve consistent division of trials in 
    # fold across all methods.
    # For random division set config['loadCVFold'] to False
    config['loadCVFold'] = True
    config['pathCVFold'] = {0: 'CVIdx-subSpec-bci42a-seq.json',
                            1: 'CVIdx-subSpec-bci42b-seq.json',
                            2:'CVIdx-subSpec-highgamma-seq.json'}
    # network initialization details:
    config['loadNetInitState'] = True;
    config['pathNetInitState'] = config['network']+ '_'+ str(datasetId)

    #%% Define data path things here. Do it once and forget it!
    # Input data base folder:
    config['inDataPath'] = os.path.join(masterPath, 'data')

    # set final input location
    #
    config['inDataPath'] = os.path.join(config['inDataPath'], datasets[datasetId], modeInFol)

    # Path to the input data labels file
    config['inLabelPath'] = os.path.join(config['inDataPath'], 'dataLabels.csv')

    # give ful path to the pathCVFold
    for key, val in config['pathCVFold'].items():
        config['pathCVFold'][key] = os.path.join(masterPath,'cvFiles', val)
    config['pathCVFold']  = config['pathCVFold'][datasetId]
    if (not os.path.exists(config['pathCVFold'])) or config['kFold'] != 10:
        config['loadCVFold'] = False # cv fold divisions are only provided for 10-fold cv.
    
    # Output folder:
    # Lets store all the outputs of the given run in folder.
    config['outPath'] = os.path.join(masterPath, 'output')
    config['outPath'] = os.path.join(config['outPath'], datasets[datasetId], 'cv')

    # Network initialization:
    config['pathNetInitState'] = os.path.join(masterPath, 'netInitModels', config['pathNetInitState']+'.pth')
    # check if the file exists else raise a flag
    config['netInitStateExists'] = os.path.isfile(config['pathNetInitState'])

    # based on current date and time -> always unique!
    randomFolder = str(time.strftime("%Y-%m-%d--%H-%M", time.localtime()))+ '-'+str(random.randint(1,1000))
    config['outPath'] = os.path.join(config['outPath'],config['network'], randomFolder,'')
    # create the path
    if not os.path.exists(config['outPath']):
        os.makedirs(config['outPath'])
    print('Outputs will be saved in folder : ' + config['outPath'])

    # Write the config dictionary
    dictToCsv(os.path.join(config['outPath'],'config.csv'), config)

    #%% Check and compose transforms
    if config['transformArguments'] is not None:
        if len(config['transformArguments']) >1 :
            transform = transforms.Compose([transforms.__dict__[key](**value) for key, value in config['transformArguments'].items()])
        else:
            transform = transforms.__dict__[list(config['transformArguments'].keys())[0]](**config['transformArguments'][list(config['transformArguments'].keys())[0]])
    else:
        transform = None

    #%% check and Load the data
    print('Data loading in progress')
    fetchData(os.path.dirname(config['inDataPath']), datasetId) # Make sure that all the required data is present!
    data = eegDataset(dataPath = config['inDataPath'], dataLabelsPath= config['inLabelPath'], preloadData = config['preloadData'], transform= transform)
    print('Data loading finished')
    
    # Select only the session 1 data because we will be doing cv on session 1 data.
    if len(data.labels[0])>4:
        idx = [i for i, x in enumerate(data.labels) if x[4] == '0']
        data.createPartialDataset(idx)
        
    #%% Check and load the model
    sys.path.insert(0, masterPath)
    import models as m
    modelnames = [name for name in m.__dict__.keys() if not name.startswith("_")]
    if config['network'] in networks.__dict__.keys():
        network = networks.__dict__[config['network']]# 自定义 networks.py 模型
    elif config['network'] in modelnames:
        network = getattr(m, config['network'])
    else:
        raise AssertionError('No network named ' + config['network'] +'is not defined in networks.py or braindecode.models')

    #%% check and load/save the the network initialization.
    if config['loadNetInitState']:
        if config['netInitStateExists']:
            netInitState = torch.load(config['pathNetInitState'])
        else:
            setRandom(config['randSeed'])
            net = network(**config['modelArguments'])  # braindecode 里的模型
            netInitState = net.to('cpu').state_dict()
            torch.save(netInitState, config['pathNetInitState'])

    #%% Find all the subjects to run 
    subs = sorted(set([d[3] for d in data.labels]))
    nSub = len(subs)
    
    ## Set sub2run
    if selectiveSubs:
        config['subTorun'] = config['subTorun']
    else:
        if config['subTorun']:
            config['subTorun'] = list(range(config['subTorun'][0], config['subTorun'][1]))
        else:
            config['subTorun'] = list(range(nSub))

    #%% Let the training begin
    trainResults = []
    valResults = []
    testResults = []

    for i, sub in enumerate(subs):
        # for each subject
        if i not in config['subTorun']:
            continue

        start = time.time()

        # Run the cross-validation over all the folds
        subIdx = [i for i, x in enumerate(data.labels) if x[3] in sub]
        subY = [data.labels[i][2] for i in subIdx]

        if config['loadCVFold']:
            subIdxFold = loadSplitFold(subIdx, config['pathCVFold'], i)
        else:
            subIdxFold = generateBalancedFolds(subIdx, subY, config['kFold'] )

        trainResultsCV = []
        valResultsCV = []
        testResultsCV = []

        for j, folds in enumerate(subIdxFold):
            # for each fold:
            testIdx = folds
            rFolds = copy.deepcopy(subIdxFold)
            if j+1 < config['kFold']:
                valIdx = rFolds[j+1]
            else:
                valIdx = rFolds[0]
            rFolds.remove(testIdx)
            rFolds.remove(valIdx)
            trainIdx = [i for sl in rFolds for i in sl ]

            # separate the train, test and validation data
            testData = copy.deepcopy(data)
            testData.createPartialDataset(testIdx, loadNonLoadedData = True)
            trainData = copy.deepcopy(data)
            trainData.createPartialDataset(trainIdx, loadNonLoadedData = True)
            valData = copy.deepcopy(data)
            valData.createPartialDataset(valIdx, loadNonLoadedData = True)

            # Call the network
            net = network(**config['modelArguments'])
            net.load_state_dict(netInitState, strict=False)
            outPathSub = os.path.join(config['outPath'], 'sub'+ str(i), 'fold'+ str(j))
            model = baseModel(net=net, resultsSavePath=outPathSub, batchSize= config['batchSize'], nGPU = nGPU)
            model.train(trainData, valData, testData, **config['modelTrainArguments'])

            # extract the important results.
            trainResultsCV.append([d['results']['trainBest'] for d in model.expDetails])
            valResultsCV.append([d['results']['valBest'] for d in model.expDetails])
            testResultsCV.append([d['results']['test'] for d in model.expDetails])

        # Average the results. : This is only required for excel based reporting
        # You don't need this if you plan to just note the results from a terminal
        trainAccCV = [[r['acc'] for r in result] for result in trainResultsCV]
        trainAccCV = list(map(list, zip(*trainAccCV)))
        trainAccCV = [mean(data) for data in trainAccCV]
        valAccCV = [[r['acc'] for r in result] for result in valResultsCV]
        valAccCV = list(map(list, zip(*valAccCV)))
        valAccCV = [mean(data) for data in valAccCV]
        testAccCV = [[r['acc'] for r in result] for result in testResultsCV]
        testAccCV = list(map(list, zip(*testAccCV)))
        testAccCV = [mean(data) for data in testAccCV]

        # kappa
        trainKappaCV = [[r['kappa'] for r in result] for result in trainResultsCV]
        trainKappaCV = list(map(list, zip(*trainKappaCV)))
        trainKappaCV = [mean(data) for data in trainKappaCV]
        valKappaCV = [[r['kappa'] for r in result] for result in valResultsCV]
        valKappaCV = list(map(list, zip(*valKappaCV)))
        valKappaCV = [mean(data) for data in valKappaCV]
        testKappaCV = [[r['kappa'] for r in result] for result in testResultsCV]
        testKappaCV = list(map(list, zip(*testKappaCV)))
        testKappaCV = [mean(data) for data in testKappaCV]

        # f1
        trainF1CV = [[r['f1'] for r in result] for result in trainResultsCV]
        trainF1CV = list(map(list, zip(*trainF1CV)))
        trainF1CV = [mean(data) for data in trainF1CV]
        valF1CV = [[r['f1'] for r in result] for result in valResultsCV]
        valF1CV = list(map(list, zip(*valF1CV)))
        valF1CV = [mean(data) for data in valF1CV]
        testF1CV = [[r['f1'] for r in result] for result in testResultsCV]
        testF1CV = list(map(list, zip(*testF1CV)))
        testF1CV = [mean(data) for data in testF1CV]

        # recall
        trainRecallCV = [[r['recall'] for r in result] for result in trainResultsCV]
        trainRecallCV = list(map(list, zip(*trainRecallCV)))
        trainRecallCV = [mean(data) for data in trainRecallCV]
        valRecallCV = [[r['recall'] for r in result] for result in valResultsCV]
        valRecallCV = list(map(list, zip(*valRecallCV)))
        valRecallCV = [mean(data) for data in valRecallCV]
        testRecallCV = [[r['recall'] for r in result] for result in testResultsCV]
        testRecallCV = list(map(list, zip(*testRecallCV)))
        testRecallCV = [mean(data) for data in testRecallCV]

        # precision
        trainPreCV = [[r['pre'] for r in result] for result in trainResultsCV]
        trainPreCV = list(map(list, zip(*trainPreCV)))
        trainPreCV = [mean(data) for data in trainPreCV]
        valPreCV = [[r['pre'] for r in result] for result in valResultsCV]
        valPreCV = list(map(list, zip(*valPreCV)))
        valPreCV = [mean(data) for data in valPreCV]
        testPreCV = [[r['pre'] for r in result] for result in testResultsCV]
        testPreCV = list(map(list, zip(*testPreCV)))
        testPreCV = [mean(data) for data in testPreCV]

        # same for CM
        trainCmCV = [[r['cm'] for r in result] for result in trainResultsCV]
        trainCmCV = list(map(list, zip(*trainCmCV)))
        trainCmCV = [np.stack(tuple([cm for cm in cms]), axis = 2) for cms in trainCmCV]
        trainCmCV = [np.mean(data, axis =2) for data in trainCmCV]

        valCmCV = [[r['cm'] for r in result] for result in valResultsCV]
        valCmCV = list(map(list, zip(*valCmCV)))
        valCmCV = [np.stack(tuple([cm for cm in cms]), axis = 2) for cms in valCmCV]
        valCmCV = [np.mean(data, axis =2) for data in valCmCV]

        testCmCV = [[r['cm'] for r in result] for result in testResultsCV]
        testCmCV = list(map(list, zip(*testCmCV)))
        testCmCV = [np.stack(tuple([cm for cm in cms]), axis = 2) for cms in testCmCV]
        testCmCV = [np.mean(data, axis =2) for data in testCmCV]

        # Put everything back.
        temp1 = []
        temp2 = []
        temp3 = []
        for iTemp, trainAc in enumerate(trainAccCV):
            temp1.append(
                {'acc': trainAc, 'pre': trainPreCV[iTemp], 'recall': trainRecallCV[iTemp], 'f1': trainF1CV[iTemp],
                 'kappa': trainKappaCV[iTemp], 'cm': trainCmCV[iTemp]})
            temp2.append(
                {'acc': valAccCV[iTemp], 'pre': valPreCV[iTemp], 'recall': valRecallCV[iTemp], 'f1': valF1CV[iTemp],
                 'kappa': valKappaCV[iTemp], 'cm': valCmCV[iTemp]})
            temp3.append(
                {'acc': testAccCV[iTemp], 'pre': testPreCV[iTemp], 'recall': testRecallCV[iTemp], 'f1': testF1CV[iTemp],
                 'kappa': testKappaCV[iTemp], 'cm': testCmCV[iTemp]})

        # append to original results
        trainResults.append(temp1)
        valResults.append(temp2)
        testResults.append(temp3)

        # save the results
        results = {'train:' : trainResults[-1], 'val: ': valResults[-1], 'test': testResults[-1]}
        dictToCsv(os.path.join(outPathSub,'results.csv'), results)

        # Time taken
        print("Time taken = "+ str(time.time()-start))


    #%% Extract and write the results to excel file.
    # This is only required for excel based reporting
    # You don't need this if you plan to just note the results from a terminal

    # lets group the results for all the subjects using experiment.
    # the train, test and val accuracy and cm will be written
    trainAcc = [[r['acc'] for r in result] for result in trainResults]
    trainAcc = list(map(list, zip(*trainAcc)))
    valAcc = [[r['acc'] for r in result] for result in valResults]
    valAcc = list(map(list, zip(*valAcc)))
    testAcc = [[r['acc'] for r in result] for result in testResults]
    testAcc = list(map(list, zip(*testAcc)))

    print("Results sequence is train, val , test")
    print(trainAcc)
    print(valAcc)
    print(testAcc)

    # kappa
    trainKappa = [[r['kappa'] for r in result] for result in trainResults]
    trainKappa = list(map(list, zip(*trainKappa)))
    valKappa = [[r['kappa'] for r in result] for result in valResults]
    valKappa = list(map(list, zip(*valKappa)))
    testKappa = [[r['kappa'] for r in result] for result in testResults]
    testKappa = list(map(list, zip(*testKappa)))

    print(trainKappa)
    print(valKappa)
    print(testKappa)

    # f1
    trainF1 = [[r['f1'] for r in result] for result in trainResults]
    trainF1 = list(map(list, zip(*trainF1)))
    valF1 = [[r['f1'] for r in result] for result in valResults]
    valF1 = list(map(list, zip(*valF1)))
    testF1 = [[r['f1'] for r in result] for result in testResults]
    testF1 = list(map(list, zip(*testF1)))

    print(trainF1)
    print(valF1)
    print(testF1)

    # recall
    trainRecall = [[r['recall'] for r in result] for result in trainResults]
    trainRecall = list(map(list, zip(*trainRecall)))
    valRecall = [[r['recall'] for r in result] for result in valResults]
    valRecall = list(map(list, zip(*valRecall)))
    testRecall = [[r['recall'] for r in result] for result in testResults]
    testRecall = list(map(list, zip(*testRecall)))

    # precision
    trainPre = [[r['pre'] for r in result] for result in trainResults]
    trainPre = list(map(list, zip(*trainPre)))
    valPre = [[r['pre'] for r in result] for result in valResults]
    valPre = list(map(list, zip(*valPre)))
    testPre = [[r['pre'] for r in result] for result in testResults]
    testPre = list(map(list, zip(*testPre)))

    print(trainPre)
    print(valPre)
    print(testPre)

    # append the confusion matrix
    trainCm = [[r['cm'] for r in result] for result in trainResults]
    trainCm = list(map(list, zip(*trainCm)))
    trainCm = [np.concatenate(tuple([cm for cm in cms]), axis = 1) for cms in trainCm]

    valCm = [[r['cm'] for r in result] for result in valResults]
    valCm = list(map(list, zip(*valCm)))
    valCm = [np.concatenate(tuple([cm for cm in cms]), axis = 1) for cms in valCm]

    testCm = [[r['cm'] for r in result] for result in testResults]
    testCm = list(map(list, zip(*testCm)))
    testCm = [np.concatenate(tuple([cm for cm in cms]), axis = 1) for cms in testCm]

    print(trainCm)
    print(valCm)
    print(testCm)

    def write_results_to_excel(savePath,subs,
            trainAcc, valAcc, testAcc,
            trainKappa, valKappa, testKappa,
            trainF1, valF1, testF1,
            trainRecall, valRecall, testRecall,
            trainPre, valPre, testPre,
            trainCm, valCm, testCm):

        book = xlwt.Workbook(encoding="utf-8")
        n_exps = len(trainAcc)
        n_subs = len(subs)

        headers = [
            'SubId', 'trainAcc', 'valAcc', 'testAcc',
            'trainKappa', 'valKappa', 'testKappa',
            'trainF1', 'valF1', 'testF1',
            'trainRecall', 'valRecall', 'testRecall',
            'trainPre', 'valPre', 'testPre'
        ]

        for i in range(n_exps):
            sheet = book.add_sheet(f'exp-{i + 1}', cell_overwrite_ok=True)

            row = 0
            sheet = excelAddData(sheet, [row, 0], headers)
            row += 1

            sheet = excelAddData(sheet, [row, 0], [[s] for s in subs])

            sheet = excelAddData(sheet, [row, 1], [[a] for a in trainAcc[i]])
            sheet = excelAddData(sheet, [row, 2], [[a] for a in valAcc[i]])
            sheet = excelAddData(sheet, [row, 3], [[a] for a in testAcc[i]])

            sheet = excelAddData(sheet, [row, 4], [[k] for k in trainKappa[i]])
            sheet = excelAddData(sheet, [row, 5], [[k] for k in valKappa[i]])
            sheet = excelAddData(sheet, [row, 6], [[k] for k in testKappa[i]])

            sheet = excelAddData(sheet, [row, 7], [[f] for f in trainF1[i]])
            sheet = excelAddData(sheet, [row, 8], [[f] for f in valF1[i]])
            sheet = excelAddData(sheet, [row, 9], [[f] for f in testF1[i]])

            sheet = excelAddData(sheet, [row, 10], [[r] for r in trainRecall[i]])
            sheet = excelAddData(sheet, [row, 11], [[r] for r in valRecall[i]])
            sheet = excelAddData(sheet, [row, 12], [[r] for r in testRecall[i]])

            sheet = excelAddData(sheet, [row, 13], [[p] for p in trainPre[i]])
            sheet = excelAddData(sheet, [row, 14], [[p] for p in valPre[i]])
            sheet = excelAddData(sheet, [row, 15], [[p] for p in testPre[i]])

            row += n_subs + 2

            # ✔ train CM
            sheet = excelAddData(sheet, [row, 0], ['train CM:'])
            row += 1
            sheet = excelAddData(sheet, [row, 0], trainCm[i].tolist(), isNpData=False)
            row += len(trainCm[i]) + 2

            # ✔ val CM
            sheet = excelAddData(sheet, [row, 0], ['val CM:'])
            row += 1
            sheet = excelAddData(sheet, [row, 0], valCm[i].tolist(), isNpData=False)
            row += len(valCm[i]) + 2

            # ✔ test CM
            sheet = excelAddData(sheet, [row, 0], ['test CM:'])
            row += 1
            sheet = excelAddData(sheet, [row, 0], testCm[i].tolist(), isNpData=False)
        book.save(savePath)

    write_results_to_excel(savePath=os.path.join(config['outPath'], 'results.xls'),subs=subs,
        trainAcc=trainAcc, valAcc=valAcc,testAcc=testAcc,trainKappa=trainKappa,valKappa=valKappa,
        testKappa=testKappa,trainF1=trainF1,valF1=valF1,testF1=testF1,trainRecall=trainRecall,valRecall=valRecall,
        testRecall=testRecall,trainPre=trainPre, valPre=valPre,testPre=testPre,trainCm=trainCm,
        valCm=valCm,testCm=testCm)

if __name__ == '__main__':

    cv(datasetId=0, network='DBRFNet', nGPU='0',subTorun=None,argument=False)