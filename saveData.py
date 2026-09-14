# -*- coding: utf-8 -*-
# !/usr/bin/env python3

import numpy as np
import mne
from scipy.io import loadmat, savemat
import os
import pickle
import csv
import sys
import pandas as pd
import transforms
from eegDataset import eegDataset
from shutil import copyfile
from contextlib import closing
import urllib.request as request
import shutil
import resampy

from braindecode.datasets.bbci import BBCIDataset
from collections import OrderedDict
from braindecode.datasets import create_from_mne_raw

def parseBci42aFile(dataPath, labelPath, epochWindow=[0, 4], chans=list(range(22))):
    fs=250
    offset = 2
    raw_gdf = mne.io.read_raw_gdf(dataPath, stim_channel="auto")
    raw_gdf.load_data()
    event = mne.events_from_annotations(raw_gdf)
    event_id = event[1]['768']
    eventCode = [event_id]
    gdf_events = mne.events_from_annotations(raw_gdf)[0][:, [0, 2]].tolist()
    eeg = raw_gdf.get_data()

    # drop channels
    if chans is not None:
        eeg = eeg[chans, :]
    # Epoch the data
    events = [event for event in gdf_events if event[1] in eventCode]
    y = np.array([i[1] for i in events])
    epochInterval = np.array(range(epochWindow[0] * fs, epochWindow[1] * fs)) + offset * fs
    x = np.stack([eeg[:, epochInterval + event[0]] for event in events], axis=2)

    # Convert from V to uV
    x = x * 1e6
    x = np.transpose(x, axes=(2, 0, 1))
    print(x.shape)
    # Load the labels
    y = loadmat(labelPath)["classlabel"].squeeze()
    # change the labels from [1-4] to [0-3]
    y = y - 1

    data = {'x': x, 'y': y, 'c': np.array(raw_gdf.info['ch_names'])[chans].tolist(), 's': fs}
    return data

def parseBci42aDataset(datasetPath, savePath,
                       epochWindow=[0, 4], chans=list(range(22)), verbos=False):
    subjects = ['A01T', 'A02T', 'A03T', 'A04T', 'A05T', 'A06T', 'A07T', 'A08T', 'A09T']
    test_subjects = ['A01E', 'A02E', 'A03E', 'A04E', 'A05E', 'A06E', 'A07E', 'A08E', 'A09E']
    subAll = [subjects, test_subjects]
    subL = ['s', 'se']  # s: session 1, se: session 2 (session evaluation)

    print('Extracting the data into mat format: ')
    if not os.path.exists(savePath):
        os.makedirs(savePath)
    print('Processed data be saved in folder : ' + savePath)

    for iSubs, subs in enumerate(subAll):
        for iSub, sub in enumerate(subs):
            if not os.path.exists(os.path.join(datasetPath, sub + '.mat')):
                raise ValueError('The BCI-IV-2a original dataset doesn\'t exist at path: ' +
                                 os.path.join(datasetPath, sub + '.mat') +
                                 ' Please download and copy the extracted dataset at the above path ' +
                                 ' More details about how to download this data can be found in the Instructions.txt file')

            print('Processing subject No.: ' + subL[iSubs] + str(iSub + 1).zfill(3))
            data = parseBci42aFile(os.path.join(datasetPath, sub + '.gdf'),
                                   os.path.join(datasetPath, sub + '.mat'),
                                   epochWindow=epochWindow, chans=chans)
            savemat(os.path.join(savePath, subL[iSubs] + str(iSub + 1).zfill(3) + '.mat'), data)

def parseBci42bFile(dataPath, labelPath, epochWindow=[0, 4], chans=list(range(3))):

    fs = 250
    offset = 3

    # load the gdf file using MNE
    raw_gdf = mne.io.read_raw_gdf(dataPath, stim_channel="auto")
    raw_gdf.load_data()
    event = mne.events_from_annotations(raw_gdf)
    event_id = event[1]['768']
    eventCode = [event_id]
    gdf_events = mne.events_from_annotations(raw_gdf)[0][:, [0, 2]].tolist()
    eeg = raw_gdf.get_data()

    # drop channels
    if chans is not None:
        eeg = eeg[chans, :]

    # Epoch the data
    events = [event for event in gdf_events if event[1] in eventCode]
    y = np.array([i[1] for i in events])
    epochInterval = np.array(range(epochWindow[0] * fs, epochWindow[1] * fs)) + offset * fs
    x = np.stack([eeg[:, epochInterval + event[0]] for event in events], axis=2)

    # Convert from V to uV
    x = x * 1e6

    # Load the labels
    y = loadmat(labelPath)["classlabel"].squeeze()
    # change the labels from [1-4] to [0-3]
    y = y - 1

    data = {'x': x, 'y': y, 'c': np.array(raw_gdf.info['ch_names'])[chans].tolist(), 's': fs}
    return data

def parseBci42bDataset(datasetPath, savePath,
                       epochWindow=[0, 4], chans=list(range(3)), verbos=False):
    # "start event = 2 left 3 right 4"
    s1t = ['B0101T', 'B0102T', 'B0103T']
    s1e = ['B0104E', 'B0105E']
    s2t = ['B0201T', 'B0202T', 'B0203T']
    s2e = ['B0204E', 'B0205E']
    s3t = ['B0301T', 'B0302T', 'B0303T']
    s3e = ['B0304E', 'B0305E']
    s4t = ['B0401T', 'B0402T', 'B0403T']
    s4e = ['B0404E', 'B0405E']
    s5t = ['B0501T', 'B0502T', 'B0503T']
    s5e = ['B0504E', 'B0505E']
    s6t = ['B0601T', 'B0602T', 'B0603T']
    s6e = ['B0604E', 'B0605E']
    s7t = ['B0701T', 'B0702T', 'B0703T']
    s7e = ['B0704E', 'B0705E']
    s8t = ['B0801T', 'B0802T', 'B0803T']
    s8e = ['B0804E', 'B0805E']
    s9t = ['B0901T', 'B0902T', 'B0903T']
    s9e = ['B0904E', 'B0905E']
    subjects = [s1t, s2t, s3t, s4t, s5t, s6t, s7t, s8t, s9t]
    test_subjects = [s1e, s2e, s3e, s4e, s5e, s6e, s7e, s8e, s9e]
    subAll = [subjects, test_subjects]
    subL = ['s', 'se']  # s: session 1, se: session 2 (session evaluation)

    print('Extracting the data into mat format: ')
    if not os.path.exists(savePath):
        os.makedirs(savePath)
    print('Processed data be saved in folder : ' + savePath)

    for iSubs, subs in enumerate(subAll):
        # [subjects, test_subject]
        for iSub, sub in enumerate(subs):
            subData = {}
            # [s1t, s2t, s3t, s4t, s5t, s6t, s7t, s8t, s9t],[s1e, s2e, s3e, s4e, s5e, s6e, s7e, s8e, s9e]
            for iS, su in enumerate(sub):
                # ['B0101T']
                if not os.path.exists(os.path.join(datasetPath, su + '.mat')):
                    raise ValueError('The BCI-IV-2b original dataset doesn\'t exist at path: ' +
                                     os.path.join(datasetPath, su + '.mat') +
                                     ' Please download and copy the extracted dataset at the above path ' +
                                     ' More details about how to download this data can be found in the Instructions.txt file')

                print('Processing subject No.: ' + subL[iSubs] + su[1:5])
                data = parseBci42bFile(os.path.join(datasetPath, su + '.gdf'),
                                       os.path.join(datasetPath, su + '.mat'),
                                       epochWindow=epochWindow, chans=chans)
                if subData:
                    subData['x'] = np.concatenate((subData['x'], data['x']), axis=2)
                    subData['y'] = np.concatenate((subData['y'], data['y']), axis=0)
                else:
                    subData = data
            subData['x'] = np.transpose(subData['x'], axes=(2, 0, 1))
            name = subL[iSubs] + sub[0][2:3].zfill(3)
            savemat(os.path.join(savePath, name + '.mat'), subData)

def parseHGDFile(dataPath, epochWindow=[0, 4], chans=list(range(44))):
    rename_dict = {'EEG FC5': 'FC5', 'EEG FC1': 'FC1', 'EEG FC2': 'FC2', 'EEG FC6': 'FC6', 'EEG C3': 'C3',
                   'EEG C4': 'C4', 'EEG CP5': 'CP5', 'EEG CP1': 'CP1', 'EEG CP2': 'CP2', 'EEG CP6': 'CP6',
                   'EEG FC3': 'FC3', 'EEG FCz': 'FCz', 'EEG FC4': 'FC4', 'EEG C5': 'C5', 'EEG C1': 'C1',
                   'EEG C2': 'C2', 'EEG C6': 'C6', 'EEG CP3': 'CP3', 'EEG CPz': 'CPz', 'EEG CP4': 'CP4',
                   'EEG FFC5h': 'FFC5h', 'EEG FFC3h': 'FFC3h', 'EEG FFC4h': 'FFC4h', 'EEG FFC6h': 'FFC6h',
                   'EEG FCC5h': 'FCC5h', 'EEG FCC3h': 'FCC3h', 'EEG FCC4h': 'FCC4h', 'EEG FCC6h': 'FCC6h',
                   'EEG CCP5h': 'CCP5h', 'EEG CCP3h': 'CCP3h', 'EEG CCP4h': 'CCP4h', 'EEG CCP6h': 'CCP6h',
                   'EEG CPP5h': 'CPP5h', 'EEG CPP3h': 'CPP3h', 'EEG CPP4h': 'CPP4h', 'EEG CPP6h': 'CPP6h',
                   'EEG FFC1h': 'FFC1h', 'EEG FFC2h': 'FFC2h', 'EEG FCC1h': 'FCC1h', 'EEG FCC2h': 'FCC2h',
                   'EEG CCP1h': 'CCP1h', 'EEG CCP2h': 'CCP2h', 'EEG CPP1h': 'CPP1h', 'EEG CPP2h': 'CPP2h'}

    C_sensors = [
        'FC5', 'FC1', 'FC2', 'FC6', 'C3', 'C4', 'CP5',
        'CP1', 'CP2', 'CP6', 'FC3', 'FCz', 'FC4', 'C5', 'C1', 'C2', 'C6',
        'CP3', 'CPz', 'CP4', 'FFC5h', 'FFC3h', 'FFC4h', 'FFC6h', 'FCC5h',
        'FCC3h', 'FCC4h', 'FCC6h', 'CCP5h', 'CCP3h', 'CCP4h', 'CCP6h', 'CPP5h',
        'CPP3h', 'CPP4h', 'CPP6h', 'FFC1h', 'FFC2h', 'FCC1h', 'FCC2h', 'CCP1h',
        'CCP2h', 'CPP1h', 'CPP2h']

    # load the gdf file using MNE
    raw_edf = mne.io.read_raw_edf(dataPath, stim_channel="auto")
    raw_edf.load_data()
    raw_edf.rename_channels(rename_dict)
    raw_edf.pick_channels(ch_names=C_sensors, ordered=True)
    raw_edf.set_eeg_reference(ref_channels='average')
    raw_edf.resample(sfreq=250)
    eeg = raw_edf.get_data()

    eeg = eeg * 1e6
    eventCode = [0, 1, 2, 3]
    mapping = {'left_hand': 0, 'right_hand': 1, 'feet': 2, 'rest': 3}
    gdf_events = mne.events_from_annotations(raw_edf, mapping)[0][:, [0, 2]].tolist()
    events = [event for event in gdf_events if event[1] in eventCode]

    y = np.array([i[1] for i in events])

    fs = 250
    epochInterval = np.array(range(epochWindow[0] * fs, epochWindow[1] * fs))
    # trial: (channels, time, trials)
    x = np.stack([eeg[:, epochInterval + event[0]] for event in events], axis=2)
    # (trials, channels, time)
    x = x.transpose((2, 0, 1))

    clean_trial_mask = np.max(np.abs(x), axis=(1, 2)) < 800

    x = x[clean_trial_mask]
    y = y[clean_trial_mask]
    data = {'x': x, 'y': y, 'c': C_sensors, 's': fs}
    return data

def parseHGDDataset(datasetPath, savePath,
                    epochWindow=[0, 4], chans=list(range(44)), verbos=False):
    subjects = list(range(0, 14))
    subAll = [subjects, subjects]
    subL = ['s', 'se']
    subName = {'s': 'train', 'se': 'test'}

    if not os.path.exists(savePath):
        os.makedirs(savePath)
    print('Processed data be saved in folder : ' + savePath)

    for iSubs, subs in enumerate(subAll):
        for iSub, sub in enumerate(subs):
            print('Processing subject No.: ' + subL[iSubs] + str(sub + 1).zfill(3))
            print(os.path.join(datasetPath, subName[subL[iSubs]], str(sub + 1) + '.edf'))
            data = parseHGDFile(
                os.path.join(datasetPath, subName[subL[iSubs]], str(sub + 1) + '.edf'),
                epochWindow=epochWindow, chans=chans)
            print(os.path.join(savePath, subL[iSubs] + str(sub + 1).zfill(3) + '.mat'))
            savemat(os.path.join(savePath, subL[iSubs] + str(sub + 1).zfill(3) + '.mat'), data)

def matToPython(datasetPath, savePath, isFiltered=False):
    '''
    Convert the mat data to eegdataset and save it!

    Parameters
    ----------
    datasetPath : str
        path to mat dataset
    savePath : str
        Path on where to save the epoched eeg data in a eegdataset format.
    isFiltered : bool
        Indicates if the mat data is in the chan*time*trials*FilterBand format.
        default: False

    Returns
    -------
    None.

    '''
    print('Creating python eegdataset with process data ')
    if not os.path.exists(savePath):
        os.makedirs(savePath)

    # load all the mat files
    data = [];
    for root, dirs, files in os.walk(datasetPath):
        files = sorted(files)
        for f in files:
            parD = {}
            parD['fileName'] = f
            parD['data'] = {}
            d = loadmat(os.path.join(root, f),
                        verify_compressed_data_integrity=False)
            parD['data']['eeg'] = d['x'].astype('float32')

            parD['data']['labels'] = d['y']
            data.append(parD)

    # Start writing the files:
    # save the data in the eegdataloader format.
    # 1 file per sample in a dictionary formate with following fields:
    # id: unique key in 00001 formate
    # data: a 2 dimensional data matrix in chan*time formate
    # label: class of the data
    # Create another separate file to store the epoch info data.
    # This will contain all the intricate data division information.
    # There will be one entry for every data file and will be stored as a 2D array and in csv file.
    # The column names are as follows:
    # id, label -> these should always be present.
    # Optional fields -> subject, session. -> they will be used in data sorting.

    id = 0
    dataLabels = [['id', 'relativeFilePath', 'label', 'subject', 'session']]  # header row

    for i, d in enumerate(data):
        sub = int(d['fileName'][-7:-4])  # subject of the data
        sub = str(sub).zfill(3)

        if d['fileName'][1] == 'e':
            session = 1;
        elif d['fileName'][1] == '-':
            session = int(d['fileName'][2:4])
        else:
            session = 0;

        if len(d['data']['labels']) == 1:
            d['data']['labels'] = np.transpose(d['data']['labels'])

        for j, label in enumerate(d['data']['labels']):
            lab = label[0]
            # get the data
            if id==884:
                end=1
            if isFiltered:
                x = {'id': id, 'data': d['data']['eeg'][j, :, :, :], 'label': lab}
            else:
                x = {'id': id, 'data': d['data']['eeg'][j, :, :], 'label': lab}

            # dump it in the folder
            with open(os.path.join(savePath, str(id).zfill(5) + '.dat'), 'wb') as fp:
                pickle.dump(x, fp)

            # add in data label file
            dataLabels.append([id, str(id).zfill(5) + '.dat', lab, sub, session])

            # increment id
            id += 1
    # Write the dataLabels file as csv
    with open(os.path.join(savePath, "dataLabels.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(dataLabels)

    # write miscellaneous data info as csv file
    dataInfo = [['fs', 250], ['chanName', 'Check Original File']]
    with open(os.path.join(savePath, "dataInfo.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(dataInfo)

def pythonToMultiviewPython(datasetPath, savePath,
                            filterTransform={'filterBank': {'filtBank': [[4, 40]],'fs': 250,'axis': 1,'filtType': 'filtfilt','order': 4}}):
    '''
    Convert the raw EEG data into its multi-view representation using a filter-bank
    specified with filterTransform.

    Parameters
    ----------
    datasetPath : str
        path to mat dataset
    savePath : str
        Path on where to save the epoched eeg data in a eegdataset format.
    filterTransform: dict
        filterTransform is a transform argument used to define the filter-bank.
        Please use the default settings unless you want to experiment with the filters.
        default: {'filterBank':{'filtBank':[[4,8],[8,12],[12,16],[16,20],[20,24],[24,28],[28,32],[32,36],[36,40]],'fs':250}}

    Returns
    -------
    None.
    Creates a new dataset and stores it in a savePath folder.

    '''
    # 此处加入了 filter trans form
    trasnformAndSave(datasetPath, savePath, transform=filterTransform)

def trasnformAndSave(datasetPath, savePath, transform=None):
    '''
    Apply a data transform and save the result as a new eegdataset

    Parameters
    ----------
    atasetPath : str
        path to mat dataset
    savePath : str
        Path on where to save the epoched eeg data in a eegdataset format.
    filterTransform: dict
        A transform to be applied on the data.

    Returns
    -------
    None.

    '''

    if transform is None:
        return -1

    # Data options:
    config = {}
    config['preloadData'] = False  # process One by one
    config['transformArguments'] = transform
    config['inDataPath'] = datasetPath
    config['inLabelPath'] = os.path.join(config['inDataPath'], 'dataLabels.csv')

    if not os.path.exists(savePath):
        os.makedirs(savePath)
    print('Outputs will be saved in folder : ' + savePath)

    # Check and compose transforms
    # FB ???
    if len(config['transformArguments']) > 1:
        transform = transforms.Compose(
            [transforms.__dict__[key](**value) for key, value in config['transformArguments'].items()])
    else:
        transform = transforms.__dict__[list(config['transformArguments'].keys())[0]](
            **config['transformArguments'][list(config['transformArguments'].keys())[0]])

    data = eegDataset(dataPath=config['inDataPath'], dataLabelsPath=config['inLabelPath'],
                      preloadData=config['preloadData'], transform=transform)

    # Write the transform applied data
    dLen = len(data)
    perDone = 0

    for i, d in enumerate(data):
        with open(os.path.join(savePath, data.labels[i][1]), 'wb') as fp:  # 1-> realtive-path
            pickle.dump(d, fp)
        if i / dLen * 100 > perDone:
            print(str(perDone) + '% Completed')
            perDone += 1

    # Copy the labels and config files
    copyfile(config['inLabelPath'], os.path.join(savePath, 'dataLabels.csv'))
    copyfile(os.path.join(config['inDataPath'], "dataInfo.csv"), os.path.join(savePath, "dataInfo.csv"))

    # Store the applied transform in the transform . csv file
    with open(os.path.join(config['inDataPath'], "transform.csv"), 'w') as f:
        for key in config['transformArguments'].keys():
            f.write("%s,%s\n" % (key, config['transformArguments'][key]))

def exponential_moving_standardize(data, factor_new=0.001, init_block_size=None, eps=1e-4):
    data = data.T
    df = pd.DataFrame(data)
    meaned = df.ewm(alpha=factor_new).mean()
    demeaned = df - meaned
    squared = demeaned * demeaned
    square_ewmed = squared.ewm(alpha=factor_new).mean()
    standardized = demeaned / np.maximum(eps, np.sqrt(np.array(square_ewmed)))
    standardized = np.array(standardized)
    if init_block_size is not None:
        i_time_axis = 0
        init_mean = np.mean(
            data[0:init_block_size], axis=i_time_axis, keepdims=True
        )
        init_std = np.std(
            data[0:init_block_size], axis=i_time_axis, keepdims=True
        )
        init_block_standardized = (data[0:init_block_size] - init_mean) / np.maximum(eps, init_std)
        standardized[0:init_block_size] = init_block_standardized
    return standardized.T

def fetchData(dataFolder, datasetId=0):

    '''
    Check if the rawMat, rawPython, and multiviewPython data exists
    if not, then create the above data

    Parameters
    ----------
    dataFolder : str
        The path to the parent dataFolder.
    datasetId : int
        id of the dataset:
            0 : bci42a data (default)
			1 : bci42b data

    Returns
    -------
    None.

    '''
    print('fetch ssettins: ', dataFolder, datasetId)
    oDataFolder = 'originalData'
    rawMatFolder = 'rawMat'
    rawPythonFolder = 'rawPython'
    multiviewPythonFolder = 'multiviewPython'

    # check that all original data exists
    if not os.path.exists(os.path.join(dataFolder, oDataFolder)):
        if datasetId == 0:
            raise ValueError('The BCI-IV-2a original dataset doesn\'t exist at path: ' +
                             os.path.join(dataFolder, oDataFolder) +
                             ' Please download and copy the extracted dataset at the above path ' +
                             ' More details about how to download this data can be found in the instructions.txt file')
        elif datasetId == 1:
            raise ValueError('The BCI-IV-2b original dataset doesn\'t exist at path: ' +
                             os.path.join(dataFolder, oDataFolder) +
                             ' Please download and copy the extracted dataset at the above path ' +
                             ' More details about how to download this data can be found in the instructions.txt file')
        elif datasetId == 2:
            raise ValueError('The HighGamma original dataset doesn\'t exist at path: ' +
                             os.path.join(dataFolder, oDataFolder) +
                             ' Please download and copy the extracted dataset at the above path ' +
                             ' More details about how to download this data can be found in the instructions.txt file')
        else :
            raise ValueError('datasetId input error!')

    # Check if the raw mat data exists:
    if not os.path.exists(os.path.join(dataFolder, rawMatFolder)):
        print('Appears that the raw data exists but its not parsed yet. Starting the data parsing ')
        if datasetId == 0:
            parseBci42aDataset(os.path.join(dataFolder, oDataFolder), os.path.join(dataFolder, rawMatFolder))
        elif datasetId == 1:
            parseBci42bDataset(os.path.join(dataFolder, oDataFolder), os.path.join(dataFolder, rawMatFolder))
        elif datasetId == 2:
            parseHGDDataset(os.path.join(dataFolder, oDataFolder), os.path.join(dataFolder, rawMatFolder))

    # Check if the processed python data exists:
    if not os.path.exists(os.path.join(dataFolder, rawPythonFolder, 'dataLabels.csv')):
        print('Appears that the parsed mat data exists but its not converted to eegdataset yet. Starting this processing')
        matToPython(os.path.join(dataFolder, rawMatFolder), os.path.join(dataFolder, rawPythonFolder))

    # Check if the multi-view python data exists:
    if not os.path.exists(os.path.join(dataFolder, multiviewPythonFolder, 'dataLabels.csv')):
        print(
            'Appears that the raw eegdataset data exists but its not converted to multi-view eegdataset yet. Starting this processing')
        pythonToMultiviewPython(os.path.join(dataFolder, rawPythonFolder), os.path.join(dataFolder, multiviewPythonFolder))

    print('All the data you need is present! ')
    return 1