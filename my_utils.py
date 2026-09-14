#!/usr/bin/env python
# coding: utf-8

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


# %% Some functions that should be defined here
def setRandom(seed):
    '''
    Set all the random initializations with a given seed

    '''
    # Set np
    np.random.seed(seed)

    # Set torch
    torch.manual_seed(seed)

    # Set cudnn
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def excelAddData(worksheet, startCell, data, isNpData=False):
    '''
        Write the given max 2D data to a given given worksheet starting from the start-cell.
        List will be treated as a row.
        List of list will be treated in a matrix formate with inner list constituting a row.
        will return the modified worksheet which needs to be written to a file
        isNpData flag indicate whether the incoming data in the list is of np data-type
    '''
    #  Check the input type.
    if type(data) is not list:
        data = [[data]]
    elif type(data[0]) is not list:
        data = [data]
    else:
        data = data

    # write the data. starting from the given start cell.
    rowStart = startCell[0]
    colStart = startCell[1]

    for i, row in enumerate(data):
        for j, col in enumerate(row):
            if isNpData:
                worksheet.write(rowStart + i, colStart + j, col.item())
            else:
                worksheet.write(rowStart + i, colStart + j, col)

    return worksheet


def dictToCsv(filePath, dictToWrite):
    """
    Write a dictionary to a given csv file
    """
    with open(filePath, 'w') as csv_file:
        writer = csv.writer(csv_file)
        for key, value in dictToWrite.items():
            writer.writerow([key, value])


def splitKfold(idx1, k, doShuffle=True):
    '''
    Split the index from given list in k random parts.
    Returns list with k sublists.
    '''
    idx = copy.deepcopy(idx1)
    lenFold = math.ceil(len(idx) / k)
    if doShuffle:
        np.random.shuffle(idx)
    return [idx[i * lenFold:i * lenFold + lenFold] for i in range(k)]


def loadSplitFold(idx, path, subNo):
    '''
    Load the CV fold details saved in json formate.
    Returns list with k sublists corresponding to the k fold splitting.
    subNo is the number of the subject to load from. starts from 0
    '''
    import json
    with open(path) as json_file:
        data = json.load(json_file)
    data = data[subNo]
    # sort the values in sublists
    folds = []
    for i in list(set(data)):
        folds.append([idx[j] for (j, val) in enumerate(data) if val == i])

    return folds


def generateBalancedFolds(idx, label, kFold=5):
    '''
    Generate a class aware splitting of the data index in given number of folds.
    Returns list with k sublists corresponding to the k fold splitting.
    '''
    from sklearn.model_selection import StratifiedKFold
    folds = []
    skf = StratifiedKFold(n_splits=kFold)
    for train, test in skf.split(idx, label):
        folds.append([idx[i] for i in list(test)])
    return folds

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
