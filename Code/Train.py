#!/usr/bin/env python3
# -*- coding: utf-8 -*-


rnseed1 = 15
rnseed2 = 101
rnseed3 = 450
tunehpnum = 10

batchsize = 128



import pickle
from Model import *

def main():
    device = "cpu"
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        torch.cuda.set_device(0)
    mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1,3,1,1)
    std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1,3,1,1)
    allsamples = []
    alldata = []
    with open("../Data/ST50Positive.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),1,"ST50",None))
    with open("../Data/ST50Negative1.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),0,"ST50",1))
    with open("../Data/ST50Negative2.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),0,"ST50",2))
    with open("../Data/ST50Negative3.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),0,"ST50",3))
    with open("../Data/ST50Negative4.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),0,"ST50",4))
    with open("../Data/ST50Negative5.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),0,"ST50",5))
    with open("../Data/ST50data.pkl", 'rb') as f:
        [st50data] = pickle.load(f)
    st50data = torch.from_numpy(st50data)
    st50data = st50data.to(device)
    with torch.no_grad():
        for i in range(0, st50data.size(0), batchsize):
            batchdata = st50data[i:i+batchsize]
            batchdata = F.interpolate(batchdata, size=(224, 224), mode='bilinear')
            batchdata = (batchdata - mean) / std
            alldata.append(batchdata.cpu())
    del st50data, batchdata
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with open("../Data/MmIFPositive.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),1,"AOAH",None))
    with open("../Data/MmIFNegative.txt", 'r') as f:
        for line in f:
            allsamples.append((line.rstrip(),0,"AOAH",None))
    with open("../Data/MmIFdata.pkl", 'rb') as f:
        [mmifdata] = pickle.load(f)
    mmifdata = torch.from_numpy(mmifdata)
    mmifdata = mmifdata.to(device)
    with torch.no_grad():
        for i in range(0, mmifdata.size(0), batchsize):
            batchdata = mmifdata[i:i+batchsize]
            batchdata = F.interpolate(batchdata, size=(224, 224), mode='bilinear')
            batchdata = (batchdata - mean) / std
            alldata.append(batchdata.cpu())
    del mmifdata, batchdata
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    alldata = torch.cat(alldata, dim=0)
    aurocmax, numepochsmax, batchsizemax, patiencemax, lrmax, wdmax, momentummax, fc1sizemax, fc2sizemax, fc1pmax, fc2pmax = tuneModel(alldata,allsamples,tunehpnum,rnseed1,rnseed2,rnseed3)
    print("Maximum AUROC: " + str(aurocmax))
    print("Number of epochs: " + str(numepochsmax))
    print("Batch size: " + str(batchsizemax))
    print("Learning rate: " + str(lrmax))
    print("Weight decay: " + str(wdmax))
    print("Momentum: " + str(momentummax))
    print("FC 1 size: " + str(fc1sizemax))
    print("FC 2 size: " + str(fc2sizemax))
    print("FC 1 p: " + str(fc1pmax))
    print("FC 2 p: " + str(fc2pmax))
    trainModel(alldata,allsamples,rnseed1,numepochsmax,batchsizemax,patiencemax,lrmax,wdmax,momentummax,fc1sizemax,fc2sizemax,fc1pmax,fc2pmax)
    


if __name__ == "__main__":
    main()





    
