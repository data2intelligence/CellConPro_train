#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import numpy as np
import torch
import csv
from torch.utils.data import TensorDataset, Dataset, DataLoader
import os, sys, gc
import multiprocessing as mp
import time
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score
from torchvision import models
import torch.nn as nn
import torch.nn.functional as F


batchsizelist = [16,32,64]
maxepochslist = [50,75,100]
patiencelist = [20,30,60]
lrlist = [0.00001,0.00005,0.0001,0.0005]
wdlist = [0.00001,0.00005,0.0001,0.0005,0.001]
momentumlist = [0.8,0.9]
fcsizelist = [512,256,128,64,32]
dropoutplist = [0.25,0.3,0.4,0.5]

timeoutseconds = 4*24*3600



class IndexedDataset(Dataset):
    def __init__(self, data, labels, indices):
        self.data = data
        self.labels = labels
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        return self.data[i], self.labels[i].unsqueeze(0)



class CellConPro(nn.Module):
    def __init__(self,fc1size=128, fc2size=64, fc1p=0.25, fc2p=0.25):
        super(CellConPro, self).__init__()
        vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        vit.heads = nn.Identity()
        self.encoder = vit
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            dummy_output = self.encoder(dummy_input)
        self.fc1_inputsize = dummy_output.shape[1] 
        self.fc1 = nn.Linear(self.fc1_inputsize, fc1size)
        self.fc2 = nn.Linear(fc1size, fc2size)
        self.fc1dropout = nn.Dropout(p=fc1p)
        self.fc2dropout = nn.Dropout(p=fc2p)
        self.fc3 = nn.Linear(fc2size, 1)
        
    def forward(self, x):
        x = self.encoder(x)
        x = F.relu((self.fc1(x)))
        x = self.fc1dropout(x)
        x = F.relu((self.fc2(x)))
        x = self.fc2dropout(x)
        x = self.fc3(x)
        return x



def runhp(index,rnseed2,numaug,batchsize,maxepochs,patience,lr,wd,momentum,fc1size,fc2size,fc1p,fc2p,trainstrat,traindata,trainY,gpu_queue,result_queue):
    print("Start hyperparameter tuning run: " + str(index+1),flush=True)
    gpu_id = None
    history_file = None
    try:
        device = "cpu"
        torch.set_num_threads(1)
        if torch.cuda.is_available():
            gpu_id = gpu_queue.get()
            torch.cuda.set_device(gpu_id)
            device = f"cuda:{gpu_id}"
        print("Device set hyperparameter tuning run: " + str(index+1),flush=True)
        history_file = open(f"CellConPro_hp_run_{index + 1:02d}.csv","w",newline="")
        history_writer = csv.DictWriter(history_file,fieldnames=["run","fold","epoch","train_loss","val_loss","val_auroc"])
        history_writer.writeheader()
        history_file.flush()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rnseed2)
        aurocfold = []
        numepochsfold = []
        for fold, (trainidx, validx) in enumerate(skf.split(trainstrat, trainstrat),start=1):
            trainaugidx = torch.cat([torch.arange(i * numaug, (i + 1) * numaug) for i in trainidx])
            valaugidx = torch.cat([torch.arange(i * numaug, (i + 1) * numaug) for i in validx])
            trainds = IndexedDataset(traindata, trainY, trainaugidx)
            valds = IndexedDataset(traindata, trainY, valaugidx)
            traindl = DataLoader(trainds, batch_size=batchsize, shuffle=True, pin_memory=True, num_workers=0)
            valdl = DataLoader(valds, batch_size=batchsize, shuffle=False, pin_memory=True, num_workers=0)
            model = CellConPro(fc1size=fc1size,fc2size=fc2size,fc1p=fc1p,fc2p=fc2p)
            model.to(device)
            loss_function = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.SGD(model.parameters(),lr=lr,momentum=momentum,weight_decay=wd)
            counter = 0
            foldnumepochsmax = 0
            foldaurocmax = -1
            for epoch in range(maxepochs):
                model.train()
                trainloss = 0.0
                for batchdata,batchtarget in traindl:
                    batchdata, batchtarget = batchdata.to(device, non_blocking=True), batchtarget.to(device, non_blocking=True)
                    optimizer.zero_grad()
                    outdata = model(batchdata)
                    if torch.isnan(outdata).any():
                        raise Exception("NaN encountered")
                    loss = loss_function(outdata, batchtarget)
                    loss.backward()
                    optimizer.step()
                    trainloss += loss.item() * batchdata.size(0)
                trainloss /= len(trainds)
                model.eval()
                valloss = 0.0
                valpreds = []
                valtargets = []
                with torch.no_grad():
                    for batchdata, batchtarget in valdl:
                        batchdata, batchtarget = batchdata.to(device, non_blocking=True), batchtarget.to(device=device, non_blocking=True)
                        outdata = model(batchdata)
                        if torch.isnan(outdata).any():
                            raise Exception("NaN encountered")
                        loss = loss_function(outdata,batchtarget)
                        valloss += loss.item() * batchdata.size(0)
                        valpreds.append(outdata.cpu())
                        valtargets.append(batchtarget.cpu())
                valloss /= len(valds)
                valpreds = torch.cat(valpreds).numpy().ravel()
                valtargets = torch.cat(valtargets).numpy().ravel()
                valauroc = roc_auc_score(valtargets, valpreds)
                history_writer.writerow({"run": index + 1,"fold": fold,"epoch": epoch + 1,"train_loss": trainloss,"val_loss": valloss,"val_auroc": valauroc})
                history_file.flush()
                if valauroc > foldaurocmax:
                    foldaurocmax = valauroc
                    foldnumepochsmax = epoch + 1
                    counter = 0
                else:
                    counter += 1
                    if counter > patience:
                        break        
            aurocfold.append(foldaurocmax)
            numepochsfold.append(foldnumepochsmax)
            del model, optimizer, trainds, valds, traindl, valdl
            gc.collect()
            if gpu_id is not None:
                with torch.cuda.device(gpu_id):
                    torch.cuda.empty_cache()
        medianauroc = np.median(aurocfold)
        medianidx = np.argmin(np.abs(np.array(aurocfold) - medianauroc))
        mediannumepochs = numepochsfold[medianidx]
        result_queue.put((index,mediannumepochs,medianauroc))
        print("End hyperparameter tuning run: " + str(index+1),flush=True)
    except Exception as e:
        print(e,flush=True)
    finally:
        if history_file is not None:
            history_file.close()
        gc.collect()
        if gpu_id is not None:
            with torch.cuda.device(gpu_id):
                torch.cuda.empty_cache()
            gpu_queue.put(gpu_id)
        
        
        
def tuneModel(alldata,allsamples,tunehpnum,rnseed1,rnseed2,rnseed3):
    ctx = mp.get_context("spawn")
    gpu_queue = ctx.Queue()
    for i in range(torch.cuda.device_count()):
        gpu_queue.put(i)
    result_queue = ctx.Queue()
    numaug = int(alldata.shape[0]/len(allsamples))
    allY = torch.tensor([label for (_, label, src, sub) in allsamples for _ in range(numaug)],dtype=torch.float32)
    stratlabels = [f"P_{src}" if label == 1 else (f"N_{src}_{sub}" if sub is not None else f"N_{src}") for (_, label, src, sub) in allsamples]
    trainidx, testidx = train_test_split(list(range(len(allsamples))),test_size=0.2,stratify=stratlabels,random_state=rnseed1)
    trainaugidx = torch.cat([torch.arange(i * numaug, (i + 1) * numaug) for i in trainidx])
    testaugidx = torch.cat([torch.arange(i * numaug, (i + 1) * numaug) for i in testidx])
    traindata = alldata[trainaugidx]
    trainY = allY[trainaugidx]
    testdata = alldata[testaugidx]
    testY = allY[testaugidx]
    trainstrat = [stratlabels[i] for i in trainidx]
    traindata.share_memory_()
    trainY.share_memory_()
    np.random.seed(rnseed3)
    batchsizehp = np.random.choice(batchsizelist,tunehpnum).tolist()
    maxepochshp = np.random.choice(maxepochslist, tunehpnum).tolist()
    patiencehp = np.random.choice(patiencelist, tunehpnum).tolist()
    lrhp = np.random.choice(lrlist, tunehpnum).tolist()
    wdhp = np.random.choice(wdlist, tunehpnum).tolist()
    momentumhp = np.random.choice(momentumlist, tunehpnum).tolist()
    fc1sizehp = np.random.choice(fcsizelist,tunehpnum).tolist()
    fc2sizehp = np.random.choice(fcsizelist,tunehpnum).tolist()
    fc1php = np.random.choice(dropoutplist, tunehpnum).tolist()
    fc2php = np.random.choice(dropoutplist, tunehpnum).tolist()
    processes = []
    for index in range(tunehpnum):
        p = ctx.Process(target=runhp,args=(index,rnseed2,numaug,batchsizehp[index],maxepochshp[index],patiencehp[index],lrhp[index],wdhp[index],momentumhp[index],fc1sizehp[index],fc2sizehp[index],fc1php[index],fc2php[index],trainstrat,traindata,trainY,gpu_queue,result_queue))
        p.start()
        processes.append(p)
    deadline = time.time() + timeoutseconds
    for p in processes:
        remaining = deadline - time.time()
        if remaining > 0:
            p.join(timeout=remaining)
        if p.is_alive():
            print("Killed process:", p.pid, flush=True)
            p.kill()
    results = []
    for _ in range(tunehpnum):
        try:
            results.append(result_queue.get(timeout=10))
        except:
            break
    indexmax, numepochsmax, aurocmax = max(results, key=lambda x: x[2])
    batchsizemax = batchsizehp[indexmax]
    patiencemax = patiencehp[indexmax]
    lrmax = lrhp[indexmax]
    wdmax = wdhp[indexmax]
    momentummax = momentumhp[indexmax]
    fc1sizemax = fc1sizehp[indexmax]
    fc2sizemax = fc2sizehp[indexmax]
    fc1pmax = fc1php[indexmax]
    fc2pmax = fc2php[indexmax]
    return aurocmax, numepochsmax, batchsizemax, patiencemax, lrmax, wdmax, momentummax, fc1sizemax, fc2sizemax, fc1pmax, fc2pmax



def trainModel(alldata,allsamples,rnseed1,numepochsmax,batchsizemax,patiencemax,lrmax,wdmax,momentummax,fc1sizemax,fc2sizemax,fc1pmax,fc2pmax):
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
    history_file = open("CellConPro_final_run.csv","w",newline="")
    history_writer = csv.DictWriter(history_file,fieldnames=["epoch","train_loss","test_loss"])
    history_writer.writeheader()
    history_file.flush()
    numaug = int(alldata.shape[0]/len(allsamples))
    allY = torch.tensor([label for (_, label, src, sub) in allsamples for _ in range(numaug)],dtype=torch.float32)
    stratlabels = [f"P_{src}" if label == 1 else (f"N_{src}_{sub}" if sub is not None else f"N_{src}") for (_, label, src, sub) in allsamples]
    trainidx, testidx = train_test_split(list(range(len(allsamples))),test_size=0.2,stratify=stratlabels,random_state=rnseed1)
    trainaugidx = torch.cat([torch.arange(i * numaug, (i + 1) * numaug) for i in trainidx])
    testaugidx = torch.cat([torch.arange(i * numaug, (i + 1) * numaug) for i in testidx])
    traindata = alldata[trainaugidx]
    trainY = allY[trainaugidx]
    testdata = alldata[testaugidx]
    testY = allY[testaugidx]
    traindl = DataLoader(TensorDataset(traindata,trainY.unsqueeze(1)), batch_size=batchsizemax, shuffle=True, pin_memory=True, num_workers=0)
    testdl = DataLoader(TensorDataset(testdata,testY.unsqueeze(1)), batch_size=batchsizemax, shuffle=False, pin_memory=True, num_workers=0)
    model = CellConPro(fc1size=fc1sizemax,fc2size=fc2sizemax,fc1p=fc1pmax,fc2p=fc2pmax)
    model.to(device)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(),lr=lrmax,momentum=momentummax,weight_decay=wdmax)    
    model.eval()
    trainloss = 0.0
    with torch.no_grad():
        for batchdata, batchtarget in traindl:
            batchdata, batchtarget = batchdata.to(device=device, non_blocking=True), batchtarget.to(device=device, non_blocking=True)
            outdata = model(batchdata)
            loss = loss_function(outdata, batchtarget)
            trainloss += loss.item() * batchdata.size(0)
    trainloss /= (trainY.shape[0])
    testloss = 0.0
    with torch.no_grad():
        for batchdata, batchtarget in testdl:
            batchdata, batchtarget = batchdata.to(device=device, non_blocking=True), batchtarget.to(device=device, non_blocking=True)
            outdata = model(batchdata)
            loss = loss_function(outdata, batchtarget)
            testloss += loss.item() * batchdata.size(0)
    testloss /= testY.shape[0]
    history_writer.writerow({"epoch": 0, "train_loss": trainloss, "test_loss": testloss})
    history_file.flush()
    for epoch in range(numepochsmax):
        model.train()
        trainloss = 0.0
        for batchdata,batchtarget in traindl:
            batchdata, batchtarget = batchdata.to(device=device, non_blocking=True), batchtarget.to(device=device, non_blocking=True)
            optimizer.zero_grad()
            outdata = model(batchdata)
            loss = loss_function(outdata, batchtarget)
            loss.backward()
            optimizer.step()
            trainloss += loss.item() * batchdata.size(0)
        trainloss /= (trainY.shape[0])
        model.eval()
        testloss = 0.0
        with torch.no_grad():
            for batchdata, batchtarget in testdl:
                batchdata, batchtarget = batchdata.to(device=device, non_blocking=True), batchtarget.to(device=device, non_blocking=True)
                outdata = model(batchdata)
                loss = loss_function(outdata, batchtarget)
                testloss += loss.item() * batchdata.size(0)
        testloss /= testY.shape[0]
        history_writer.writerow({"epoch": epoch + 1, "train_loss": trainloss, "test_loss": testloss})
        history_file.flush()
    history_file.close()
    variables = {'fc1size': fc1sizemax,'fc2size': fc2sizemax,'fc1p': fc1pmax,'fc2p': fc2pmax}
    model.to("cpu")
    checkpoint = {"state_dict": model.state_dict(),"variables": variables}
    torch.save(checkpoint,"CellConPro.pth")
