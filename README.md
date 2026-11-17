# CellConPro: heterotypic cell-cell contact detection from proteomic imaging

CellConPro is a deep learning framework that detects contacts between two cells expressing distinct proteins in multiplexed proteomic images. Users can use this code to train the CellConPro model.

## Dependencies

- Python version \>= 3.9.
- Python packages: pytorch, torchvision, numpy, scikit-learn, csv, multiprocessing, time, pickle, gc.

## Tutorial:

Please download the training data from this <a href="https://doi.org/10.5281/zenodo.23986869"
target="_blank">Link</a> and place the Data folder at the same level as Code folder. Run Python script Train.py (either directly or submit a batch job using run.sh) to obtain the trained model as output CellConPro.pth. Other output include one CSV file for each hyperparameter tuning run, containing the train loss, validation loss and auroc values at each epoch for 5-fold cross-validation, and one final csv file containing the train loss and test loss values at each epoch for the optimal hyperparameter set. 

## Contact

For questions, bug reports, or feature requests, please submit an
[issue](https://github.com/data2intelligence/CellConPro_train/issues). To keep the
issue tracker focused and constructive, advertising or promotional
content is not permitted.