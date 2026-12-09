# CellConPro: heterotypic cell-cell contact detection from proteomic imaging

CellConPro is a deep learning framework that detects contacts between two cells expressing distinct proteins in multiplexed proteomic images. Users can use this code to train the CellConPro model.

## Dependencies

- Python version \>= 3.9.
- Python packages: torch, torchvision, numpy, scikit-learn.

## Tutorial:

Please download the training data from this <a href="https://zenodo.org/records/23986869?preview=1&token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjZkYmU4OTc0LWQwOWMtNGRjMi05ODNhLTVjMTI5OWM2ZDQxNiIsImRhdGEiOnt9LCJyYW5kb20iOiIwZTY4NmRiNWVjMjE0OWY4NjgzMzk2ZTAxOTRhYjdhZCJ9.aBRZCGNINiV6VtjZra1qgV6GtAEe0EjN8PN_qDqcN2OyzS7hFjxawUvce3KDja2HckK8DMpynYaBaazsSMCv8g"
target="_blank">Link</a> and place the Data folder at the same level as Code folder. 

First, open a terminal on your machine and navigate to the Code folder:

```bash
cd /path/to/CellConPro_train/Code
``` 

To train the CellConPro model: 

```bash
python3 Train.py
``` 

To train the CellConPro model on a cluster by submitting a Slurm job, after adjusting resource requests in run.sh and the Python module in jobscript to match your cluster's configuration:

```bash
bash run.sh
``` 

The output is the trained model CellConPro.pth. Other output include one CSV file for each hyperparameter tuning run, containing the train loss, validation loss and auroc values at each epoch for 5-fold cross-validation, and one final csv file containing the train loss and the held-out test loss values at each epoch for the optimal hyperparameter set. 

## Contact

For questions, bug reports, or feature requests, please submit an
[issue](https://github.com/data2intelligence/CellConPro_train/issues). To keep the
issue tracker focused and constructive, advertising or promotional
content is not permitted.