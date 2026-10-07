#!/bin/bash

sbatch --partition=gpu --nodes=1 --gres=gpu:v100:8 --cpus-per-task=11 --mem=100g --time=7-00:00:00 --mail-type=BEGIN,FAIL,END jobscript

