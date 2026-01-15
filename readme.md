# ADD-DA: Data Assimilation for Tactical Weather Forecasting

ADD-DA contains models for deep learned data assimilation of weather data.

This repo is built on [NVIDIA PhysicsNeMo](https://developer.nvidia.com/physicsnemo) and ECMWF's [anemoi](https://github.com/ecmwf/anemoi-core) package an the NOAA [anemoi-house](https://github.com/NOAA-PSL/anemoi-house) training wrapper. Please see their documentation for full setup instructions and complete feature descriptions.

This repo extends these packages by creating an <u>add</u>ative <u>d</u>ata <u>a</u>ssimilation model, or add-da, for global weather prediction.  The DA model is built on a PhysicsNeMo UNet architecture, the prognostic atmospheric model is the anemoi graphcast implementation, and the diagnostic observation operator is a fully-connected MLP.  The dataloaders are modeled after the ERA5DataPipe in PhysicsNeMo. 

## installing add_da using pip
Setup a python environment and `pip install -r requirements.txt`

With the environment active run `pip install -e .` from this directory.

This install method will allow you to edit the code in ./add_da withouth reinstalling the package.

## Container installation
Use the add-da [lancher](./scripts/forward_model/launcher.sh) for container installation.  See the [README.md](./scripts/forward_model/README.md) for instructions on usage.

## project structure
The add-da system includes three modules: an addative data assimilation module, a prognostic forecast model, and an obsevation model. The source code for add-da classes including model architectures and pytorch dataset implementations are located in the `add-da` directory. The `data` directory contains scripts for downloading the data required to train each of these models.  The `scripts` directory contains examples for training each of the models, results generation and examples of how to work with the data.  Each of these directories contains readme files that provide additional instructions on how to use the features in each of these directories. 
