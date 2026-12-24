import numpy as np
import torch
from torch.utils.data import Dataset
import pickle
from pathlib import Path


IMAGE_SHAPES = {2: (120, 120), 3: (128, 64)}
DATA_ROOT = Path(__file__).resolve().parents[1] / "Data"


def load_fracture_split(example, split, data_dir=None):
    directory = Path(data_dir) if data_dir is not None else DATA_ROOT / f"data_example{example}"
    if example == 2:
        with (directory / f"example2_fracture_{split}.p").open("rb") as stream:
            return pickle.load(stream)
    if example == 3:
        with np.load(directory / f"Example3_{split}.npz", allow_pickle=False) as archive:
            damage, rate, geometry, params, time = (archive[key] for key in ("x", "dx", "g", "mu", "t"))
        return {
            "param": params,
            "data": [
                {"x": x, "dx": dx, "g": g, "t": time}
                for x, dx, g in zip(damage, rate, geometry, strict=True)
            ],
        }
    raise ValueError(f"Unsupported fracture example: {example!r}")


class GroundTruthDataset(Dataset):
    def __init__(self, sys_name, device, dtype, *, example=2, data_dir=None):
        if sys_name != "Fracture":
            raise ValueError(f"Only Fracture is supported by this loader, got {sys_name!r}.")

        #-------Training data-----#
        self.image_shape = IMAGE_SHAPES[example]
        self.py_data = load_fracture_split(example, "training", data_dir)
 
        self.dt = (self.py_data['data'][0]['t'][1] - self.py_data['data'][0]['t'][0]).item()
        self.dx = 1
 
        if dtype == 'double':
            self.z1 = torch.from_numpy(self.py_data['data'][0]['x']).double()
            self.dz = torch.from_numpy(self.py_data['data'][0]['dx']).double()
            self.mu = torch.from_numpy(np.array(self.py_data['param'])).double()
            self.g1 = torch.from_numpy(self.py_data['data'][0]['g']).double()
        elif dtype == 'float':
            self.z1 = torch.from_numpy(self.py_data['data'][0]['x']).float()
            self.dz = torch.from_numpy(self.py_data['data'][0]['dx']).float()
            self.mu = torch.from_numpy(np.array(self.py_data['param'])).float()
            self.g1 = torch.from_numpy(self.py_data['data'][0]['g']).float()
        
        self.dim_t = self.z1.shape[0]
        self.dim_z = self.z1.shape[1]
        self.dim_g = self.g1.shape[1]
        self.len = self.dim_t - 1
        self.dim_mu = self.mu.shape[1]
        
        if device == 'gpu':
            self.dz = self.dz.to(torch.device("cuda"))
            self.mu = self.mu.to(torch.device("cuda"))
            self.g1 = self.g1.to(torch.device("cuda"))
  
        #-----Validation Data---
        self.py_dataV = load_fracture_split(example, "validation", data_dir)

        self.dtV = (self.py_dataV['data'][0]['t'][1] - self.py_dataV['data'][0]['t'][0]).item()
        self.dxV = 1
 
        if dtype == 'double':
            self.z1V = torch.from_numpy(self.py_dataV['data'][0]['x']).double()
            self.dzV = torch.from_numpy(self.py_dataV['data'][0]['dx']).double()
            self.muV = torch.from_numpy(np.array(self.py_dataV['param'])).double()
            self.g1V = torch.from_numpy(self.py_dataV['data'][0]['g']).double()
        elif dtype == 'float':
            self.z1V = torch.from_numpy(self.py_dataV['data'][0]['x']).float()
            self.dzV = torch.from_numpy(self.py_dataV['data'][0]['dx']).float()
            self.muV = torch.from_numpy(np.array(self.py_dataV['param'])).float()
            self.g1V = torch.from_numpy(self.py_dataV['data'][0]['g']).float()
        
        self.dim_tV = self.z1V.shape[0]
        self.dim_zV = self.z1V.shape[1]
        self.dim_gV = self.g1V.shape[1]
        self.lenV = self.dim_tV - 1
        self.dim_muV = self.muV.shape[1]
        
        if device == 'gpu':
            self.dzV = self.dzV.to(torch.device("cuda"))
            self.muV = self.muV.to(torch.device("cuda"))
            self.g1V = self.g1V.to(torch.device("cuda"))
                
    def __getitem__(self, snapshot):
        z = self.z[snapshot, :]
        return z

    def __len__(self):
        return self.len

# def load_dataset(sys_name,dset_dir,device,dtype):
#     # Create Dataset instance
#     dataset = GroundTruthDataset(sys_name,device,dtype)

#     return dataset
