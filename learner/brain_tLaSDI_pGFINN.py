import json
import os
import time
from pathlib import Path
 

from .nn import LossNN
from .utils import timing, cross_entropy_loss
from sklearn.linear_model import LinearRegression
from tqdm import tqdm

from copy import deepcopy

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np

 
from model.model_AE_CG_AE_EX2 import AutoEncoder, AutoEncoderConfig, DEFAULT_AE_CONFIG, freeze_geometry_and_film
from model.model_AE_CG_AE_EX3 import AutoEncoder as Example3AutoEncoder
from utilities import GroundTruthDataset
import matplotlib.pyplot as plt

class Brain_tLaSDI_pGFINN:
    '''Runner based on torch.
    '''
    brain = None

    @classmethod
    def Init(cls, latent_dim,  net, sys_name, output_dir, save_plots, criterion, optimizer, lr,
             epochs, AE_name, dset_dir, output_dir_AE, save_plots_AE,layer_vec_AE,
             activation_AE, num_sensor,lr_AE,lambda_r_AE, lambda_geom, lambda_jac_AE,lambda_dx,lambda_dz,miles_lr = [10000],gamma_lr = 1e-1, path=None, load_path = None, batch_size=None,
             weight_decay=0,weight_decay_AE=0,dropout_AE=0,update_epochs=1000, print_every=1000, save=False, load=False, callback=None, dtype='float',
             device='cpu',tol = 1e-3, tol2 = 2, adaptive = 'reg_max',n_train_max = 30,subset_size_max=80,trunc_period =1,
             rank=0, world_size=1, *, ae_config: AutoEncoderConfig = DEFAULT_AE_CONFIG,
             train_geometry=False, train_film=False, example=2,
             channels_damage=(16, 32, 64, 128), channels_geom=(8, 16, 32, 64)):
        cls.brain = cls( latent_dim, net, sys_name, output_dir, save_plots, criterion,
                         optimizer, lr, weight_decay,weight_decay_AE, dropout_AE,epochs, AE_name,dset_dir,output_dir_AE,save_plots_AE,layer_vec_AE,
                         activation_AE, num_sensor,lr_AE,lambda_r_AE,lambda_geom,lambda_jac_AE,lambda_dx,lambda_dz,miles_lr,gamma_lr, path,load_path, batch_size,
                         update_epochs, print_every, save, load, callback, dtype, device, tol, tol2,adaptive,n_train_max,subset_size_max,trunc_period,rank,world_size,
                         ae_config=ae_config, train_geometry=train_geometry, train_film=train_film,
                         example=example, channels_damage=channels_damage, channels_geom=channels_geom)

    @classmethod
    def Run(cls):
        cls.brain.run()

    @classmethod
    def Restore(cls):
        cls.brain.restore()

    @classmethod
    def Output(cls, best_model=True, loss_history=True, info=None, **kwargs):
        cls.brain.output( best_model, loss_history, info, **kwargs)

    @classmethod
    def Loss_history(cls):
        return cls.brain.loss_history

    @classmethod
    def Encounter_nan(cls):
        return cls.brain.encounter_nan

    @classmethod
    def Best_model(cls):
        return cls.brain.best_model

    def __init__(self,latent_dim,  net,sys_name, output_dir,save_plots, criterion, optimizer, lr, weight_decay,weight_decay_AE,dropout_AE, epochs, AE_name,dset_dir,output_dir_AE,save_plots_AE,layer_vec_AE,
             activation_AE, num_sensor, lr_AE,lambda_r_AE,  lambda_geom,lambda_jac_AE,lambda_dx,lambda_dz,miles_lr,gamma_lr, path, load_path, batch_size,
                 update_epochs, print_every, save, load, callback, dtype, device, tol, tol2, adaptive,n_train_max,subset_size_max,trunc_period, rank, world_size,
                 *, ae_config: AutoEncoderConfig = DEFAULT_AE_CONFIG, train_geometry=False, train_film=False,
                 example=2, channels_damage=(16, 32, 64, 128), channels_geom=(8, 16, 32, 64)):
        if sys_name != "Fracture":
            raise ValueError(f"Only Fracture is supported by this runner, got {sys_name!r}.")
        self.net = net
        self.sys_name = sys_name
        self.output_dir = output_dir
        self.save_plots = save_plots
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr = lr
        self.lr_AE = lr_AE
        self.weight_decay = weight_decay
        self.weight_decay_AE = weight_decay_AE
        self.latent_dim = latent_dim
        self.dropout_AE = dropout_AE

        self.epochs = epochs
        self.path = path
        self.load_path = load_path
        self.batch_size = batch_size
        self.print_every = print_every
        self.save = save
        self.load = load
        self.callback = callback
        
        self.dtype = dtype
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.is_ddp = world_size > 1
        self.dtype_torch = torch.float32 if dtype == 'float' else torch.float64 
        # self.device_torch = torch.device("cuda") if device == 'gpu' else torch.device("cpu")
        if device == 'gpu':
            self.device_torch = torch.device(f"cuda:{self.rank}")
        else:
            self.device_torch = torch.device("cpu")

        if self.is_ddp and not dist.is_initialized():
          dist.init_process_group(
              backend="nccl",
              init_method="tcp://127.0.0.1:29500",
              rank=self.rank,
              world_size=self.world_size
          )

        self.AE_name = AE_name
        self.n_train_max = n_train_max
        self.subset_size_max = subset_size_max
        self.update_epochs = update_epochs
        
        self.miles_lr = miles_lr
        self.gamma_lr = gamma_lr
        self.num_sensor = num_sensor
        
        if self.load:
            path = './outputs/' + self.load_path
            loss_history_value= torch.load( path + '/loss_history_value.p')
            self.lr = loss_history_value['lr_final']
            self.lr_AE = loss_history_value['lr_AE_final']  #double 

        else:    
            self.lr = lr
            self.lr_AE = lr_AE



        #update tol adaptive method
        self.adaptive = adaptive
        #self.dset_dir = dset_dir
        self.output_dir_AE = output_dir_AE
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir, exist_ok=True)
        self.save_plots_AE = save_plots_AE
        self.tol = tol
        self.tol2 = tol2
        self.trunc_period = trunc_period
        if self.load:
            path = './outputs/' + self.load_path
            self.AE = torch.load( path + '/model_best_AE.pkl')
            self.net = torch.load( path + '/model_best.pkl')
            
            self.AE = self.AE.to(dtype=self.dtype_torch, device=self.device_torch)
            self.net = self.net.to(dtype=self.dtype_torch, device=self.device_torch)
        else:
            ae_options = dict(
                damage_in_channels=3,
                damage_out_channels=3,
                z_d_dim=self.latent_dim,
                z_g_dim=ae_config.geometry_latent_dim,
                act=activation_AE,
                dropout=self.dropout_AE,
            )
            if example == 3:
                self.AE = Example3AutoEncoder(**ae_options, channels_d=channels_damage, channels_geom=channels_geom)
            else:
                self.AE = AutoEncoder(**ae_options, config=ae_config)
            self.AE = self.AE.to(dtype=self.dtype_torch, device=self.device_torch)
            self.net = self.net.to(dtype=self.dtype_torch, device=self.device_torch)
        
        freeze_geometry_and_film(self.AE, train_geometry=train_geometry, train_film=train_film)

        if self.is_ddp:
            # self.AE = DDP(self.AE, device_ids=[self.rank])
            # self.net = DDP(self.net, device_ids=[self.rank])  
            self.AE = DDP(self.AE, device_ids=[self.rank])
            self.net = DDP(self.net, device_ids=[self.rank])
            self.AE._set_static_graph()
            self.net._set_static_graph()
        parameter_path = Path(dset_dir) / "parameters.json"
        with parameter_path.open(encoding="utf-8") as stream:
            parameters = json.load(stream)
        train_param = np.asarray(parameters["training"], dtype=np.float32 if example == 3 else np.float64)
        val_param = np.asarray(parameters["validation"], dtype=np.float32)

        # The candidate pool uses the training parameters, not the held-out split.
        test_param = train_param.copy()

        self.num_train = train_param.shape[0]
        self.num_val   = val_param.shape[0]
        self.num_test  = test_param.shape[0]
        self.err_type  = 1

        self.train_indices = list(range(self.num_train))
        self.test_param = test_param
        self.test_indices = np.arange(self.num_test)

        print("train_indices =", self.train_indices)
        print("unique train_indices =", np.unique(self.train_indices))
        print("num unique train_indices =", len(np.unique(self.train_indices)))

        if self.load:
            path = './outputs/' + self.load_path
            tr_indices = torch.load(path + '/train_indices.p')            
            self.train_indices = tr_indices['train_indices']
            print(self.train_indices)
            self.num_train = len(self.train_indices)
        if self.is_ddp:
            all_train_indices = np.array(self.train_indices)
            self.train_indices = all_train_indices[self.rank::self.world_size].tolist()
            self.num_train = len(self.train_indices)

            print(f"[Rank {self.rank}] train_indices = {self.train_indices}")

        self.dset_dir = dset_dir

        # Dataset Parameters (training)
        #---Section 1 (loading)
        self.dataset = GroundTruthDataset(self.sys_name, self.device, self.dtype, example=example, data_dir=dset_dir)
        self.image_shape = self.dataset.image_shape
        if self.num_test > len(self.dataset.py_data["data"]) or self.num_val != len(self.dataset.py_dataV["data"]):
            raise ValueError("Parameter table counts do not match the available fracture cases.")
        self.dt = self.dataset.dt
        self.dx = self.dataset.dx
        self.dim_t = self.dataset.dim_t
        self.dim_z = self.dataset.dim_z
        self.mu1 = self.dataset.mu
        self.dim_mu = self.dataset.dim_mu

        self.dtV = self.dataset.dtV
        self.dxV = self.dataset.dxV
        self.dim_tV = self.dataset.dim_tV
        self.dim_zV = self.dataset.dim_zV
        self.mu_val1 = self.dataset.muV
        self.dim_muV = self.dataset.dim_muV



        #---Section 2 Training-Validation Side Parameter construction
        self.mu_tr1 = self.mu1[self.train_indices,:]
        self.mu = torch.repeat_interleave(self.mu1, self.dim_t, dim=0)
        self.mu_tr = torch.repeat_interleave(self.mu_tr1,self.dim_t-1,dim=0)
        self.mu_tr_all = torch.repeat_interleave(self.mu_tr1,self.dim_t,dim=0)
        print("self.mu_tr_all", self.mu_tr_all.shape)
       
        self.mu_val1 = self.dataset.muV
        self.mu_val = torch.repeat_interleave(self.mu_val1, self.dim_tV, dim=0)
        self.mu_val_step = torch.repeat_interleave(self.mu_val1, self.dim_tV - 1, dim=0)
        self.mu_val_all = torch.repeat_interleave(self.mu_val1, self.dim_tV, dim=0)
        print("self.mu_val_all", self.mu_val_all.shape)
        

        #Debugging 
        # self.mu_tr_all = torch.zeros_like(self.mu_tr_all)
        # self.mu_val_all = torch.zeros_like(self.mu_val_all)


        #----Section 3
        #----------Training Block
        self.z_gt = torch.from_numpy(np.array([]))
        self.z_tr = torch.from_numpy(np.array([]))
        self.z1_tr = torch.from_numpy(np.array([]))
        self.z_tr_all = torch.from_numpy(np.array([]))
        self.dz_tr = torch.from_numpy(np.array([]))

        self.g_tr = torch.from_numpy(np.array([]))
        self.g1_tr = torch.from_numpy(np.array([]))
        self.g_tr_all = torch.from_numpy(np.array([]))

        for j in range(self.mu1.shape[0]):
            self.z_gt = torch.cat((self.z_gt,torch.from_numpy(self.dataset.py_data['data'][j]['x'])),0)

        for j in self.train_indices:
            self.z_tr = torch.cat((self.z_tr,torch.from_numpy(self.dataset.py_data['data'][j]['x'][:-1,:])),0)
            self.z1_tr = torch.cat((self.z1_tr, torch.from_numpy(self.dataset.py_data['data'][j]['x'][1:,:])), 0)
            self.z_tr_all = torch.cat((self.z_tr_all, torch.from_numpy(self.dataset.py_data['data'][j]['x'])), 0)
            self.dz_tr = torch.cat((self.dz_tr, torch.from_numpy(self.dataset.py_data['data'][j]['dx'][:-1, :])), 0)
            self.g_tr = torch.cat((self.g_tr, torch.from_numpy(self.dataset.py_data['data'][j]['g'][:-1, :])), 0)
            self.g1_tr = torch.cat((self.g1_tr, torch.from_numpy(self.dataset.py_data['data'][j]['g'][1:, :])), 0)
            self.g_tr_all = torch.cat((self.g_tr_all, torch.from_numpy(self.dataset.py_data['data'][j]['g'])), 0)

        self.z_gt = self.z_gt.to(dtype=self.dtype_torch, device=self.device_torch)
        self.z_tr = self.z_tr.to(dtype=self.dtype_torch, device=self.device_torch)
        self.z1_tr = self.z1_tr.to(dtype=self.dtype_torch, device=self.device_torch)
        self.z_tr_all = self.z_tr_all.to(dtype=self.dtype_torch, device=self.device_torch)
        self.dz_tr = self.dz_tr.to(dtype=self.dtype_torch, device=self.device_torch)

        self.g_tr = self.g_tr.to(dtype=self.dtype_torch, device=self.device_torch)
        self.g1_tr = self.g1_tr.to(dtype=self.dtype_torch, device=self.device_torch)
        self.g_tr_all = self.g_tr_all.to(dtype=self.dtype_torch, device=self.device_torch)

        #---------Validation Block 
        # -----------------------------
 
        self.z_val_gt = torch.from_numpy(np.array([]))
        self.z_val = torch.from_numpy(np.array([]))
        self.z1_val = torch.from_numpy(np.array([]))
        self.z_val_all = torch.from_numpy(np.array([]))
        self.dz_val = torch.from_numpy(np.array([]))

        self.g_val = torch.from_numpy(np.array([]))
        self.g1_val = torch.from_numpy(np.array([]))
        self.g_val_all = torch.from_numpy(np.array([]))

        for j in range(self.mu_val1.shape[0]):
            self.z_val_gt = torch.cat(
                (self.z_val_gt, torch.from_numpy(self.dataset.py_dataV['data'][j]['x'])),0)

        for j in range(self.mu_val1.shape[0]):
            self.z_val = torch.cat(
                (self.z_val, torch.from_numpy(self.dataset.py_dataV['data'][j]['x'][:-1, :])),0)
            self.z1_val = torch.cat(
                (self.z1_val, torch.from_numpy(self.dataset.py_dataV['data'][j]['x'][1:, :])),0)
            self.z_val_all = torch.cat(
                (self.z_val_all, torch.from_numpy(self.dataset.py_dataV['data'][j]['x'])), 0 )
            self.dz_val = torch.cat(
                (self.dz_val, torch.from_numpy(self.dataset.py_dataV['data'][j]['dx'][:-1, :])), 0)

            self.g_val = torch.cat((self.g_val, torch.from_numpy(self.dataset.py_dataV['data'][j]['g'][:-1, :])), 0)

            self.g1_val = torch.cat( (self.g1_val, torch.from_numpy(self.dataset.py_dataV['data'][j]['g'][1:, :])), 0 )

            self.g_val_all = torch.cat((self.g_val_all, torch.from_numpy(self.dataset.py_dataV['data'][j]['g'])), 0)   

        self.z_val_gt = self.z_val_gt.to(dtype=self.dtype_torch, device=self.device_torch)
        self.z_val    = self.z_val.to(dtype=self.dtype_torch, device=self.device_torch)
        self.z1_val   = self.z1_val.to(dtype=self.dtype_torch, device=self.device_torch)
        self.z_val_all = self.z_val_all.to(dtype=self.dtype_torch, device=self.device_torch)
        self.dz_val   = self.dz_val.to(dtype=self.dtype_torch, device=self.device_torch)

        self.g_val = self.g_val.to(dtype=self.dtype_torch, device=self.device_torch)
        self.g1_val = self.g1_val.to(dtype=self.dtype_torch, device=self.device_torch)
        self.g_val_all = self.g_val_all.to(dtype=self.dtype_torch, device=self.device_torch)



        self.lambda_r = lambda_r_AE
        self.lambda_jac = lambda_jac_AE
        self.lambda_dx = lambda_dx
        self.lambda_dz = lambda_dz
        self.lambda_geom = lambda_geom

        self.loss_history = None
        self.encounter_nan = False
        self.best_model = None

        self.__optimizer = None
        self.__criterion = None

        
       

    @timing


    def run(self):
        self.__init_brain()
        
        net_model = self.net.module if isinstance(self.net, DDP) else self.net
        AE_model = self.AE.module if isinstance(self.AE, DDP) else self.AE
        print('Training...', flush=True)
        testing_losses = []
        err_array = []
        err_max_para = []
        num_train = self.num_train
        #---Validation History 
        val_loss_history = []
 

        if self.load:
            path = './outputs/' + self.load_path
            tr_indices = torch.load(path + '/train_indices.p')
            
            err_max_para = [self.mu1[self.train_indices,:]]
            err_array = tr_indices['err_array']

    

        if self.load:
            path = './outputs/' + self.load_path
            loss_history_value= torch.load( path + '/loss_history_value.p')
            loss_history = loss_history_value['loss_history']
            loss_GFINNs_history = loss_history_value['loss_GFINNs_history']
            loss_AE_history = loss_history_value['loss_AE_history']
            loss_AE_jac_history = loss_history_value['loss_AE_jac_history']
            loss_dx_history = loss_history_value['loss_dx_history']
            loss_dz_history = loss_history_value['loss_dz_history']
            lr_history = loss_history_value['lr_history']
            val_loss_history = loss_history_value['val_loss_history']
            i_loaded = loss_history[-1][0]
        else:
            loss_history = []
            loss_GFINNs_history = []
            loss_AE_history = []
            loss_AE_jac_history = []
            loss_dx_history = []
            loss_dz_history = []
            lr_history = []
            val_loss_history = []
            i_loaded = 0

        #initial training, testing data (normalized)

        #---Training
        z_gt_tr = self.z_tr
        self.z_tr = None
        z1_gt_tr = self.z1_tr
        self.z1_tr = None
        dz_gt_tr = self.dz_tr
        self.dz_tr = None
        z_gt_tr_all = self.z_tr_all
        self.z_tr_all = None
        mu_tr1 = self.mu_tr1
        mu_tr = self.mu_tr

        g_gt_tr = self.g_tr
        self.g_tr = None

        g1_gt_tr = self.g1_tr
        self.g1_tr = None

        g_gt_tr_all = self.g_tr_all
        self.g_tr_all = None



        #---Validation 
        z_gt_val = self.z_val
        self.z_val = None
        z1_gt_val = self.z1_val
        self.z1_val = None
        dz_gt_val = self.dz_val
        self.dz_val = None
        z_gt_val_all = self.z_val_all
        self.z_val_all = None

        g_gt_val = self.g_val
        self.g_val = None

        g1_gt_val = self.g1_val
        self.g1_val = None

        g_gt_val_all = self.g_val_all
        self.g_val_all = None

        # Validation
        mu_val1 = self.mu_val1
        mu_val = self.mu_val_step #self.mu_val


        #---Training
        if (self.dim_t-1) % self.batch_size ==0:
            self.batch_num = (self.dim_t-1) / self.batch_size
        else:
            self.batch_num = ((self.dim_t-1) // self.batch_size) +1
        #--Validation
        if (self.dim_tV - 1) % self.batch_size == 0:
            self.batch_num_val = (self.dim_tV - 1) / self.batch_size
        else:
            self.batch_num_val = ((self.dim_tV - 1) // self.batch_size) + 1


        Loss_early = 1e-10
        self.batch_num = int(self.batch_num)
        self.batch_num_val = int(self.batch_num_val)

        best_loss = float('inf')  # Initialize the best loss as infinity
        best_model = None
        best_model_AE = None

 
        w = 1
        prev_lr = self.__optimizer.param_groups[0]['lr']

        patience = 23000
        min_delta = 1e-6
        epochs_no_improve = 0
        validate_every = 200
        best_val_loss = float('inf')
        # for i in tqdm(range(self.epochs + 1)):
        for i in tqdm(range(self.epochs + 1), disable=self.rank != 0):
            self.AE.train()
            train_loss_epoch = 0.0

            #-------Training--------#
            for batch in range(self.batch_num):

                start_idx = batch * self.batch_size
                end_idx = (batch + 1) * self.batch_size
                if batch == self.batch_num-1:
                    end_idx = self.dim_t-1
                
                row_indices_batch = torch.cat([torch.arange(idx_r+start_idx, idx_r + end_idx) for idx_r in range(0, z_gt_tr.size(0), self.dim_t-1)])
            #
                z_gt_tr_batch = z_gt_tr[row_indices_batch,:]     #Damage Ground Truth at t
                mu_tr_batch = mu_tr[row_indices_batch,:]
                z1_gt_tr_batch = z1_gt_tr[row_indices_batch,:]
                dz_gt_tr_batch = dz_gt_tr[row_indices_batch,:]

                # Geometry batch
                g_gt_tr_batch = g_gt_tr[row_indices_batch, :]     #Geometry Ground Truth at t
                g1_gt_tr_batch = g1_gt_tr[row_indices_batch, :]   #Geometry Ground Truth at t+1

          
                # Reshape flat vectors to images
                d_tr_img  = z_gt_tr_batch.view(-1, 3, *self.image_shape)
                d1_tr_img = z1_gt_tr_batch.view(-1, 3, *self.image_shape)
                g_tr_img  = g_gt_tr_batch.view(-1, 1, *self.image_shape)
                g1_tr_img = g1_gt_tr_batch.view(-1, 1, *self.image_shape)

                # GC-AE forward
              
                d_hat_tr, g_hat_tr, X_train, z_g_train = self.AE(d_tr_img, g_tr_img)
                d1_hat_tr, g1_hat_tr, y_train, z_g1_train = self.AE(d1_tr_img, g1_tr_img)
                 

                # Flatten reconstruction back for loss

                z_ae_tr  = d_hat_tr.view(d_hat_tr.size(0), -1)  #Damage prediction at t
                z1_ae_tr = d1_hat_tr.view(d1_hat_tr.size(0), -1)  #Damage prediction at t+1
                g_ae_tr = g_hat_tr.view(g_hat_tr.size(0), -1)    #Geometry prediction at t

                mu_train = mu_tr_batch
                # print("mu_train",mu_train.shape)
                
                if self.num_sensor > 0:
                    X_train2 = torch.cat((X_train, mu_train), dim=1)
                    y_train2 = torch.cat((y_train, mu_train), dim=1)
                else:
                    X_train2 = X_train
                    y_train2 = y_train
    
                # Compute Loss GFINN
               
                loss_GFINNs = self.__criterion(self.net(X_train2), y_train2)
             
                # Compute Loss AE
                loss_damage_recon = torch.mean((z_ae_tr - z_gt_tr_batch) ** 2)
                loss_geom_recon = torch.mean((g_ae_tr - g_gt_tr_batch) ** 2)
                loss_AE = loss_damage_recon + self.lambda_geom *loss_geom_recon
                

                if  ((self.lambda_jac == 0 and self.lambda_dx == 0) and self.lambda_dz == 0): 
     
                    loss_AE_jac = torch.tensor(0.0, dtype=self.dtype_torch, device=self.device_torch) 
                    loss_dx = torch.tensor(0.0, dtype=self.dtype_torch, device=self.device_torch) 
                    loss_dz = torch.tensor(0.0, dtype=self.dtype_torch, device=self.device_torch)

                else:
                    
                    dx_train = net_model.f(X_train2)
                    if self.num_sensor > 0:
                        dx_train = dx_train[:,:-self.num_sensor]

                    # dz_train, dx_data_train, dz_train_dec , idx_trunc = AE_model.JVP(z_gt_tr_batch, X_train, dz_gt_tr_batch, dx_train, self.trunc_period)
                    dz_train, dx_data_train, dz_train_dec, idx_trunc = AE_model.JVP( z_gt_tr_batch, g_gt_tr_batch, X_train,  dx_train,   dz_gt_tr_batch,   self.trunc_period)
                                                                                                                                           
#                   # consistency loss
                    loss_dx = torch.mean((dx_train - dx_data_train) ** 2)

                    loss_AE_jac = torch.mean((dz_gt_tr_batch[:, idx_trunc] - dz_train) ** 2)
                   
                    loss_dz = torch.mean((dz_gt_tr_batch[:, idx_trunc] - dz_train_dec) ** 2)
                
                loss = loss_GFINNs+self.lambda_r*loss_AE+ self.lambda_dx*loss_dx +self.lambda_dz*loss_dz+ self.lambda_jac*loss_AE_jac
                train_loss_epoch += loss.item()
                if i < self.epochs:
                    self.__optimizer.zero_grad()

                    # print("before backward", flush=True)
                    
                    loss.backward(retain_graph=False)
                    if self.device_torch.type == 'cuda':
                        torch.cuda.synchronize()
                    self.__optimizer.step()
                    # print("after backward", flush=True)
                    
            train_loss_epoch /= self.batch_num
            #---Validation
            val_loss_epoch = float("nan")
      
            if self.rank == 0 and i % validate_every == 0:
                self.AE.eval()
                val_loss_epoch = 0.0 
                # with torch.no_grad():
                for batch_val in range(self.batch_num_val):
                    start_idx = batch_val * self.batch_size
                    end_idx = (batch_val + 1) * self.batch_size
                    if batch_val == self.batch_num_val - 1:
                        end_idx = self.dim_tV - 1

                    row_indices_batch_val = torch.cat([
                        torch.arange(idx_r + start_idx, idx_r + end_idx)
                        for idx_r in range(0, z_gt_val.size(0), self.dim_tV - 1)
                    ])

                    z_gt_val_batch = z_gt_val[row_indices_batch_val, :]
                    mu_val_batch = mu_val[row_indices_batch_val, :]
                    z1_gt_val_batch = z1_gt_val[row_indices_batch_val, :]
                    dz_gt_val_batch = dz_gt_val[row_indices_batch_val, :]

                    # Geometry batches
                    g_gt_val_batch = g_gt_val[row_indices_batch_val, :]
                    g1_gt_val_batch = g1_gt_val[row_indices_batch_val, :]
                    
                    # Reshape flat vectors to images
                    # -----------------------------
                    d_val_img  = z_gt_val_batch.view(-1, 3, *self.image_shape)
                    d1_val_img = z1_gt_val_batch.view(-1, 3, *self.image_shape)

                    g_val_img  = g_gt_val_batch.view(-1, 1, *self.image_shape)
                    g1_val_img = g1_gt_val_batch.view(-1, 1, *self.image_shape)

                    # GC-AE forward
                    # -----------------------------
                    d_hat_val, g_hat_val, X_val, z_g_val = AE_model(d_val_img, g_val_img)
                    d1_hat_val, g1_hat_val, y_val, z_g1_val = AE_model(d1_val_img, g1_val_img)

                    # Flatten reconstruction
                    # -----------------------------
                    z_ae_val = d_hat_val.view(d_hat_val.size(0), -1)
                    z1_ae_val = d1_hat_val.view(d1_hat_val.size(0), -1)
                    g_ae_val = g_hat_val.view(g_hat_val.size(0), -1)

                    if self.num_sensor > 0:
                        X_val2 = torch.cat((X_val, mu_val_batch), dim=1)
                        y_val2 = torch.cat((y_val, mu_val_batch), dim=1)
                    else:
                        X_val2 = X_val
                        y_val2 = y_val

                    loss_GFINNs_val = self.__criterion(net_model(X_val2), y_val2)

                    loss_damage_recon_val = torch.mean((z_ae_val - z_gt_val_batch) ** 2)
                    loss_geom_recon_val = torch.mean((g_ae_val - g_gt_val_batch) ** 2)
                    loss_AE_val = loss_damage_recon_val + self.lambda_geom *loss_geom_recon_val

                    if ((self.lambda_jac == 0 and self.lambda_dx == 0) and self.lambda_dz == 0):
                        loss_AE_jac_val = torch.tensor(0.0, dtype=self.dtype_torch, device=self.device_torch)
                        loss_dx_val = torch.tensor(0.0, dtype=self.dtype_torch, device=self.device_torch)
                        loss_dz_val = torch.tensor(0.0, dtype=self.dtype_torch, device=self.device_torch)
                    else:
                        # dx_val = self.net.f(X_val2)
                        dx_val = net_model.f(X_val2)
                        if self.num_sensor > 0:
                            dx_val = dx_val[:, :-self.num_sensor]

                        # dz_val_pred, dx_data_val, dz_val_dec, idx_trunc_val = AE_model.JVP(
                        #     z_gt_val_batch, X_val, dz_gt_val_batch, dx_val, self.trunc_period
                        # )

                        dz_val_pred, dx_data_val, dz_val_dec, idx_trunc_val = AE_model.JVP( z_gt_val_batch, g_gt_val_batch, X_val,dx_val,  dz_gt_val_batch,  self.trunc_period)
                             
               

                        loss_dx_val = torch.mean((dx_val - dx_data_val) ** 2)
                        loss_AE_jac_val = torch.mean((dz_gt_val_batch[:, idx_trunc_val] - dz_val_pred) ** 2)
                        loss_dz_val = torch.mean((dz_gt_val_batch[:, idx_trunc_val] - dz_val_dec) ** 2)

                    lossval = (
                        loss_GFINNs_val
                        + self.lambda_r * loss_AE_val
                        + self.lambda_dx * loss_dx_val
                        + self.lambda_dz * loss_dz_val
                        + self.lambda_jac * loss_AE_jac_val
                    )

                    val_loss_epoch += lossval.item()

                val_loss_epoch /= self.batch_num_val

            if self.is_ddp:
                val_tensor = torch.tensor(val_loss_epoch, device=self.device_torch)
                dist.broadcast(val_tensor, src=0)
                val_loss_epoch = val_tensor.item()

            # ---- Best validation model + Early Stopping ----
            stop_training = False

            if self.rank == 0 and not np.isnan(val_loss_epoch):

                if val_loss_epoch < best_val_loss - min_delta:
                    best_val_loss = val_loss_epoch
                    epochs_no_improve = 0

                    net_model = self.net.module if isinstance(self.net, DDP) else self.net
                    AE_model = self.AE.module if isinstance(self.AE, DDP) else self.AE

                    best_model = deepcopy(net_model)
                    best_model_AE = deepcopy(AE_model)

                    checkpoint_dir = './outputs/' + self.path
                    if not os.path.isdir(checkpoint_dir):
                        os.makedirs(checkpoint_dir)

                    torch.save(best_model, checkpoint_dir + '/model_best_val.pkl')
                    torch.save(best_model_AE, checkpoint_dir + '/model_best_AE_val.pkl')

                    print(
                        f"New best validation model saved at epoch {i+i_loaded}, "
                        f"val_loss = {best_val_loss:.4e}",
                        flush=True
                    )

                else:
                    epochs_no_improve += 1
                    print(
                        f"Early stopping counter: {epochs_no_improve}/{patience}, "
                        f"best_val = {best_val_loss:.4e}, current_val = {val_loss_epoch:.4e}",
                        flush=True
                    )

                if epochs_no_improve >= patience:
                    print(f"Early stopping at epoch {i+i_loaded}", flush=True)
                    stop_training = True
                    
            
            if self.is_ddp:
                stop_tensor = torch.tensor(int(stop_training), device=self.device_torch)
                dist.broadcast(stop_tensor, src=0)
                stop_training = bool(stop_tensor.item())

     
            if self.rank == 0 and not np.isnan(val_loss_epoch):
                val_loss_history.append([i+i_loaded, val_loss_epoch])


            if stop_training:
                break

            self.__scheduler.step()

            self.N_subset = int(0.4 * self.num_test)

            param_flag = True

            err_max = torch.tensor([float('nan')])
            # if i % self.update_epochs == 0 and i != 0:
            if self.rank == 0 and i % self.update_epochs == 0 and i != 0:

                # select a random subset for evaluation
                rng = np.random.default_rng()
                a = np.setdiff1d(np.arange(self.num_test), self.train_indices)  # exclude existing training cases
                rng.shuffle(a)
                subset = a[:self.N_subset]

                err_array_tmp = np.zeros([self.num_test, 1])
                for i_test in np.arange(self.num_test):
                    if i_test in subset:
                        z_subset = torch.from_numpy(self.dataset.py_data['data'][i_test]['x']).to(dtype=self.dtype_torch, device=self.device_torch)
                        z0_subset = z_subset[0,:].unsqueeze(0).to(dtype=self.dtype_torch, device=self.device_torch)

                        mu0 = self.mu1[i_test, :].unsqueeze(0)

                        with torch.no_grad():
                            _,x0_subset = AE_model(z0_subset)

                        x_net_subset = torch.zeros(self.dim_t, x0_subset.shape[1]).to(dtype=self.dtype_torch, device=self.device_torch)

                        x_net_subset[0,:] = x0_subset

                        if self.num_sensor > 0:
                            x0_subset = torch.cat((x0_subset,mu0),dim=1)
                        
                        for snapshot in range(self.dim_t - 1):

                            x1_net = net_model.integrator2(net_model(x0_subset))

                            if self.num_sensor > 0:
                                x_net_subset[snapshot + 1, :] = x1_net[:,:x_net_subset.shape[1]]
                            else:
                                x_net_subset[snapshot + 1, :] = x1_net
                                
                            x0_subset = x1_net
                        
                        with torch.no_grad():
                            z_ae_subset = AE_model.decode(x_net_subset)

                        n_s = int(1*self.dim_t)
                        err_array_tmp[i_test] = self.err_indicator(z_ae_subset[:n_s],z_subset[:n_s],self.err_type)

                    else:
                        err_array_tmp[i_test] =-1

                #maximum residual errors
                err_max = err_array_tmp.max() # maximum relative error measured in 'subset'
                err_idx = np.argmax(err_array_tmp)
                err_max_para_tmp = self.mu1[err_idx, :]

                testing_losses.append(err_max)
                err_array.append(err_array_tmp)

                err_max_para.append(err_max_para_tmp)

                #update tolerance
                tol_old = self.tol

                err_res_training = np.zeros(num_train)  # residual norm
                err_max_training = np.zeros(num_train)  # max relative error

                for i_train in range(num_train):

                    z0_train_tmp = z_gt_tr_all[i_train*(self.dim_t),:]
                    mu_tmp = mu_tr1[i_train].unsqueeze(0)
                    z0_train_tmp = z0_train_tmp.unsqueeze(0)
                    _, x0_train_tmp = AE_model(z0_train_tmp)

                    x_net_train = torch.zeros([self.dim_t, x0_train_tmp.shape[1]]).to(dtype=self.dtype_torch, device=self.device_torch)

                    x_net_train[0, :] = x0_train_tmp
                    x0_train_tmp = x0_train_tmp
                    
                    if self.num_sensor > 0:
                        x0_train_tmp = torch.cat((x0_train_tmp,mu_tmp),dim=1)
                    
                    for snapshot in range(self.dim_t - 1):
                        x1_train_tmp = net_model.integrator2(net_model(x0_train_tmp))
                        
                        if self.num_sensor > 0:
                            x_net_train[snapshot + 1, :] = x1_train_tmp[:,:x_net_train.shape[1]]
                        else:
                            x_net_train[snapshot + 1, :] = x1_train_tmp
                            
                        x0_train_tmp = x1_train_tmp
                        
                    with torch.no_grad():

                        z_ae_train = AE_model.decode(x_net_train)

                    z_gt_tr_all_i = z_gt_tr_all[i_train*self.dim_t:(i_train+1)*self.dim_t,:]
                    err_res_training[i_train] = self.err_indicator(z_ae_train,z_gt_tr_all_i,self.err_type)#residual err
                    err_max_training[i_train] = self.err_indicator(z_ae_train,z_gt_tr_all_i,1)#max relative err

                # update tolerance of error indicator
                if self.adaptive == 'mean':
                    tol_new = (err_res_training / err_max_training).mean() * self.tol2
                elif self.adaptive == 'last':
                    tol_new = (err_res_training[-1] / err_max_training[-1]).mean() * self.tol2
                else:
                    x = err_max_training.reshape(-1, 1)
                    y = err_res_training.reshape(-1, 1)
                    reg = LinearRegression().fit(x, y)
                    if self.adaptive == 'reg_mean':
                        tol_new = max(0, reg.coef_[0][0] * self.tol2 + reg.intercept_[0])
                        print(reg.coef_[0][0], reg.intercept_[0])

                    elif self.adaptive == 'reg_max':
                        y_diff = y - reg.predict(x)
                        tol_new = max(0, reg.coef_[0][0] * self.tol2 + reg.intercept_[0] + y_diff.max())

                    elif self.adaptive == 'reg_min':
                        y_diff = y - reg.predict(x)
                        tol_new = max(0, reg.coef_[0][0] * self.tol2+ reg.intercept_[0] + y_diff.min())

                self.tol = tol_new

                print(f"  Max rel. err.: {err_max_training.max():.1f}%, Update tolerance for error indicator from {tol_old:.5f} to {tol_new:.5f}")

                # Update training dataset and parameter set
                for i_trpara in mu_tr1:
                    if np.linalg.norm(i_trpara.detach().cpu().numpy() - err_max_para_tmp.detach().cpu().numpy()) < 1e-8:
                        print("  PARAMETERS EXIST, NOT adding it!")
                        param_flag = False
                        break
                if param_flag:
                    print(f'* Update Training set: add case {err_max_para_tmp}')

                    num_train += 1
                    self.train_indices.append(err_idx)
                    err_max_para.append(err_max_para_tmp)

                    z_tr_add = torch.from_numpy(self.dataset.py_data['data'][err_idx]['x'][:-1, :]).to(dtype=self.dtype_torch, device=self.device_torch)
                    z1_tr_add = torch.from_numpy(self.dataset.py_data['data'][err_idx]['x'][1:, :]).to(dtype=self.dtype_torch, device=self.device_torch)
                    z_tr_all_add = torch.from_numpy(self.dataset.py_data['data'][err_idx]['x']).to(dtype=self.dtype_torch, device=self.device_torch)
                    dz_tr_add = torch.from_numpy(self.dataset.py_data['data'][err_idx]['dx'][:-1, :]).to(dtype=self.dtype_torch, device=self.device_torch)

                    z_gt_tr = torch.cat((z_gt_tr, z_tr_add),0)
                    z1_gt_tr = torch.cat((z1_gt_tr, z1_tr_add),0)
                    z_gt_tr_all = torch.cat((z_gt_tr_all, z_tr_all_add),0)
                    dz_gt_tr = torch.cat((dz_gt_tr, dz_tr_add),0)

                    mu_tr1 = torch.cat((mu_tr1,err_max_para_tmp.unsqueeze(0)),0)

                    mu_tr = torch.repeat_interleave(mu_tr1, self.dim_t - 1, dim=0)

                # Update random subset size
                subset_ratio = self.N_subset / self.num_test * 100  # new subset size

                if err_res_training.max() <= self.tol:
                    w += 1
                    if self.N_subset * 2 <= self.num_test:
                        self.N_subset *= 2  # double the random subset size for evaluation
                    else:
                        self.N_subset= self.num_test
                    subset_ratio = self.N_subset / self.num_test* 100  # new subset size
                    print(f"  Max error indicator <= Tol! Current subset ratio {subset_ratio:.1f}%")

                # check termination criterion
                if self.n_train_max is not None:
                    if num_train == self.n_train_max + 1:
                        print(f"  Max # SINDys {num_train:d} is reached! Training done!")
                elif subset_ratio >= self.subset_size_max:  # prescribed error toerlance
                    print(  f"  Current subset ratio {subset_ratio:.1f}% >= Target subset ratio {self.subset_size_max:.1f}%!")

            if i == 0 or (i+i_loaded) % self.print_every == 0 or i == self.epochs:

                print(' ADAM || It: %05d, Loss: %.4e,Val: %.4e, loss_GFINNs: %.4e, loss_AE_recon: %.4e, loss_AE_jac: %.4e, loss_dx: %.4e, loss_dz: %.4e, random-subset max err: %.4e' %
                    (i+i_loaded, train_loss_epoch, val_loss_epoch, loss_GFINNs.item(), loss_AE.item(), loss_AE_jac.item() , loss_dx.item(), loss_dz.item(), err_max))
                if torch.any(torch.isnan(loss)):
                    self.encounter_nan = True
                    print('Encountering nan, stop training', flush=True)
                    return None

          
                if self.callback is not None:
                    output = self.callback(self.data, self.net)
                    # loss_history.append([i+i_loaded, loss.item(), err_max.item(), *output])
                    loss_history.append([i+i_loaded, train_loss_epoch, err_max.item(), *output])
                    loss_GFINNs_history.append([i+i_loaded, loss_GFINNs.item(), *output])#, loss_GFINNs_test.item()
                    loss_AE_history.append([i+i_loaded, loss_AE.item(), *output])#, loss_AE_test.item()
                    loss_dx_history.append([i+i_loaded, loss_dx.item(), *output])
                    loss_dz_history.append([i+i_loaded, loss_dz.item(), *output])
                    loss_AE_jac_history.append([i+i_loaded, loss_AE_jac.item(), *output])
                else:
                    # loss_history.append([i+i_loaded, loss.item(), err_max.item()])
                    loss_history.append([i+i_loaded, train_loss_epoch, err_max.item()])
                    loss_GFINNs_history.append([i+i_loaded, loss_GFINNs.item()]) #, loss_GFINNs_test.item()])
                    loss_AE_history.append([i+i_loaded, loss_AE.item()]) #, loss_AE_test.item()])
                    loss_dx_history.append([i+i_loaded, loss_dx.item()])
                    loss_dz_history.append([i+i_loaded, loss_dz.item()])
                    loss_AE_jac_history.append([i+i_loaded, loss_AE_jac.item()])
                    lr_history.append([i+i_loaded, self.__optimizer.param_groups[0]['lr']])
                
                #old loss stopping
                # if loss <= Loss_early:
                #     print('Stop training: Loss under %.2e' % Loss_early)
                #     break

                #new stopping loss 
           

                current_lr = self.__optimizer.param_groups[0]['lr']

                # Check if learning rate is updated
                if current_lr != prev_lr:
                    # Print the updated learning rate
                    print(f"Epoch {i+i_loaded + 1}: Learning rate updated to {current_lr}")
                    # Update the previous learning rate
                    prev_lr = current_lr

  
            if self.rank == 0 and (i+i_loaded) % 100 == 0 and i > 0:
                path = './outputs/' + self.path

                if not os.path.isdir(path):
                    os.makedirs(path)

                lr_final = self.__optimizer.param_groups[0]['lr']
                lr_AE_final = self.__optimizer.param_groups[1]['lr']

                torch.save({
                    'loss_history': loss_history,
                    'val_loss_history': val_loss_history,
                    'loss_GFINNs_history': loss_GFINNs_history,
                    'loss_AE_history': loss_AE_history,
                    'loss_AE_jac_history': loss_AE_jac_history,
                    'loss_dx_history': loss_dx_history,
                    'loss_dz_history': loss_dz_history,
                    'lr_history': lr_history,
                    'lr_final': lr_final,
                    'lr_AE_final': lr_AE_final
                }, path + f'/loss_history_epoch_{i+i_loaded}.p')

                torch.save({
                    'loss_history': loss_history,
                    'val_loss_history': val_loss_history,
                    'loss_GFINNs_history': loss_GFINNs_history,
                    'loss_AE_history': loss_AE_history,
                    'loss_AE_jac_history': loss_AE_jac_history,
                    'loss_dx_history': loss_dx_history,
                    'loss_dz_history': loss_dz_history,
                    'lr_history': lr_history,
                    'lr_final': lr_final,
                    'lr_AE_final': lr_AE_final
                }, path + f'/loss_history_epoch_latest.p')

        
            if self.rank == 0 and i % 100 == 0 and i > 0:

                checkpoint_dir = './outputs/' + self.path
                if not os.path.isdir(checkpoint_dir):
                    os.makedirs(checkpoint_dir)

                net_model = self.net.module if isinstance(self.net, DDP) else self.net
                AE_model = self.AE.module if isinstance(self.AE, DDP) else self.AE

                torch.save(
                    deepcopy(net_model),
                    checkpoint_dir + f'/model_epoch_{i}.pkl'
                )

                torch.save(
                    deepcopy(AE_model),
                    checkpoint_dir + f'/model_AE_epoch_{i}.pkl'
                )

                print(f"Checkpoint saved at epoch {i}", flush=True)


        print(f"'number of training data': {num_train}'")
        
        lr_final = self.__optimizer.param_groups[0]['lr']
        lr_AE_final = self.__optimizer.param_groups[1]['lr']
        
        path = './outputs/' + self.path

        if self.rank == 0:
            if not os.path.isdir(path): os.makedirs(path)
            torch.save({'loss_history':loss_history, 
                        'val_loss_history':val_loss_history,
                        'loss_GFINNs_history':loss_GFINNs_history,
                        'loss_AE_history':loss_AE_history,
                        'loss_AE_jac_history':loss_AE_jac_history,
                        'loss_dx_history':loss_dx_history,
                        'loss_dz_history':loss_dz_history, 
                        'lr_history':lr_history, 
                        'lr_final':lr_final,
                        'lr_AE_final':lr_AE_final}, path + '/loss_history_value.p')

        self.loss_history = np.array(loss_history)
        self.val_loss_history = np.array(val_loss_history)
        self.loss_GFINNs_history = np.array(loss_GFINNs_history)
        self.loss_AE_history = np.array(loss_AE_history)
        self.loss_AE_jac_history = np.array(loss_AE_jac_history)
        self.loss_dx_history = np.array(loss_dx_history)
        self.loss_dz_history = np.array(loss_dz_history)

        # self.err_array = err_array
        # self.err_max_para = err_max_para

        # self.best_model = best_model
        # self.best_model_AE = best_model_AE

        self.err_array = err_array
        self.err_max_para = err_max_para

        # Save final trained models
        net_model = self.net.module if isinstance(self.net, DDP) else self.net
        AE_model = self.AE.module if isinstance(self.AE, DDP) else self.AE

        self.best_model = deepcopy(net_model)
        self.best_model_AE = deepcopy(AE_model)


        ##clear some memory
        z_gt_tr = None

        z1_gt_tr = None
        
        z1_gt_tt = None

        dz_gt_tr = None

        z_gt_tr_all = None
        
        z_gt = None
        
        self.mu_tr1 = mu_tr1

        # print('Done!', flush=True)
        return self.loss_history, self.val_loss_history, self.loss_GFINNs_history, self.loss_AE_history, self.loss_AE_jac_history, self.loss_dx_history, self.loss_dz_history

    # def restore(self):
    #     if self.loss_history is not None and self.save == True:
    #         best_loss_index = np.argmin(self.loss_history[:, 1])
    #         iteration = int(self.loss_history[best_loss_index, 0])
    #         loss_train = self.loss_history[best_loss_index, 1]
    #         loss_test = self.loss_history[best_loss_index, 2]

    #         print('BestADAM It: %05d, Loss: %.4e, Test: %.4e' %
    #               (iteration, loss_train, loss_test))
    #     else:
    #         raise RuntimeError('restore before running or without saved models')
    #     print('Done!', flush=True)
    #     return self.best_model, self.best_model_AE
    
    def restore(self):
        if self.loss_history is not None and self.save == True:
            best_loss_index = np.argmin(self.loss_history[:, 1])
            iteration = int(self.loss_history[best_loss_index, 0])
            loss_train = self.loss_history[best_loss_index, 1]
            loss_test = self.loss_history[best_loss_index, 2]

            print('BestADAM It: %05d, Loss: %.4e, Test: %.4e' %
                  (iteration, loss_train, loss_test))
        else:
            raise RuntimeError('restore before running or without saved models')
        print('Done!', flush=True)
        return self.best_model, self.best_model_AE
    
    def output(self, best_model, loss_history, info, **kwargs):

        if self.rank != 0:
          return

        if self.path is None:
            path = './outputs/' + self.AE_name+'_'+ time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time()))
        else:
            path = './outputs/' + self.path
        if not os.path.isdir(path): os.makedirs(path)

        if best_model:
            # torch.save(self.best_model, path + '/model_best.pkl')
            # torch.save(self.best_model_AE, path + '/model_best_AE.pkl')
            best_model_to_save = self.best_model.module if isinstance(self.best_model, DDP) else self.best_model
            best_AE_to_save = self.best_model_AE.module if isinstance(self.best_model_AE, DDP) else self.best_model_AE

            torch.save(best_model_to_save, path + '/model_best.pkl')
            torch.save(best_AE_to_save, path + '/model_best_AE.pkl')
                        
            
            
            torch.save({'train_indices':self.train_indices,'err_array':self.err_array,'err_max_para':self.err_max_para}, path+'/train_indices.p')
            
        if loss_history:
            plt.rcParams["text.usetex"] = False
            p1,=plt.plot(self.loss_history[:,0], self.loss_history[:,1],'-')
            p2,=plt.plot(self.loss_GFINNs_history[:,0], self.loss_GFINNs_history[:,1],'-')
            p3,=plt.plot(self.loss_AE_history[:,0], self.loss_AE_history[:,1],'-')
            p4,=plt.plot(self.loss_AE_jac_history[:,0], self.loss_AE_jac_history[:,1],'-')
            p5,=plt.plot(self.loss_dx_history[:,0], self.loss_dx_history[:,1],'-')
            p6,=plt.plot(self.loss_dz_history[:,0], self.loss_dz_history[:,1],'-')
            p7,=plt.plot(self.loss_history[:,0], self.loss_history[:,2],'o')
            p8, = plt.plot(self.val_loss_history[:,0], self.val_loss_history[:,1], '-')
            plt.legend([
                '$\\mathcal{L}$',
                '$\\mathcal{L}_{int}$',
                '$\\mathcal{L}_{rec}$',
                '$\\mathcal{L}_{jac}$',
                '$\\mathcal{L}_{con}$',
                '$\\mathcal{L}_{approx}$',
                'rel. l2 error',
                '$\\mathcal{L}_{val}$'
            ], loc='best', ncol=3)  
            plt.yscale('log')
            # plt.ylim(1e-10, 1e1)
            # plt.savefig(path + '/loss_all_pred_'+self.AE_name+self.sys_name+'.png')
            p1.remove()
            p2.remove()
            p3.remove()
            p4.remove()
            p5.remove()
            p6.remove()
            p7.remove()
            p8.remove()

        if info is not None:
            with open(path + '/info.txt', 'w') as f:
                for key, arg in info.items():
                    f.write('{}: {}\n'.format(key, str(arg)))
        for key, arg in kwargs.items():
            np.savetxt(path + '/' + key + '.txt', arg)

    def __init_brain(self):
        self.loss_history = None
        self.encounter_nan = False
        self.best_model = None

        # self.net.device = self.device
        # self.net.dtype = self.dtype
        net_model = self.net.module if isinstance(self.net, DDP) else self.net
        net_model.device = self.device
        net_model.dtype = self.dtype
        self.__init_optimizer()
        self.__init_criterion()

    def __init_optimizer(self):

        if self.optimizer == 'adam':
            params = [
                {'params': self.net.parameters(), 'lr': self.lr, 'weight_decay': self.weight_decay},
                {'params': self.AE.parameters(), 'lr': self.lr_AE, 'weight_decay': self.weight_decay_AE}
            ]

            self.__optimizer = torch.optim.AdamW(params)

            self.__scheduler = torch.optim.lr_scheduler.StepLR(self.__optimizer, step_size=self.miles_lr, gamma=self.gamma_lr)
        else:
            raise NotImplementedError

    # def __init_criterion(self):
    #     if isinstance(self.net, LossNN):
    #         self.__criterion = self.net.criterion
    #         if self.criterion is not None:
    #             import warnings
    #             warnings.warn('loss-oriented neural network has already implemented its loss function')
    #     elif self.criterion == 'MSE':
    #         self.__criterion = torch.nn.MSELoss()
    #     elif self.criterion == 'CrossEntropy':
    #         self.__criterion = cross_entropy_loss
    #     else:
    #         raise NotImplementedError
    def __init_criterion(self):
        net_model = self.net.module if isinstance(self.net, DDP) else self.net

        if isinstance(net_model, LossNN):
            self.__criterion = net_model.criterion
            if self.criterion is not None:
                import warnings
                warnings.warn('loss-oriented neural network has already implemented its loss function')
        elif self.criterion == 'MSE':
            self.__criterion = torch.nn.MSELoss()
        elif self.criterion == 'CrossEntropy':
            self.__criterion = cross_entropy_loss
        else:
            raise NotImplementedError

    def err_indicator(self,z,data, err_type):
        """
        This function computes errors using a speciffied error indicator.
        inputs:
            data: dict, data of the evalution case
            err_type: int, types of error indicator
                    1: max relative error (if test data is available)
                    3: residual norm (mean), 1D heat eqn
        outputs:
            err: float, error
        """
        z = z.detach().cpu().numpy()
        data = data.detach().cpu().numpy()
        if err_type == 1:
            err = (np.linalg.norm(data - z, axis=1) / np.linalg.norm(data, axis=1) * 100).max()
            #err = (torch.linalg.norm(data - z, axis=1) / torch.linalg.norm(data, axis=1) * 100).max()
        elif err_type == 3:
            res = []
            for k in range(z.shape[0] - 1):
                res.append(self.residual_1DHeat(z[k, :], z[k + 1, :]))
            err = np.stack(res).mean()

        else:
            raise ValueError(f"Unsupported error indicator: {err_type}")

        return err

    def residual_1DHeat(self, u0, u1):

        nx = self.dim_z
        dx = 6 / (nx - 1)
        dt = self.dt
        
        c = dt / (dx**2)

        idxn1 = np.zeros(nx, dtype='int')
        idxn1[1:] = np.arange(nx - 1)
        idxn1[0] = nx - 1
        
        idxw1 = np.zeros(nx,dtype='int')
        idxw1[1:]  = idxn1[1:]+2
        idxw1[0] = 1
        idxw1[-1] = 0

        f = c*(u1[idxw1] - 2*u1 + u1[idxn1])
        r = -u0 + u1 - f

        return np.linalg.norm(r)
    
