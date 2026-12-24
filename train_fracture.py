import argparse
from pathlib import Path
import torch
from model import LNN, MNN, pGFINN
from model.model_AE_CG_AE_EX2 import AutoEncoderConfig, DEFAULT_AE_CONFIG
import learner as ln
from utilities import str2bool, GroundTruthDataset
import numpy as np
import matplotlib
import torch.distributed as dist
import torch.multiprocessing as mp


matplotlib.rcParams['text.usetex'] = False

def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(rank,world_size,args):
    if args.device == "gpu":
        torch.cuda.set_device(rank)

    # print(f"Rank {rank}/{world_size} started")

    device_label = f"GPU {rank}" if args.device == "gpu" else "CPU"
    print(f"[Rank {rank}] using {device_label} / world_size={world_size}")
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    problem = 'Fracture'
    
    #-----------------------------------------------------------------------------
    # Autoencoder parameters
    latent_dim = args.latent_dim 
    AE_activation = args.AE_activation
    layer_vec_AE = [2368,200,100,latent_dim]
    ae_config = AutoEncoderConfig(geometry_latent_dim=args.geometry_latent_dim)
    if args.example == 2:
        ae_config = AutoEncoderConfig(
            geometry_latent_dim=args.geometry_latent_dim,
            damage_encoder_widths=tuple(args.damage_encoder_widths),
            damage_decoder_widths=tuple(args.damage_decoder_widths),
            geometry_encoder_widths=tuple(args.geometry_encoder_widths),
            geometry_decoder_widths=tuple(args.geometry_decoder_widths),
            geometry_encoder_activation=args.geometry_encoder_activation,
            film_hidden_dim=args.film_hidden_dim,
            film_activation=args.film_activation,
        )

    #-----------------------------------------------------------------------------
    # pGFINN parameters
    layers = args.layers  # pGFINNs structure
    width = args.width
    pgfinn_activation = args.pgfinn_activation # pGFINN activation
    param_dim = args.param_dim # dimension of parameterization
    order = args.order
    iters = 1
    extraD_L = args.extraD_L
    extraD_M = args.extraD_M
    xi_scale = args.xi_scale

    #-----------------------------------------------------------------------------
    # Training parameters
    device = args.device  # 'cpu' or 'gpu'
    dtype = args.dtype
    print_every = 200
    batch_size = args.batch_size
    update_epochs = args.update_epochs
    n_train_max = args.n_train_max
    lr = args.lr # initial learning rate
    epochs = args.epochs
    gamma_lr = args.gamma_lr
    miles_lr = args.miles_lr
    load_model = args.load_model
    load_epochs = args.load_epochs
    weight_decay_GFINNs = args.weight_decay_GFINNs
    weight_decay_AE = args.weight_decay_AE
    dropout_AE = args.dropout_AE    
    lambda_r_AE = args.lambda_r_AE
    lambda_geom = args.lambda_geom
    lambda_jac_AE = args.lambda_jac_AE
    lambda_dx = args.lambda_dx
    lambda_dz = args.lambda_dz
    trunc_period = args.trunc_period
    
    #--------------------------------------------------------------------------------
  
    data_dir = Path(__file__).resolve().parent / "Data" / f"data_example{args.example}"
    dataset = GroundTruthDataset('Fracture', device, dtype, example=args.example, data_dir=data_dir)
    
    #--------------------------------------------------------------------------------
    # Load model
    # if args.load_model:
    #     AE_name = '_REC'+"{:.0e}".format(lambda_r_AE) + '_JAC'+ "{:.0e}".format(lambda_jac_AE) + '_MOD'+"{:.0e}".format(lambda_dx) + '_iter'+str(epochs+load_epochs)
    # else:
    #     AE_name = '_REC'+"{:.0e}".format(lambda_r_AE) + '_JAC'+ "{:.0e}".format(lambda_jac_AE) + '_MOD'+"{:.0e}".format(lambda_dx) + '_iter'+str(epochs)

    # load_path =  problem + '_tLaSDI-pGFINN' + '_REC'+"{:.0e}".format(lambda_r_AE) + '_JAC'+ "{:.0e}".format(lambda_jac_AE) + '_MOD'+"{:.0e}".format(lambda_dx) + '_iter'+str(load_epochs)

    AEstr = ""
    for i in range(1,len(layer_vec_AE)):
        if i < len(layer_vec_AE) - 1:
            AEstr += str(layer_vec_AE[i]) + "-"
        else:
            AEstr += str(layer_vec_AE[i])
            
    if args.load_model:
        AE_name = '_REC'+"{:.0e}".format(lambda_r_AE) + \
                    '_JAC'+ "{:.0e}".format(lambda_jac_AE) + \
                    '_dx'+"{:.0e}".format(lambda_dx) + \
                    '_dz'+"{:.0e}".format(lambda_dz) + \
                    '_layer'+"{:d}".format(layers) + \
                    f'_AE{AEstr}' + \
                    f'_{AE_activation}' + \
                    f'_{pgfinn_activation}' + \
                    f'_skew{extraD_L}' + \
                    f'_paramDim{param_dim}' + \
                    f'_bs{batch_size}' + \
                    f'_lr{lr:.0e}' + \
                    '_iter'+str(epochs+load_epochs)
    else:
        AE_name = '_REC'+"{:.0e}".format(lambda_r_AE) + \
                    '_JAC'+ "{:.0e}".format(lambda_jac_AE) + \
                    '_dx'+"{:.0e}".format(lambda_dx) + \
                    '_dz'+"{:.0e}".format(lambda_dz) + \
                    '_layer'+"{:d}".format(layers) + \
                    f'_AE{AEstr}' + \
                    f'_{AE_activation}' + \
                    f'_{pgfinn_activation}' + \
                    f'_skew{extraD_L}' + \
                    f'_paramDim{param_dim}' + \
                    f'_bs{batch_size}' + \
                    f'_lr{lr:.0e}' + \
                    '_iter'+str(epochs)

    load_path =  problem + \
                '_REC'+"{:.0e}".format(lambda_r_AE) + \
                '_JAC'+ "{:.0e}".format(lambda_jac_AE) + \
                '_dx'+"{:.0e}".format(lambda_dx) + \
                '_dz'+"{:.0e}".format(lambda_dz) + \
                '_layer'+"{:d}".format(layers) + \
                f'_AE{AEstr}' + \
                f'_{AE_activation}' + \
                f'_{pgfinn_activation}' + \
                f'_skew{extraD_L}' + \
                f'_paramDim{param_dim}' + \
                f'_bs{batch_size}' + \
                f'_lr{lr:.0e}' + \
                '_iter'+str(load_epochs)
    
 
    path = args.run_name  if args.run_name else 'DONCKU'  #path for tuning
    # print("Dataset dt is",dataset.dt )
    #--------------------------------------------------------------------------------
    # Create pGFINN
    netS = LNN(latent_dim, extraD_L, layers=layers, width=width, activation=pgfinn_activation, xi_scale=xi_scale, param_dim=param_dim)
    netE = MNN(latent_dim, extraD_M, layers=layers, width=width, activation=pgfinn_activation, xi_scale=xi_scale, param_dim=param_dim)
    net = pGFINN(netS, netE, dataset.dt / iters, order=order, iters=iters, param_dim=param_dim)
    del dataset

    #--------------------------------------------------------------------------------
    # Train and test tLaSDI
    args2 = {
        'latent_dim':latent_dim,
        'net': net,
        'sys_name':'Fracture',
        'output_dir': 'outputs',
        'save_plots': True,
        'criterion': None,
        'optimizer': 'adam',
        'lr': lr,
        'epochs': epochs,
        'AE_name': AE_name,
        'dset_dir': data_dir,
        'example': args.example,
        'channels_damage': args.channels_damage,
        'channels_geom': args.channels_geom,
        'output_dir_AE': 'outputs',
        'save_plots_AE': True,
        'layer_vec_AE': layer_vec_AE,
        'activation_AE': AE_activation,
        'ae_config': ae_config,
        'train_geometry': args.train_geometry,
        'train_film': args.train_film,
        'num_sensor': param_dim,
        'lr_AE': 1e-3,
        'lambda_r_AE': lambda_r_AE,
        'lambda_geom': lambda_geom,
        'lambda_jac_AE': lambda_jac_AE,
        'lambda_dx': lambda_dx,
        'lambda_dz': lambda_dz,
        'miles_lr': miles_lr,
        'gamma_lr': gamma_lr,
        'weight_decay':weight_decay_GFINNs,
        'weight_decay_AE':weight_decay_AE,
        'dropout_AE': dropout_AE,
        'path': path,
        'load_path': load_path,
        'batch_size': batch_size,
        'update_epochs':update_epochs,
        'print_every': print_every,
        'save': True,
        'load': load_model,
        'callback': None,
        'dtype': dtype,
        'device': device,
        'tol': 1e-3,
        'tol2': 2,
        'adaptive': 'reg_max',
        'n_train_max': n_train_max,
        'subset_size_max': 80,
        'trunc_period': trunc_period,
        'rank':rank, 
        'world_size':world_size
    }

    ln.Brain_tLaSDI_pGFINN.Init(**args2)


    ln.Brain_tLaSDI_pGFINN.Run()

    if rank == 0:
        ln.Brain_tLaSDI_pGFINN.Restore()
        ln.Brain_tLaSDI_pGFINN.Output()

    if world_size > 1:
        dist.destroy_process_group()


def launch():
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument('--example', type=int, choices=(2, 3),
                          help='select the fracture dataset and training configuration')
    example = selector.parse_known_args()[0].example

    parser = argparse.ArgumentParser(description='tLaSDI fracture training', allow_abbrev=False)
    parser.add_argument('--example', type=int, choices=(2, 3), required=True,
                        help='select the fracture dataset and training configuration')

    parser.add_argument('--seed', default=0, type=int, help='random seed')

    parser.add_argument('--device', type=str, choices=["gpu", "cpu"], default="gpu",
                        help='deviced used')

    parser.add_argument('--dtype', type=str, choices=["float", "double"], default="float",
                        help='data type used')

    #--------------------------------------------------------------------------------
    # Autoencoder parameters

    parser.add_argument('--latent_dim', type=int, default=5,
                        help='latent space dimension')

    parser.add_argument('--AE_activation', default='relu', type=str,
                        help='activation function for autoencoder')
    ae_group = parser.add_argument_group("Geometry-conditioned autoencoder")
    ae_group.add_argument('--geometry_latent_dim', type=positive_int,
                          default=DEFAULT_AE_CONFIG.geometry_latent_dim,
                          help='geometry latent dimension')
    if example == 2:
        for name in ('damage_encoder_widths', 'damage_decoder_widths',
                     'geometry_encoder_widths', 'geometry_decoder_widths'):
            ae_group.add_argument(f'--{name}', type=positive_int, nargs=5, metavar='CHANNELS',
                                  default=getattr(DEFAULT_AE_CONFIG, name),
                                  help=f'five stage widths for the {name.removesuffix("_widths").replace("_", " ")}')
        activations = ('relu', 'leaky', 'silu', 'gelu')
        ae_group.add_argument('--geometry_encoder_activation', choices=activations,
                              default=DEFAULT_AE_CONFIG.geometry_encoder_activation)
        ae_group.add_argument('--film_hidden_dim', type=positive_int,
                              default=DEFAULT_AE_CONFIG.film_hidden_dim,
                              help='hidden width of each FiLM scale and shift MLP')
        ae_group.add_argument('--film_activation', choices=activations,
                              default=DEFAULT_AE_CONFIG.film_activation)
    ae_group.add_argument('--train_geometry', action='store_true',
                          help='train the geometry encoder and decoder (frozen by default)')
    ae_group.add_argument('--train_film', action='store_true',
                          help='train FiLM layers (frozen by default)')
    
    #--------------------------------------------------------------------------------
    # pGFINN parameters

    parser.add_argument('--param_dim', type=int, default=3,
                        help='dimension of parameterization')
    
    parser.add_argument('--pgfinn_activation', default='tanh', type=str,
                        help='activation function for pGFINN')

    parser.add_argument('--layers', type=int, default=2,  #initial =5 , after tuning=10
                        help='# of layers for pGFINN')

    parser.add_argument('--width', type=int, default=40,  #initial =40, after tuning=30
                        help='width of pGFINN')

    parser.add_argument('--extraD_L', type=int, default=3,
                        help='# of skew-symmetric matrices generated to construct L')
    
    parser.add_argument('--extraD_M', type=int, default=3,
                        help='# of skew-symmetric matrices generated to construct M')

    parser.add_argument('--xi_scale', type=float, default=.3333,
                        help='initialization scale of skew-symmetric matrices of pGFINN')

    parser.add_argument('--order', type=int, default=2,
                        help='time integrator for pGFINN, 1:Euler, 2:RK23, 4:RK45')
    
    #--------------------------------------------------------------------------------
    # Training parameters

    parser.add_argument('--batch_size', default=150, type=int,
                        help='batch size')
    
    parser.add_argument('--load_model', default=False, type=str2bool,
                        help='load previously trained model')

    parser.add_argument('--epochs', type=int, default=20000,
                        help='number of training epochs')
    
    parser.add_argument('--load_epochs', type=int, default=20000,
                        help='number of epochs for loaded network')

    parser.add_argument('--lambda_r_AE', type=float, default=1e1,
                        help='weight for Reconstruction loss')

    parser.add_argument('--lambda_geom', type=float, default=1e-6,
                    help='weight for geometry reconstruction loss')               

    parser.add_argument('--lambda_jac_AE', type=float, default=1e-11, #1e-10,  # 1e-10,
                        help='weight for Jacobian loss')

    parser.add_argument('--lambda_dx', type=float, default= 1e-5,  #1e-5,  #1e-5,
                        help='weight for physical dynamics consistency of Model loss')

    parser.add_argument('--lambda_dz', type=float, default= 1e-6, #1e-6,  #1e-6,
                        help='weight for latent dynamics consistency of Model loss')

    parser.add_argument('--trunc_period', type=int, default=1,
                        help='truncation indices for Jacobian computations') # only consider every 'trunc_period'th index in Jacobian computation
    
    
    parser.add_argument('--lr', default=1e-3, type=float,
                        help='initial learning rate')
    
    parser.add_argument('--miles_lr',  type=int, default=2000,
                        help='learning rate decay frequency')

    parser.add_argument('--gamma_lr', type=float, default=0.99,
                        help='rate of learning rate decay')

    parser.add_argument('--weight_decay_GFINNs', type=float, default=0,
                        help='weight decay rate for pGFINN')
    
    parser.add_argument('--weight_decay_AE', type=float, default=1e-8,
                        help='weight decay rate for AE')
    
    parser.add_argument('--dropout_AE', type=float, default=0.2,
                        help='dropout rate for AE')

    parser.add_argument('--update_epochs', type=int, default=10000000,
                        help='greedy sampling frequency')

    parser.add_argument('--n_train_max', type=int, default=9,
                        help='max number of training samples for adaptive sampling')

    parser.add_argument('--run_name', type=str, default='',
                        help='output run directory name under ./outputs (useful for sweeps)')

    parser.set_defaults(channels_damage=(16, 32, 64, 128),
                        channels_geom=(8, 16, 32, 64))
    if example == 3:
        ae_group.add_argument('--channels_damage', type=positive_int, nargs=4,
                              help='four widths for the archived Example 3 damage network')
        ae_group.add_argument('--channels_geom', type=positive_int, nargs=4,
                              help='four widths for the archived Example 3 geometry network')
        parser.set_defaults(
            geometry_latent_dim=20, param_dim=2, layers=10, width=40,
            extraD_L=9, extraD_M=9, dropout_AE=0.15, weight_decay_AE=1e-9,
            lambda_jac_AE=1e-11, lambda_dx=1e-5, lambda_dz=1e-5, lambda_geom=1e-6,
            batch_size=25, trunc_period=8, epochs=30000,
            run_name='Fix_JH4_Cd16-32-64-128_Cg8-16-32-64_jac1e-11_dx1e-5_dz1e-5',
        )
    
    args = parser.parse_args()
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    ###***For DDP
    if args.device == "gpu":
        world_size = torch.cuda.device_count()
        if world_size == 0:
            parser.error("No GPU is available. Use --device cpu for CPU training.")
    else:
        world_size = 1

    print("world_size =", world_size)

    mp.spawn(
        main,
        args=(world_size, args),
        nprocs=world_size,
        join=True
    )


if __name__ == '__main__':
    launch()