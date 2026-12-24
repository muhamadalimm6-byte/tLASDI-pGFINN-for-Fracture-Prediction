import numpy as np
import matplotlib.pyplot as plt

def get_cmap(n, name='tab20'):
    return plt.cm.get_cmap(name, n)
cmap = get_cmap(10)
plt.rcParams["text.usetex"] = False
plt.style.use("default")

def str2bool(v):
    # codes from : https://stackoverflow.com/questions/15008758/parsing-boolean-values-with-argparse

    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
        
#%% Plot Energy, Fixed k, varying T
def plot_Enet_T(k, nline, mu, E_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,1]-k) < 1e-6]
    val_p = mu[idx_p,0]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(E_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"T={val:.2f}", zorder=3)

    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('E', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14, loc='upper right')
    plt.title(f"k={k:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/E_vs_T_k{k:.2f}.png")
    plt.show()
    
#%% Plot Energy, Fixed T, varying k
def plot_Enet_k(T, nline, mu, E_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,0]-T) < 1e-6]
    val_p = mu[idx_p,1]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(E_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"k={val:.2f}", zorder=3)
    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('E', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14)
    plt.title(f"T={T:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/E_vs_k_T{T:.2f}.png")
    plt.show()
    
#%% Plot Energy Rate, Fixed k, varying T
def plot_dEdt_net_T(k, nline, mu, dEdt_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,1]-k) < 1e-6]
    val_p = mu[idx_p,0]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(dEdt_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"T={val:.2f}", zorder=3)
    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('dE/dt', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14)
    plt.title(f"k={k:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/dEdt_vs_T_k{k:.2f}.png")
    plt.show()
    
#%% Plot Energy Rate, Fixed T, varying k
def plot_dEdt_net_k(T, nline, mu, dEdt_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,0]-T) < 1e-6]
    val_p = mu[idx_p,1]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(dEdt_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"k={val:.2f}", zorder=3)
    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('dE/dt', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14)
    plt.title(f"T={T:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/dEdt_vs_k_T{T:.2f}.png")
    plt.show()
    
#%% Plot Entropy, Fixed k, varying T
def plot_Snet_T(k, nline, mu, S_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,1]-k) < 1e-6]
    val_p = mu[idx_p,0]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(S_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"T={val:.2f}", zorder=3)

    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('S', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14, loc='upper right')
    plt.title(f"k={k:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/S_vs_T_k{k:.2f}.png")
    plt.show()
    
#%% Plot Entropy, Fixed T, varying k
def plot_Snet_k(T, nline, mu, S_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,0]-T) < 1e-6]
    val_p = mu[idx_p,1]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(S_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"k={val:.2f}", zorder=3)
    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('S', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14)
    plt.title(f"T={T:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/S_vs_k_T{T:.2f}.png")
    plt.show()
    
#%% Plot Entropy Rate, Fixed k, varying T
def plot_dSdt_net_T(k, nline, mu, dSdt_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,1]-k) < 1e-6]
    val_p = mu[idx_p,0]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(dSdt_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"T={val:.2f}", zorder=3)
    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('dS/dt', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14)
    plt.title(f"k={k:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/dSdt_vs_T_k{k:.2f}.png")
    plt.show()
    
#%% Plot Entropy Rate, Fixed T, varying k
def plot_dSdt_net_k(T, nline, mu, dSdt_net, nt, folder):
    idx_all = np.arange(441)
    idx_p = idx_all[abs(mu[:,0]-T) < 1e-6]
    val_p = mu[idx_p,1]
    print(idx_p.shape, idx_p)
    print(val_p.shape, val_p)
    print(mu[idx_p,:])
    
    idx_p_list = np.linspace(0, idx_p.size-1, nline, dtype=int)
    fig, ax = plt.subplots(figsize=(6,4))
    for i in idx_p_list:
        j = idx_p[i]
        val = val_p[i]
        line, = plt.plot(dSdt_net[j*nt:(j+1)*nt].detach().numpy(), lw=2, label=f"k={val:.2f}", zorder=3)
    plt.xlabel('Steps', fontsize=14)
    plt.ylabel('dS/dt', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(left=0)
    plt.legend(fontsize=14)
    plt.title(f"T={T:.2f}", fontsize=14)
    plt.minorticks_on()
    plt.grid(which='major', color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("./outputs/" + folder + f"/dSdt_vs_k_T{T:.2f}.png")
    plt.show()