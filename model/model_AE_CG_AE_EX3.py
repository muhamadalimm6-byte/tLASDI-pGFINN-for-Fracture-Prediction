from re import A
import torch
import torch.nn as nn
import time
import torch.nn.functional as F
#%% SiLU activation


# =========================================================
# Utility: activation selector
# =========================================================
def get_activation(act_name="relu"):
    if act_name == "relu":
        return nn.ReLU(inplace=True)
    elif act_name == "leaky":
        return nn.LeakyReLU(0.1, inplace=True)
    elif act_name == "silu":
        return nn.SiLU(inplace=True)
    elif act_name == "gelu":
        return nn.GELU()
    else:
        raise ValueError(f"Unknown activation: {act_name}")


# =========================================================
# FiLM layer:
# F'_l = A(z_G) * F_l + B(z_G)
# A and B are small MLPs
# =========================================================
class FiLMModulator(nn.Module):
    def __init__(self, z_g_dim, num_channels, hidden_dim=32):
        super().__init__()

        self.scale_mlp = nn.Sequential(
            nn.Linear(z_g_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_channels)
        )

        self.shift_mlp = nn.Sequential(
            nn.Linear(z_g_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_channels)
        )

    def forward(self, feat, z_g):
        """
        feat: (B, C, H, W)
        z_g : (B, z_g_dim)

        returns:
            modulated_feat: (B, C, H, W)
        """
        # print("-----FIlM ----")
        # print("geometry latent before gamma",z_g.shape)
        gamma = self.scale_mlp(z_g)   # (B, C)
        # print("geometry latent after gamma",gamma.shape)
        beta  = self.shift_mlp(z_g)   # (B, C)
        # print("geometry latent after beta",beta.shape)
        # print("feat is ", feat.shape)

        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta  = beta.unsqueeze(-1).unsqueeze(-1)   # (B, C, 1, 1)

        return gamma * feat + beta


# =========================================================
# Damage Encoder E_D : D_t -> z_D
# Input damage field image
# Example input: (B, 1, 128, 128)
# Output: z_D of shape (B, z_d_dim)
# =========================================================

class DamageEncoder(nn.Module):
    def __init__(self, in_channels=1, z_d_dim=32, act="relu", dropout=0.0,channels_d=[32,64,128,256]):
        super().__init__()
        self.act = get_activation(act)
        self.dropout = nn.Dropout2d(p=dropout)


        self.conv1 = nn.Conv2d(in_channels, channels_d[0], kernel_size=3, stride=2, padding=1)   # 128 -> 64
        self.conv2 = nn.Conv2d(channels_d[0], channels_d[1], kernel_size=3,  stride=2, padding=1)             # 64 -> 32
        self.conv3 = nn.Conv2d(channels_d[1],channels_d[2], kernel_size=3, stride=2, padding=1)            # 32 -> 16
        self.conv4 = nn.Conv2d(channels_d[2], channels_d[3], kernel_size=3, stride=2, padding=1)           # 16 -> 8
        self.conv5 = nn.Conv2d(channels_d[3], channels_d[3], kernel_size=3, stride=2, padding=1)           # 8 -> 4

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels_d[3], z_d_dim)

    def forward(self, x):
        """
        x: (B, 1, H, W), e.g. (B, 1, 128, 128)
        """
        # print("-------------Damage Encoder--------------")
        # print("input to damage encoder", x.shape)
        x = self.act(self.conv1(x))
        # print("conv1",x.shape)
        x = self.act(self.conv2(x))
        # print("conv2",x.shape)
        x = self.act(self.conv3(x))
        x = self.dropout(x)
        # print("conv3",x.shape)
        x = self.act(self.conv4(x))
        x = self.dropout(x)
        # print("conv4",x.shape)
        x = self.act(self.conv5(x))
        # print("conv5",x.shape)
        x = self.pool(x)                      # (B, 256, 1, 1)
        # print("pool",x.shape)
        x = x.view(x.size(0), -1)             # (B, 256)
        # print("view",x.shape)
        z_d = self.fc(x)                      # (B, z_d_dim)
        # print("fc",z_d.shape)
        return z_d

# =========================================================
# class GeometryEncoder(nn.Module)
# =========================================================

class GeometryEncoder(nn.Module):
    def __init__(self, in_channels=1, z_g_dim=8, act="relu", channels_geom=[32,64,128,256]):
        super().__init__()
        self.act = get_activation(act)


        self.conv1 = nn.Conv2d(in_channels, channels_geom[0], 3, stride=2, padding=1)   # 120x60 -> 60x30
        self.conv2 = nn.Conv2d(channels_geom[0], channels_geom[1], 3, stride=2, padding=1)            # 60x30 -> 30x15
        self.conv3 = nn.Conv2d(channels_geom[1], channels_geom[2], 3, stride=2, padding=1)           # 30x15 -> 15x8
        self.conv4 = nn.Conv2d(channels_geom[2], channels_geom[3], 3, stride=2, padding=1)          # 15x8 -> 8x4
        self.conv5 = nn.Conv2d(channels_geom[3], channels_geom[3], 3, stride=2, padding=1)          # 8x4 -> 4x2

        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(channels_geom[3], z_g_dim)
        self.dropout = nn.Dropout2d(p=0.15)

    def forward(self, x):
        # print("----------Geometry Encoder------------")
        # print("input to Geometry Encoder", x.shape)
        x = self.act(self.conv1(x))
        # print("GeomEnc conv1",x.shape)
        x = self.act(self.conv2(x))
        # print("GeomEnc conv2",x.shape)
        x = self.act(self.conv3(x))
        # print("GeomEnc conv3",x.shape)
        x = self.act(self.conv4(x))
        # print("GeomEnc conv4",x.shape)
        x = self.dropout(x)
        x = self.act(self.conv5(x))
        x  = self.dropout(x)
        # print("GeomEnc conv5",x.shape)
        x = self.pool(x)
        # print("GeomEnc pool",x.shape)
        x = x.view(x.size(0), -1)
        # print("GeomEnc view",x.shape)
        out = self.fc(x)
        # print("GeomEnc fc",out.shape)
        return out

# =========================================================
# Geometry Decoder D_G : z_G -> G_hat

# # =========================================================


class GeometryDecoder(nn.Module):
    def __init__(self, z_g_dim=8, out_channels=1, act="relu", channels_geom = [32,64,128,256]):
        super().__init__()
        self.act = get_activation(act)


        # Lift latent vector back to a small feature map
        self.fc = nn.Linear(z_g_dim, channels_geom[3] * 4 * 2)

        # 4x2 -> 8x4
        self.deconv1 = nn.ConvTranspose2d(
          channels_geom[3],channels_geom[2], kernel_size=3, stride=2, padding=1, output_padding=(1,1))


        # 8x4 -> 15x8
        self.deconv2 = nn.ConvTranspose2d(
            channels_geom[2],channels_geom[1] ,kernel_size=3, stride=2, padding=1, output_padding=(1,1)
        )

        # 15x8 -> 30x15
        self.deconv3 = nn.ConvTranspose2d(
            channels_geom[1] ,channels_geom[0] , kernel_size=3, stride=2, padding=1, output_padding=(1, 1)
        )

        # 30x15 -> 60x30
        self.deconv4 = nn.ConvTranspose2d(
          channels_geom[0],channels_geom[0]//2, kernel_size=4, stride=2, padding=1
        )

        # 60x30 -> 120x60
        self.deconv5 = nn.ConvTranspose2d(
            channels_geom[0]//2, 8, kernel_size=4, stride=2, padding=1
        )

        self.out_conv = nn.Conv2d(8, out_channels, kernel_size=3, padding=1)
        self.channels_geom = channels_geom

    def forward(self, z_g):
        # print("------GEOMETRY DECODER_------")
        # print("input to GeomDec", z_g.shape)
        x = self.fc(z_g)                     # (B, 256*4*2)
        # print("GeomDec, Lift",x.shape)
        x = x.view(-1,self.channels_geom[3], 4, 2)           # (B, 256, 4, 2)
        # print("GeomDec, view",x.shape)
        x = self.act(self.deconv1(x))       # (B, 256, 8, 4)
        # print("GeomDec, deconv1",x.shape)
        x = self.act(self.deconv2(x))       # (B, 128, 15, 8)
        # print("GeomDec, deconv2",x.shape)
        x = self.act(self.deconv3(x))       # (B, 64, 30, 15)
        # print("GeomDec, deconv3",x.shape)
        x = self.act(self.deconv4(x))       # (B, 32, 60, 30)
        # print("GeomDec, deconv4",x.shape)
        x = self.act(self.deconv5(x))      # (B, 16, 120, 60)
        # print("GeomDec, deconv5",x.shape)
        g_hat = self.out_conv(x)            # (B, 1, 120, 60)
        # print("GeomDec, out_conv",g_hat.shape)
        return g_hat

# =========================================================
# Conditioned Damage Decoder F : (z_D, z_G) -> D_hat
#
# We first lift z_D to a feature map, then at each layer:
#   F'_l = A_l(z_G) * F_l + B_l(z_G)
#
# Example output: (B, 1, 128, 128)
# =========================================================

class ConditionedDamageDecoder(nn.Module):
    def __init__(self, z_d_dim=32, z_g_dim=8, out_channels=1, act="relu",channels_d=[32,64,128,256]):
        super().__init__()
        self.act = get_activation(act)

        # Lift z_D into initial feature map
        self.fc = nn.Linear(z_d_dim, channels_d[3] * 4* 2)

        # Decoder blocks
        self.deconv1 = nn.ConvTranspose2d(channels_d[3],channels_d[3], kernel_size=3, stride=2, padding=1,output_padding=(1,1))  # 4 -> 8
        self.deconv2 = nn.ConvTranspose2d(channels_d[3], channels_d[2], kernel_size=3, stride=2, padding=1,output_padding=(1,1))  # 8 -> 16
        self.deconv3 = nn.ConvTranspose2d(channels_d[2], channels_d[1], kernel_size=3, stride=2, padding=1,output_padding=(1,1))   # 16 -> 32
        self.deconv4 = nn.ConvTranspose2d(channels_d[1], channels_d[0], kernel_size=4, stride=2, padding=1)    # 32 -> 64
        self.deconv5 = nn.ConvTranspose2d(channels_d[0], channels_d[0]//2, kernel_size=4, stride=2, padding=1)    # 64 -> 128

        self.out_conv = nn.Conv2d(channels_d[0]//2, out_channels, kernel_size=3, padding=1)
        self.channels_d = channels_d
        # FiLM modulators for each decoder stage
        self.film1 = FiLMModulator(z_g_dim=z_g_dim, num_channels=channels_d[3])
        self.film2 = FiLMModulator(z_g_dim=z_g_dim, num_channels=channels_d[2])
        self.film3 = FiLMModulator(z_g_dim=z_g_dim, num_channels=channels_d[1])
        self.film4 = FiLMModulator(z_g_dim=z_g_dim, num_channels=channels_d[0])
        self.film5 = FiLMModulator(z_g_dim=z_g_dim, num_channels=channels_d[0]//2)


    def forward(self, z_d, z_g):
        """
        z_d: (B, z_d_dim)
        z_g: (B, z_g_dim)
        """
        # print("---------------------DAMAGE DECODER---------------------")
        # print("z_d before fc",z_d.shape)
        # print("zg here",z_g.shape)
        x = self.fc(z_d)                     # (B, 256*4*4)
        # print("z_d after fc",x.shape)
        x = x.view(-1, self.channels_d[3], 4, 2)           # (B, 256, 4, 4)
        # print("x after fc and view",x.shape)

        x = self.act(self.deconv1(x))       # (B, 256, 8, 8)
        # print("x after deconv1",x.shape)
        x = self.film1(x, z_g)
        # print("x after film1",x.shape)


        x = self.act(self.deconv2(x))       # (B, 128, 16, 16)
        # print("x after deconv2",x.shape)
        x = self.film2(x, z_g)
        # print("x after film2",x.shape)

        x = self.act(self.deconv3(x))       # (B, 64, 32, 32)
        # print("x after deconv3",x.shape)
        x = self.film3(x, z_g)
        # print("x after film3",x.shape)

        x = self.act(self.deconv4(x))       # (B, 32, 64, 64)
        # print("x after deconv4",x.shape)
        x = self.film4(x, z_g)
        # print("x after film4",x.shape)

        x = self.act(self.deconv5(x))       # (B, 16, 128, 128)
        # print("x after deconv5",x.shape)
        x = self.film5(x, z_g)
        # print("x after film5",x.shape)

        d_hat = self.out_conv(x)            # (B, 1, 128, 128)
        # print("d_hat",d_hat.shape)
        return d_hat


# =========================================================
# Full Model
# Inputs:
#   D_t : damage field at time t
#   G   : geometry parameters [d, hx, hy]
#
# Outputs:
#   D_hat : reconstructed damage field
#   G_hat : reconstructed geometry
#   z_D, z_G
# =========================================================
class AutoEncoder(nn.Module):
    def __init__(
        self,
        damage_in_channels=1,
        damage_out_channels=1,
        z_d_dim=32,
        z_g_dim=8,
        act="relu",
        dropout = 0.0,
        channels_d = [32,64,128,256],
        channels_geom = [32,64,128,256]
    ):
        super().__init__()

        self.damage_encoder = DamageEncoder(
            in_channels=damage_in_channels,
            z_d_dim=z_d_dim,
            act=act,
            dropout=dropout,
            channels_d =channels_d
        )

        self.geometry_encoder = GeometryEncoder(
            in_channels=1,
            z_g_dim=z_g_dim,
            act="relu",
            channels_geom= channels_geom
        )

        #new
        self.geometry_decoder = GeometryDecoder(
            z_g_dim=z_g_dim,
            out_channels=1,
            act=act,
            channels_geom=channels_geom
        )

        self.damage_decoder = ConditionedDamageDecoder(
            z_d_dim=z_d_dim,
            z_g_dim=z_g_dim,
            out_channels=damage_out_channels,
            act=act,
            channels_d= channels_d
        )
    def encode(self, d_t,g):
        z_d= self.damage_encoder(d_t)
        z_g = self.geometry_encoder(g)

        return z_d, z_g

    def decode(self, z_d, z_g):
        d_hat = self.damage_decoder(z_d,z_g)
        return d_hat
    def forward(self, d_t, g):
        """
        d_t: (B, 3, 120, 128)
        g  : (B, 3)
        """
        z_d = self.damage_encoder(d_t)        # (B, z_d_dim)
        # print("z_d",z_d.shape)
        z_g = self.geometry_encoder(g)        # (B, z_g_dim)
        # print("z_g",z_g.shape)

        d_hat = self.damage_decoder(z_d, z_g) # (B, 1, 128, 128)
        g_hat = self.geometry_decoder(z_g)    # (B, 3)

        # print("------Final output------")
        # print("d_hat", d_hat.shape)
        # print("g_hat", g_hat.shape)
        # print("z_d", z_d.shape)
        # print("z_g", z_g.shape)

        return d_hat, g_hat, z_d, z_g

    # def JVP(self, z, x, dz, dx, trunc_period):

    #     dim_z = z.shape[1]

    #     idx_trunc = range(0, dim_z - 1, trunc_period)  # 3 for VC, 10 for BG

    #     def decode_trunc(xx):
    #         xx = self.decode(xx)
    #         return xx[:,idx_trunc]

    #     def jvp_de(xa, dxa):
    #         decode_wrapper = lambda xx: decode_trunc(xx)
    #         J_f_x = torch.autograd.functional.jvp(decode_wrapper, xa, dxa,create_graph=True)
    #         J_f_x_v = J_f_x[1]
    #         J_f_x = None
    #         return J_f_x_v

    #     def jvp_en(za, dza):
    #         encode_wrapper = lambda zz: self.encode(zz)
    #         J_f_x = torch.autograd.functional.jvp(encode_wrapper, za, dza,create_graph=True)
    #         J_f_x_v = J_f_x[1]
    #         J_f_x = None
    #         return J_f_x_v

    #     J_dV = jvp_de(x, dx)
    #     J_eV = jvp_en(z, dz)
    #     J_edV = jvp_de(x, J_eV)

    #     return J_edV, J_eV, J_dV, idx_trunc

    def JVP(self, d_flat, g_flat, z_d, dz_d, dD_dt_flat, trunc_period):
        dim_D = d_flat.shape[1]
        idx_trunc = range(0, dim_D, trunc_period)

        #Reshape flat fields
        d_img = d_flat.view(-1,3,128,64)
        g_img = g_flat.view(-1,1,128,64)
        dD_dt_img = dD_dt_flat.view(-1,3,128,64)

        #Since the geometry does  not change with time, fix it
        with torch.no_grad():
            z_g_fixed = self.geometry_encoder(g_img)

        # Part 1: Encoder JVP
        def encode_damage_only(damage_img):
            z_d_out=self.damage_encoder(damage_img)
            return z_d_out

        J_eV = torch.autograd.functional.jvp(
          encode_damage_only,
          d_img,
          dD_dt_img,
          create_graph=True
        )[1]

        # Part2:Decoder JVP with geometry latent fixed
        def decode_damage_only(z_d_in):
            d_hat = self.damage_decoder(z_d_in, z_g_fixed)
            d_hat_flat = d_hat.view(d_hat.size(0),-1)
            return d_hat_flat[:, idx_trunc]

        J_dV = torch.autograd.functional.jvp(
            decode_damage_only,
            z_d,
            dz_d,
            create_graph=True
        )[1]

        # Part3: Decoder of Encoder -JVP:
        J_edV = torch.autograd.functional.jvp(
          decode_damage_only,
          z_d,
          J_eV,
          create_graph=True,
        )[1]



        return J_edV, J_eV, J_dV, idx_trunc
