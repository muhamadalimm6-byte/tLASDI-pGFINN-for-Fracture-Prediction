from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class AutoEncoderConfig:
    geometry_latent_dim: int = 4
    damage_encoder_widths: tuple[int, ...] = (16, 32, 64, 128, 128)
    damage_decoder_widths: tuple[int, ...] = (128, 64, 32, 16, 8)
    geometry_encoder_widths: tuple[int, ...] = (8, 16, 32, 64, 64)
    geometry_decoder_widths: tuple[int, ...] = (64, 32, 16, 8, 4)
    geometry_encoder_activation: str = "relu"
    film_hidden_dim: int = 32
    film_activation: str = "relu"


DEFAULT_AE_CONFIG = AutoEncoderConfig()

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
    def __init__(self, z_g_dim, num_channels, hidden_dim=32, act="relu"):
        super().__init__()

        self.scale_mlp = nn.Sequential(
            nn.Linear(z_g_dim, hidden_dim),
            get_activation(act),
            nn.Linear(hidden_dim, num_channels)
        )

        self.shift_mlp = nn.Sequential(
            nn.Linear(z_g_dim, hidden_dim),
            get_activation(act),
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
    def __init__(self, in_channels=1, z_d_dim=32, act="relu", dropout=0.0,
                 widths=DEFAULT_AE_CONFIG.damage_encoder_widths):
        super().__init__()
        self.act = get_activation(act)
        self.dropout = nn.Dropout2d(p=dropout)

        c1, c2, c3, c4, c5 = widths
        self.conv1 = nn.Conv2d(in_channels, c1, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)
        self.conv5 = nn.Conv2d(c4, c5, 3, stride=2, padding=1)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c5, z_d_dim)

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
        x = self.dropout(x)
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
    def __init__(self, in_channels=1, z_g_dim=8, act="relu",
                 widths=DEFAULT_AE_CONFIG.geometry_encoder_widths):
        super().__init__()
        self.act = get_activation(act)

        c1, c2, c3, c4, c5 = widths
        self.conv1 = nn.Conv2d(in_channels, c1, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)
        self.conv5 = nn.Conv2d(c4, c5, 3, stride=2, padding=1)

        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(c5, z_g_dim)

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
        x = self.act(self.conv5(x))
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
    def __init__(self, z_g_dim=8, out_channels=1, act="relu",
                 widths=DEFAULT_AE_CONFIG.geometry_decoder_widths):
        super().__init__()
        self.act = get_activation(act)

        # Lift latent vector back to a small feature map
        c1, c2, c3, c4, c5 = widths
        self.fc = nn.Linear(z_g_dim, c1 * 4 * 4)

        # 4x2 -> 8x4
        self.deconv1 = nn.ConvTranspose2d(
            c1, c1, kernel_size=4, stride=2, padding=1
        )

        # 8x4 -> 15x8
        self.deconv2 = nn.ConvTranspose2d(
            c1, c2, kernel_size=3, stride=2, padding=1, output_padding=(0, 0)
        )

        # 15x8 -> 30x15
        self.deconv3 = nn.ConvTranspose2d(
            c2, c3, kernel_size=3, stride=2, padding=1, output_padding=(1, 1)
        )

        # 30x15 -> 60x30
        self.deconv4 = nn.ConvTranspose2d(
            c3, c4, kernel_size=4, stride=2, padding=1
        )

        # 60x30 -> 120x60
        self.deconv5 = nn.ConvTranspose2d(
            c4, c5, kernel_size=4, stride=2, padding=1
        )

        self.out_conv = nn.Conv2d(c5, out_channels, kernel_size=3, padding=1)

    def forward(self, z_g):
        # print("------GEOMETRY DECODER_------")
        # print("input to GeomDec", z_g.shape)
        x = self.fc(z_g)                     # (B, 256*4*2)
        # print("GeomDec, Lift",x.shape)
        x = x.view(-1, self.deconv1.in_channels, 4, 4)
        # print("GeomDec, view",x.shape)
        x = self.act(self.deconv1(x))       # (B, 256, 8, 4)
        # print("GeomDec, deconv1",x.shape)
        x = self.act(self.deconv2(x))       # (B, 128, 15, 8)
        # print("GeomDec, deconv2",x.shape)
        x = self.act(self.deconv3(x))       # (B, 64, 30, 15)
        # print("GeomDec, deconv3",x.shape)
        x = self.act(self.deconv4(x))       # (B, 32, 60, 30)
        # print("GeomDec, deconv4",x.shape)
        x = self.act(self.deconv5(x))       # (B, 16, 120, 60)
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
    def __init__(self, z_d_dim=32, z_g_dim=8, out_channels=1, act="relu", *,
                 widths=DEFAULT_AE_CONFIG.damage_decoder_widths,
                 film_hidden_dim=DEFAULT_AE_CONFIG.film_hidden_dim,
                 film_activation=DEFAULT_AE_CONFIG.film_activation):
        super().__init__()
        self.act = get_activation(act)

        # Lift z_D into initial feature map
        c1, c2, c3, c4, c5 = widths
        self.fc = nn.Linear(z_d_dim, c1 * 4 * 4)

        # Decoder blocks
        self.deconv1 = nn.ConvTranspose2d(c1, c1, kernel_size=4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.deconv3 = nn.ConvTranspose2d(c2, c3, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.deconv4 = nn.ConvTranspose2d(c3, c4, kernel_size=4, stride=2, padding=1)
        self.deconv5 = nn.ConvTranspose2d(c4, c5, kernel_size=4, stride=2, padding=1)

        self.out_conv = nn.Conv2d(c5, out_channels, kernel_size=3, padding=1)

        # FiLM modulators for each decoder stage
        self.film1 = FiLMModulator(z_g_dim, c1, film_hidden_dim, film_activation)
        self.film2 = FiLMModulator(z_g_dim, c2, film_hidden_dim, film_activation)
        self.film3 = FiLMModulator(z_g_dim, c3, film_hidden_dim, film_activation)
        self.film4 = FiLMModulator(z_g_dim, c4, film_hidden_dim, film_activation)
        self.film5 = FiLMModulator(z_g_dim, c5, film_hidden_dim, film_activation)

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
        x = x.view(-1, self.deconv1.in_channels, 4, 4)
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
        dropout=0.0,
        *,
        config: AutoEncoderConfig = DEFAULT_AE_CONFIG,
    ):
        super().__init__()

        self.damage_encoder = DamageEncoder(
            in_channels=damage_in_channels,
            z_d_dim=z_d_dim,
            act=act,
            dropout=dropout,
            widths=config.damage_encoder_widths,
        )

        self.geometry_encoder = GeometryEncoder(
            in_channels=1,
            z_g_dim=z_g_dim,
            act=config.geometry_encoder_activation,
            widths=config.geometry_encoder_widths,
        )

        #new
        self.geometry_decoder = GeometryDecoder(
            z_g_dim=z_g_dim,
            out_channels=1,
            act=act,
            widths=config.geometry_decoder_widths,
        )

        self.damage_decoder = ConditionedDamageDecoder(
            z_d_dim=z_d_dim,
            z_g_dim=z_g_dim,
            out_channels=damage_out_channels,
            act=act,
            widths=config.damage_decoder_widths,
            film_hidden_dim=config.film_hidden_dim,
            film_activation=config.film_activation,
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
        d_img = d_flat.view(-1,3,120,120)
        g_img = g_flat.view(-1,1,120,120)
        dD_dt_img = dD_dt_flat.view(-1,3,120,120)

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


def freeze_geometry_and_film(AE, *, train_geometry=False, train_film=False):

    # Freeze geometry encoder
    for p in AE.geometry_encoder.parameters():
        p.requires_grad_(train_geometry)

    # Freeze geometry decoder
    for p in AE.geometry_decoder.parameters():
        p.requires_grad_(train_geometry)

    # Freeze FiLM layers
    for name, p in AE.damage_decoder.named_parameters():
        if "film" in name:
            p.requires_grad_(train_film)

    print("Geometry encoder and decoder:", "trainable" if train_geometry else "frozen")
    print("FiLM layers:", "trainable" if train_film else "frozen")
