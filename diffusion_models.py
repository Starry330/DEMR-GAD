import torch
import torch.nn as nn
import torch.nn.functional as F

class GCN(nn.Module):
    def __init__(self, in_ft, out_ft, act, dropout, bias=True):
        super(GCN, self).__init__()
        self.fc = nn.Linear(in_ft, out_ft, bias=False)
        self.act = nn.PReLU() if act == 'prelu' else act

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)
        else:
            self.register_parameter('bias', None)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, seq, adj, du, sparse=False):
        seq_fts = self.fc(seq)
        if sparse:
            out = torch.unsqueeze(torch.spmm(adj, torch.squeeze(seq_fts, 0)), 0)
        else:
            out = torch.bmm(adj, seq_fts)
        if self.bias is not None:
            out += self.bias

        return self.act(out)

class GraphConv(nn.Module):
    def __init__(self, input_dim, output_dim, bias=True):
        super(GraphConv, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        # x has shape [batch_size, num_nodes, num_features]
        # adj has shape [batch_size, num_nodes, num_nodes]
        support = torch.matmul(x, self.weight)
        output = torch.bmm(adj, support)
        if self.bias is not None:
            output += self.bias.unsqueeze(0).expand_as(output)
        return output

class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()
    def forward(self, seq):
        return torch.mean(seq, 1)

class MaxReadout(nn.Module):
    def __init__(self):
        super(MaxReadout, self).__init__()
    def forward(self, seq):
        return torch.max(seq, 1).values

class MinReadout(nn.Module):
    def __init__(self):
        super(MinReadout, self).__init__()
    def forward(self, seq):
        return torch.min(seq, 1).values

class WSReadout(nn.Module):
    def __init__(self):
        super(WSReadout, self).__init__()
    def forward(self, seq, query=None):
        if query is None:
            query = torch.mean(seq, dim=1).unsqueeze(1)
        query = query.permute(0, 2, 1)
        feat_dim = seq.size(2)
        sim = torch.matmul(seq, query)
        sim = F.softmax(sim, dim=1)
        sim = sim.repeat(1, 1, feat_dim)
        out = torch.mul(seq, sim)
        out = torch.sum(out, 1)
        return out

class Model(nn.Module):
    def __init__(self, n_in, n_h, readout):
        super(Model, self).__init__()
        self.read_mode = readout
        self.act = nn.ReLU()

        # 1. 共享特征投影 (底层特征提取)
        self.fc = nn.Linear(n_in, n_h*2, bias=False)

        # 2. GCN 编码器
        self.gcn1 = GraphConv(n_h*2, n_h)

        # 3. 解码器
        self.degcn1 = GraphConv(n_h, n_h*2)
        self.fc2 = nn.Linear(n_h * 2, n_in , bias=False)

        if readout == 'max':
            self.read = MaxReadout()
        elif readout == 'min':
            self.read = MinReadout()
        elif readout == 'avg':
            self.read = AvgReadout()
        elif readout == 'weighted_sum':
            self.read = WSReadout()

    def forward(self, seq1, adj, sparse=False):
        x = self.act(self.fc(seq1))
        h_row = self.act(self.gcn1(x, adj))
        h_sub_de_1 = self.act(self.degcn1(h_row, adj))
        h_sub_de_2 = self.act(self.fc2(h_sub_de_1))

        if self.read_mode == 'weighted_sum':
            sub_1_en = self.read(x[:, : -1, :], x[:, -1:, :])
            sub_1_de = self.read(h_sub_de_1[:, : -1, :], h_sub_de_1[:, -1:, :])
            sub_2_de = self.read(h_sub_de_2[:, : -1, :], h_sub_de_2[:, -1:, :])
            sub_en = self.read(seq1[:, : -1, :], seq1[:, -1:, :])
        else:
            sub_1_en = self.read(x[:, : -1, :])
            sub_1_de = self.read(h_sub_de_1[:, : -1, :])
            sub_2_de = self.read(h_sub_de_2[:, : -1, :])
            sub_en = self.read(seq1[:, : -1, :])

        node_1_en = x[:, -1, :]
        node_1_de = h_sub_de_1[:, -1, :]
        node_2_de = h_sub_de_2[:, -1, :]
        node_en = seq1[:, -1, :]

        batch_agg_feat = torch.mean(h_row, dim=1)

        return sub_1_en, node_1_en, sub_1_de, node_1_de, sub_2_de, node_2_de, sub_en, node_en, batch_agg_feat
class DiffusionEnhancedGADMR(nn.Module):
    def __init__(self, n_in, n_h, readout, num_timesteps=500):
        super(DiffusionEnhancedGADMR, self).__init__()
        self.gadmr = Model(n_in, n_h, readout)
        
        self.uncond_diffusion = Precond(
            denoise_fn=MLPDiffusion(d_in=n_h),
            hid_dim=n_h,
            sigma_min=0.002,
            sigma_max=80,
            sigma_data=0.5
        )
        self.cond_diffusion = Precond(
            denoise_fn=MLPDiffusion(d_in=n_h),
            hid_dim=n_h,
            sigma_min=0.002,
            sigma_max=80,
            sigma_data=0.5
        )
        self.diffusion_loss_fn = EDMLoss(hid_dim=n_h)
        self.num_timesteps = num_timesteps
        self.cos = nn.CosineSimilarity(dim=1, eps=1e-6)

    def forward(self, seq1, adj, sparse=False, is_train=True, ablation_mode='none'):
        sub_1_en, node_1_en, sub_1_de, node_1_de, sub_2_de, node_2_de, sub_en, node_en, batch_agg_feat = self.gadmr(seq1, adj, sparse)

        # --- Local Diffusion Logic ---
        # 维度调整
        if node_1_de.dim() == 2 and node_1_en.dim() == 3:
            node_1_de = node_1_de.unsqueeze(1)
        elif node_1_de.dim() == 3 and node_1_en.dim() == 2:
            node_1_en = node_1_en.unsqueeze(1)

        if sub_1_en.dim() == 2 and sub_1_de.dim() == 3:
            sub_1_de = sub_1_de.unsqueeze(1)
        elif sub_1_en.dim() == 3 and sub_1_de.dim() == 2:
            sub_1_en = sub_1_en.unsqueeze(1)

        diffusion_loss = None
        denoised_features = None

        if is_train and self.training:
            if len(sub_1_de.shape) == 2:
                features = sub_1_de
                uncond_loss, _, uncond_recon = self.diffusion_loss_fn(self.uncond_diffusion, features)
                if ablation_mode == 'no_condition':
                    # w/o Condition: only unconditional denoiser
                    diffusion_loss = uncond_loss.mean()
                    denoised_features = uncond_recon
                else:
                    cond_loss, _, cond_recon = self.diffusion_loss_fn(self.cond_diffusion, features, batch_agg_feat)
                    diffusion_loss = (uncond_loss.mean() + cond_loss.mean()) / 2
                    denoised_features = (uncond_recon + cond_recon) / 2
            else:
                batch_size, num_nodes, feat_dim = sub_1_de.shape
                features = sub_1_de.reshape(-1, feat_dim)
                uncond_loss, _, uncond_recon = self.diffusion_loss_fn(self.uncond_diffusion, features)
                if ablation_mode == 'no_condition':
                    # w/o Condition: only unconditional denoiser
                    diffusion_loss = uncond_loss.mean()
                    denoised_features = uncond_recon
                else:
                    expanded_batch_agg_feat = batch_agg_feat.unsqueeze(1).repeat(1, num_nodes, 1).reshape(-1, feat_dim)
                    cond_loss, _, cond_recon = self.diffusion_loss_fn(self.cond_diffusion, features, expanded_batch_agg_feat)
                    diffusion_loss = (uncond_loss.mean() + cond_loss.mean()) / 2
                    denoised_features = (uncond_recon + cond_recon) / 2
                denoised_features = denoised_features.reshape(batch_size, num_nodes, feat_dim)

        return sub_1_en, node_1_en, sub_1_de, node_1_de, sub_2_de, node_2_de, sub_en, node_en, batch_agg_feat, diffusion_loss, denoised_features
    
    def sample_with_guidance(self, features, guidance, num_steps=50, lamda=0.2, ablation_mode='none'):
        device = features.device
        if len(features.shape) == 2:
            batch_size, feat_dim = features.shape
            noise = torch.randn_like(features)
            x = noise
            step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
            sigma_min, sigma_max = 0.002, 80
            rho = 7
            t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (
                    sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
            t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

            with torch.no_grad():
                for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
                    t = torch.full((batch_size,), t_cur, device=device)
                    uncond_denoised = self.uncond_diffusion(x, t)
                    if ablation_mode == 'no_condition':
                        # w/o Condition: only unconditional denoiser
                        denoised = uncond_denoised
                    else:
                        cond_denoised = self.cond_diffusion(x, t, guidance)
                        denoised = (1 + lamda) * uncond_denoised - lamda * cond_denoised
                    d_cur = (x - denoised) / t_cur
                    x = x + (t_next - t_cur) * d_cur
                    if i < num_steps - 1:
                        uncond_denoised_next = self.uncond_diffusion(x, torch.full_like(t, t_next))
                        if ablation_mode == 'no_condition':
                            denoised_next = uncond_denoised_next
                        else:
                            cond_denoised_next = self.cond_diffusion(x, torch.full_like(t, t_next), guidance)
                            denoised_next = (1 + lamda) * uncond_denoised_next - lamda * cond_denoised_next
                        d_prime = (x - denoised_next) / t_next
                        x = x + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
            return x
        else:
            batch_size, num_nodes, feat_dim = features.shape
            noise = torch.randn_like(features)
            x = noise
            step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
            sigma_min, sigma_max = 0.002, 80
            rho = 7
            t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (
                    sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
            t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

            with torch.no_grad():
                for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
                    t = torch.full((batch_size * num_nodes,), t_cur, device=device)
                    x_flat = x.reshape(-1, feat_dim)
                    uncond_denoised = self.uncond_diffusion(x_flat, t)
                    if ablation_mode == 'no_condition':
                        # w/o Condition: only unconditional denoiser
                        denoised = uncond_denoised
                    else:
                        expanded_guidance = guidance.unsqueeze(1).repeat(1, num_nodes, 1).reshape(-1, feat_dim)
                        cond_denoised = self.cond_diffusion(x_flat, t, expanded_guidance)
                        denoised = (1 + lamda) * uncond_denoised - lamda * cond_denoised
                    d_cur = (x_flat - denoised) / t_cur
                    x_flat = x_flat + (t_next - t_cur) * d_cur
                    if i < num_steps - 1:
                        uncond_denoised_next = self.uncond_diffusion(x_flat, torch.full_like(t, t_next))
                        if ablation_mode == 'no_condition':
                            denoised_next = uncond_denoised_next
                        else:
                            cond_denoised_next = self.cond_diffusion(x_flat, torch.full_like(t, t_next), expanded_guidance)
                            denoised_next = (1 + lamda) * uncond_denoised_next - lamda * cond_denoised_next
                        d_prime = (x_flat - denoised_next) / t_next
                        x_flat = x_flat + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
                    x = x_flat.reshape(batch_size, num_nodes, feat_dim)
            return x

class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        if x.dim() > 1:
            if x.size(1) == 1:
                x = x.squeeze(1)
            else:
                x = x[:, 0] if x.size(0) > 0 else x.flatten()
        
        x = x.flatten()
        freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        
        x = x.unsqueeze(1)
        freqs = freqs.unsqueeze(0)
        
        x = x * freqs
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x

class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_t=512):
        super().__init__()
        self.dim_t = dim_t
        self.d_in = d_in
        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )
        self.map_noise = PositionalEmbedding(num_channels=dim_t) 
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t)
        )
        self.feat_proj = nn.Linear(d_in, dim_t)

    def forward(self, x, noise_labels, common_feat=None):
        input_shape = x.shape
        current_input_dim = x.shape[-1]
        
        if hasattr(self, 'proj') and self.proj.in_features != current_input_dim:
            self.proj = nn.Linear(current_input_dim, self.proj.out_features).to(x.device)
        
        if isinstance(noise_labels, torch.Tensor):
            if noise_labels.dim() == 0:
                noise_labels = noise_labels.unsqueeze(0).unsqueeze(0)
            elif noise_labels.dim() == 1:
                noise_labels = noise_labels.unsqueeze(1)
        
        batch_size = x.shape[0]
        
        try:
            emb = self.map_noise(noise_labels)
            if emb.dim() >= 2:
                if emb.shape[0] != batch_size:
                    emb = emb.repeat(batch_size, 1)
                    if emb.shape[0] > batch_size:
                        emb = emb[:batch_size]
        except Exception as e:
            emb = torch.zeros(batch_size, self.dim_t, device=x.device)
        
        emb = self.time_embed(emb)
        
        if x.dim() > 2:
            x_flat = x.reshape(-1, current_input_dim)
        else:
            x_flat = x
        
        x_proj = self.proj(x_flat)
        
        if common_feat is not None:
            try:
                current_feat_dim = common_feat.shape[-1]
                if hasattr(self, 'feat_proj') and self.feat_proj.in_features != current_feat_dim:
                    self.feat_proj = nn.Linear(current_feat_dim, self.feat_proj.out_features).to(common_feat.device)
                
                if common_feat.dim() > 2:
                    common_feat_flat = common_feat.reshape(-1, current_feat_dim)
                else:
                    common_feat_flat = common_feat
                
                if common_feat_flat.shape[0] != x_proj.shape[0]:
                    if common_feat_flat.shape[0] == 1 and x_proj.shape[0] > 1:
                        common_feat_flat = common_feat_flat.repeat(x_proj.shape[0], 1)
                
                feat_emb = self.feat_proj(common_feat_flat)
                x_proj = x_proj + feat_emb
            except Exception as e:
                pass
        
        if emb.dim() < 2:
            emb = emb.unsqueeze(0)
        
        if emb.shape[0] != x_proj.shape[0]:
            emb = emb.repeat(x_proj.shape[0], 1)
            if emb.shape[0] > x_proj.shape[0]:
                emb = emb[:x_proj.shape[0]]
        
        x_proj = x_proj + emb
        output = self.mlp(x_proj)
        
        if output.shape[1] != x_flat.shape[1]:
            if not hasattr(self, 'output_proj'):
                self.output_proj = nn.Linear(output.shape[1], x_flat.shape[1]).to(x.device)
            elif self.output_proj.in_features != output.shape[1] or self.output_proj.out_features != x_flat.shape[1]:
                self.output_proj = nn.Linear(output.shape[1], x_flat.shape[1]).to(x.device)
            output = self.output_proj(output)
        
        return output.reshape(*input_shape)

class Precond(nn.Module):
    def __init__(self, denoise_fn, hid_dim, sigma_min=0, sigma_max=float('inf'), sigma_data=0.5):
        super().__init__()
        self.hid_dim = hid_dim
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x, sigma, common_feat=None):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1)
        dtype = torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        x_in = c_in * x 
        F_x = self.denoise_fn_F(x_in.to(dtype), c_noise.flatten(), common_feat)

        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5, hid_dim=100):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.hid_dim = hid_dim
        self.cos = nn.CosineSimilarity(dim=1, eps=1e-6)

    def __call__(self, denoise_fn, data, common_feat=None):
        rnd_normal = torch.randn(data.shape[0], device=data.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        y = data
        n = torch.randn_like(y) * sigma.unsqueeze(1)
        D_yn = denoise_fn(y + n, sigma, common_feat)

        target = y
        loss = weight.unsqueeze(1) * ((D_yn - target) ** 2)
        reconstruction_errors = (D_yn - target) ** 2   
        score = torch.sqrt(torch.sum(reconstruction_errors, 1))
        return loss, score, D_yn