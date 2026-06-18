import torch
import numpy as np
import torch.nn.functional as F
import networkx as nx
import scipy.sparse as sp
import scipy.io as sio
import dgl
import random
import os

def sparse_to_tuple(sparse_mx, insert_batch=False):
    """Convert sparse matrix to tuple representation."""
    """Set insert_batch=True if you want to insert a batch dimension."""
    def to_tuple(mx):
        if not sp.isspmatrix_coo(mx):
            mx = mx.tocoo()
        if insert_batch:
            coords = np.vstack((np.zeros(mx.row.shape[0]), mx.row, mx.col)).transpose()
            values = mx.data
            shape = (1,) + mx.shape
        else:
            coords = np.vstack((mx.row, mx.col)).transpose()
            values = mx.data
            shape = mx.shape
        return coords, values, shape

    if isinstance(sparse_mx, list):
        for i in range(len(sparse_mx)):
            sparse_mx[i] = to_tuple(sparse_mx[i])
    else:
        sparse_mx = to_tuple(sparse_mx)

    return sparse_mx

def preprocess_features(features):
    """Row-normalize feature matrix and convert to tuple representation"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features.todense(), sparse_to_tuple(features)

def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

def dense_to_one_hot(labels_dense, num_classes):
    """Convert class labels from scalars to one-hot vectors."""
    num_labels = labels_dense.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes))
    labels_one_hot.flat[index_offset+labels_dense.ravel()] = 1
    return labels_one_hot

def load_mat(dataset, train_rate=0.3, val_rate=0.1):
    """Load .mat dataset."""
    data = sio.loadmat("./dataset/{}.mat".format(dataset))
    label = data['Label'] if ('Label' in data) else data['gnd']
    attr = data['Attributes'] if ('Attributes' in data) else data['X']
    network = data['Network'] if ('Network' in data) else data['A']

    adj = sp.csr_matrix(network)
    feat = sp.lil_matrix(attr)


    ano_labels = np.squeeze(np.array(label))
    if 'str_anomaly_label' in data:
        str_ano_labels = np.squeeze(np.array(data['str_anomaly_label']))
        attr_ano_labels = np.squeeze(np.array(data['attr_anomaly_label']))
    else:
        str_ano_labels = None
        attr_ano_labels = None

    num_node = adj.shape[0]
    num_train = int(num_node * train_rate)
    num_val = int(num_node * val_rate)
    all_idx = list(range(num_node))
    random.shuffle(all_idx)
    idx_train = all_idx[ : num_train]
    idx_val = all_idx[num_train : num_train + num_val]
    idx_test = all_idx[num_train + num_val : ]

    return adj, feat, idx_train, idx_val, idx_test, ano_labels, str_ano_labels, attr_ano_labels

def adj_to_dgl_graph(adj):
    """Convert adjacency matrix to dgl format."""
    nx_graph = nx.from_scipy_sparse_matrix(adj)
    dgl_graph = dgl.DGLGraph(nx_graph)
    return dgl_graph

def generate_rwr_subgraph(dgl_graph, subgraph_size):
    """Generate subgraph with RWR algorithm."""
    all_idx = list(range(dgl_graph.number_of_nodes()))
    reduced_size = subgraph_size - 1
    traces = dgl.contrib.sampling.random_walk_with_restart(dgl_graph, all_idx, restart_prob=1, max_nodes_per_seed=subgraph_size*5)
    subv = []

    for i,trace in enumerate(traces):
        subv.append(torch.unique(torch.cat(trace),sorted=False).tolist())
        retry_time = 0
        while len(subv[i]) < reduced_size:
            cur_trace = dgl.contrib.sampling.random_walk_with_restart(dgl_graph, [i], restart_prob=0.9, max_nodes_per_seed=subgraph_size*5)
            subv[i] = torch.unique(torch.cat(cur_trace[0]),sorted=False).tolist()
            retry_time += 1
            if (len(subv[i]) <= 2) or (retry_time >10):
                subv[i] = (subv[i] * reduced_size)
        subv[i] = subv[i][:reduced_size]
        subv[i].append(i)

    return subv

def set_seed(seed):
    """
    Set random seeds for reproducibility.
    """
    dgl.random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def feature_enhancement(features):
    """
    特征增强模块：添加特征归一化和随机扰动，提高模型鲁棒性
    """
    # 特征归一化
    features = F.normalize(features, p=2, dim=-1)

    # 训练模式下添加微小扰动，增强鲁棒性
    if features.requires_grad:
        noise = torch.randn_like(features) * 0.01
        features = features + noise

    return features

# 线性噪声调度
def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

# 提取时间步相关参数
def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

# 修复Precond类中的forward方法，之前缺少一些变量定义
def fix_precond_forward(self, x, sigma, common_feat=None):
    """修复后的Precond前向传播方法"""
    dtype = torch.float32
    c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
    c_out = sigma / (sigma ** 2 + self.sigma_data ** 2) ** 0.5
    c_in = 1 / (sigma ** 2 + self.sigma_data ** 2) ** 0.5
    
    # 处理sigma为标量或张量的情况
    if sigma.dim() == 0:
        sigma = sigma.unsqueeze(0)
    
    # 确保c_noise正确定义
    c_noise = sigma.log() * 0.25
    
    x_in = c_in * x 
    
    # 调用去噪函数，传递common_feat
    if hasattr(self.denoise_fn, 'forward'):
        if common_feat is not None:
            F_x = self.denoise_fn(x_in.to(dtype), c_noise, common_feat)
        else:
            F_x = self.denoise_fn(x_in.to(dtype), c_noise)
    else:
        # 如果denoise_fn本身就是函数
        if common_feat is not None:
            F_x = self.denoise_fn(x_in.to(dtype), c_noise, common_feat)
        else:
            F_x = self.denoise_fn(x_in.to(dtype), c_noise)

    assert F_x.dtype == dtype
    D_x = c_skip * x + c_out * F_x.to(torch.float32)
    return D_x

# 更新Precond类的forward方法
def update_precond_class():
    """更新Precond类的forward方法"""
    from types import MethodType
    from diffusion_models import Precond
    Precond.forward = MethodType(fix_precond_forward, Precond)

# 动态维度检查和适配函数
def ensure_dimensionality_consistency(*tensors, target_dim=None):
    """确保多个张量具有一致的维度，必要时进行调整
    
    Args:
        *tensors: 要检查的张量列表
        target_dim: 目标维度，如果为None，则使用第一个张量的维度
        
    Returns:
        调整后的张量列表
    """
    if not tensors:
        return []
    
    # 确定目标维度
    if target_dim is None:
        target_dim = tensors[0].dim()
    
    adjusted_tensors = []
    for tensor in tensors:
        current_dim = tensor.dim()
        if current_dim == target_dim:
            adjusted_tensors.append(tensor)
        elif current_dim < target_dim:
            # 在指定位置添加维度
            for _ in range(target_dim - current_dim):
                tensor = tensor.unsqueeze(1)
            adjusted_tensors.append(tensor)
        else:
            # 如果维度过多，尝试降维
            if target_dim == 2 and current_dim == 3 and tensor.shape[1] == 1:
                adjusted_tensors.append(tensor.squeeze(1))
            else:
                # 无法安全降维，保持原样并警告
                print(f"Warning: Tensor has {current_dim} dimensions, target is {target_dim}. Cannot safely reduce dimensions.")
                adjusted_tensors.append(tensor)
    
    return adjusted_tensors

# 计算扩散模型的评估指标
def compute_diffusion_metrics(original, denoised):
    """计算扩散模型的评估指标
    
    Args:
        original: 原始特征
        denoised: 去噪后的特征
        
    Returns:
        包含MSE和余弦相似度的字典
    """
    from torch.nn.functional import mse_loss
    from torch.nn import CosineSimilarity
    
    cos = CosineSimilarity(dim=-1)
    
    # 计算MSE
    mse = mse_loss(original, denoised)
    
    # 计算余弦相似度
    cos_sim = cos(original.view(-1, original.size(-1)), denoised.view(-1, denoised.size(-1))).mean()
    
    return {
        'mse': mse.item(),
        'cosine_similarity': cos_sim.item()
    }

# 生成扩散模型的采样噪声
def generate_diffusion_noise(shape, device='cuda'):
    """生成扩散模型采样所需的初始噪声
    
    Args:
        shape: 噪声的形状
        device: 设备
        
    Returns:
        噪声张量
    """
    return torch.randn(shape, device=device)

# 调整扩散模型参数
def adjust_diffusion_params(params, dataset_size=None):
    """根据数据集大小调整扩散模型参数
    
    Args:
        params: 原始参数字典
        dataset_size: 数据集大小
        
    Returns:
        调整后的参数字典
    """
    adjusted_params = params.copy()
    
    if dataset_size is not None:
        # 根据数据集大小调整批量大小
        if dataset_size < 1000:
            adjusted_params['batch_size'] = min(params['batch_size'], 100)
        elif dataset_size < 5000:
            adjusted_params['batch_size'] = min(params['batch_size'], 200)
        
        # 调整扩散步数
        if dataset_size < 1000:
            adjusted_params['diffusion_steps'] = min(params['diffusion_steps'], 30)
    
    return adjusted_params