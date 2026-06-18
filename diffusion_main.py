import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
import random
import os
import argparse
from tqdm import tqdm
from diffusion_models import DiffusionEnhancedGADMR
from diffusion_utils import (
    feature_enhancement,
    generate_rwr_subgraph,
    load_mat,
    adj_to_dgl_graph,
    normalize_adj,
    set_seed,
)


def train_diffusion_gadmr(
    model,
    optimizer,
    scheduler,
    num_epoch,
    nb_nodes,
    dgl_graph,
    batch_num,
    ft_size,
    norm_adj,
    features,
    cos_loss,
    batch_size,
    alpha,
    beta,
    gamma=0.10,
    patience=20,
    subgraph_size=4,
    ablation_mode='none',
):
    best_loss = 1e9
    best_t = 0
    cnt_wait = 0

    enhanced_features = feature_enhancement(features)

    with tqdm(total=num_epoch) as pbar:
        pbar.set_description("Training")
        for epoch in range(num_epoch):
            model.train()
            all_idx = list(range(nb_nodes))
            random.shuffle(all_idx)
            total_loss = 0.0

            # --- Reconstruction & Diffusion Training (Batch Loop) ---
            subgraphs = generate_rwr_subgraph(dgl_graph, subgraph_size)

            for batch_idx in range(batch_num):
                optimizer.zero_grad()
                is_final_batch = batch_idx == (batch_num - 1)
                if not is_final_batch:
                    idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                else:
                    idx = all_idx[batch_idx * batch_size :]

                cur_batch_size = len(idx)

                # GCN 使用归一化邻接矩阵提取子图
                ba = []
                bf = []
                added_adj_zero_row = torch.zeros(
                    (cur_batch_size, 1, subgraph_size)
                ).cuda()
                added_adj_zero_col = torch.zeros(
                    (cur_batch_size, subgraph_size + 1, 1)
                ).cuda()
                added_adj_zero_col[:, -1, :] = 1.0
                added_feat_zero_row = torch.zeros((cur_batch_size, 1, ft_size)).cuda()

                for i in idx:
                    cur_adj = norm_adj[:, subgraphs[i], :][:, :, subgraphs[i]]
                    cur_feat = enhanced_features[:, subgraphs[i], :]
                    ba.append(cur_adj)
                    bf.append(cur_feat)

                ba = torch.cat(ba)
                ba = torch.cat((ba, added_adj_zero_row), dim=1)
                ba = torch.cat((ba, added_adj_zero_col), dim=2)
                bf = torch.cat(bf)
                bf = torch.cat(
                    (bf[:, :-1, :], added_feat_zero_row, bf[:, -1:, :]), dim=1
                )

                # GADMR multi-scale reconstruction
                (
                    sub_1_en,
                    node_1_en,
                    sub_1_de,
                    node_1_de,
                    sub_2_de,
                    node_2_de,
                    sub_en,
                    node_en,
                    batch_agg_feat,
                    diffusion_loss,
                    denoised_features,
                ) = model(bf, ba, is_train=True, ablation_mode=ablation_mode)

                # Multi-scale reconstruction loss
                loss_all = beta * (
                    (1 - alpha) * (1 - cos_loss(sub_1_en, node_1_de))
                    + alpha * (1 - cos_loss(sub_1_de, node_1_en))
                ) + (1 - beta) * (
                    alpha * (1 - cos_loss(sub_2_de, node_en))
                    + (1 - alpha) * (1 - cos_loss(sub_en, node_2_de))
                )

                if diffusion_loss is not None:
                    loss_all = (1 - gamma) * loss_all + gamma * diffusion_loss

                loss = torch.mean(loss_all)
                loss.backward()
                optimizer.step()

                loss_val = loss.detach().cpu().numpy()
                if not is_final_batch:
                    total_loss += loss_val

            # Logging & Scheduler
            mean_loss = (total_loss * batch_size) / nb_nodes
            monitor_loss = mean_loss
            scheduler.step(monitor_loss)

            if monitor_loss < best_loss:
                best_loss = monitor_loss
                best_t = epoch
                cnt_wait = 0
                torch.save(model.state_dict(), "best_diffusion_gadmr_model.pkl")
            else:
                cnt_wait += 1
                if cnt_wait >= patience:
                    pbar.close()
                    print(f"Early stopping at epoch {epoch}")
                    break

            pbar.set_postfix({"Loss": f"{mean_loss:.4f}"})
            pbar.update(1)

    return best_t


def valuation_diffusion_gadmr(
    model,
    optimizer,
    nb_nodes,
    dgl_graph,
    batch_num,
    ft_size,
    norm_adj,
    features,
    cos_loss,
    best_t,
    label,
    batch_size,
    auc_test_rounds,
    alpha,
    beta,
    gamma=0.1,
    diffusion_steps=50,
    lamda=0.2,
    dataset_name="cora",
    subgraph_size=4,
):
    print(f"Loading {best_t}th epoch model")
    model.load_state_dict(torch.load("best_diffusion_gadmr_model.pkl"))

    enhanced_features = feature_enhancement(features)
    enhanced_features = enhanced_features.detach()

    # ==========================================
    # 多轮评估异常分数
    # ==========================================
    multi_round_ano_score = np.zeros((auc_test_rounds, nb_nodes))

    with tqdm(total=auc_test_rounds) as pbar:
        pbar.set_description("Evaluation")
        for round in range(auc_test_rounds):
            model.eval()
            all_idx = list(range(nb_nodes))
            random.shuffle(all_idx)
            subgraphs = generate_rwr_subgraph(dgl_graph, subgraph_size)

            for batch_idx in range(batch_num):
                optimizer.zero_grad()
                is_final_batch = batch_idx == (batch_num - 1)
                if not is_final_batch:
                    idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                else:
                    idx = all_idx[batch_idx * batch_size :]
                cur_batch_size = len(idx)

                ba = []
                bf = []
                added_adj_zero_row = torch.zeros((cur_batch_size, 1, subgraph_size)).cuda()
                added_adj_zero_col = torch.zeros((cur_batch_size, subgraph_size + 1, 1)).cuda()
                added_adj_zero_col[:, -1, :] = 1.0
                added_feat_zero_row = torch.zeros((cur_batch_size, 1, ft_size)).cuda()

                for i in idx:
                    cur_adj = norm_adj[:, subgraphs[i], :][:, :, subgraphs[i]]
                    cur_feat = enhanced_features[:, subgraphs[i], :]
                    ba.append(cur_adj)
                    bf.append(cur_feat)
                ba = torch.cat(ba)
                ba = torch.cat((ba, added_adj_zero_row), dim=1)
                ba = torch.cat((ba, added_adj_zero_col), dim=2)
                bf = torch.cat(bf)
                bf = torch.cat(
                    (bf[:, :-1, :], added_feat_zero_row, bf[:, -1:, :]), dim=1
                )

                with torch.no_grad():
                    (
                        sub_1_en,
                        node_1_en,
                        sub_1_de,
                        node_1_de,
                        sub_2_de,
                        node_2_de,
                        sub_en,
                        node_en,
                        batch_agg_feat,
                        diffusion_loss,
                        denoised_features,
                    ) = model(bf, ba, is_train=False)

                    enhanced_sub_1_de = model.sample_with_guidance(
                        sub_1_de, batch_agg_feat, num_steps=diffusion_steps, lamda=lamda
                    )
                    enhanced_node_1_de = model.sample_with_guidance(
                        node_1_de,
                        batch_agg_feat,
                        num_steps=diffusion_steps,
                        lamda=lamda,
                    )

                    loss_all = beta * (
                        (1 - alpha) * (1 - cos_loss(sub_1_en, enhanced_node_1_de))
                        + alpha * (1 - cos_loss(enhanced_sub_1_de, node_1_en))
                    ) + (1 - beta) * (
                        alpha * (1 - cos_loss(sub_2_de, node_en))
                        + (1 - alpha) * (1 - cos_loss(sub_en, node_2_de))
                    )

                    multi_round_ano_score[round, idx] = loss_all.cpu().numpy()

            pbar.update(1)

    # 取多轮平均
    ano_score_final = np.mean(multi_round_ano_score, axis=0)

    auc = roc_auc_score(label, ano_score_final)
    print(f"AUC: {auc:.6f}")

    # === 保存结果数据 ===
    save_dir = "experiment_results"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    method_name = "DEMR-GAD"

    save_path = os.path.join(save_dir, f"{dataset_name}_{method_name}.npz")
    np.savez(save_path, label=label, score=ano_score_final)
    print(f"Result saved to {save_path}")

    return auc


def train_diffusion_gadmr_with_diff_recon(
    model,
    optimizer,
    scheduler,
    num_epoch,
    nb_nodes,
    dgl_graph,
    batch_num,
    ft_size,
    norm_adj,
    features,
    cos_loss,
    batch_size,
    alpha,
    beta,
    gamma=0.10,
    patience=20,
    subgraph_size=4,
    diff_recon_weight=0.3,
    diff_recon_steps=5,
    lamda=0.2,
):
    """训练函数，支持在训练时加入扩散增强特征的 reconstruction loss"""
    best_loss = 1e9
    best_t = 0
    cnt_wait = 0

    enhanced_features = feature_enhancement(features)

    with tqdm(total=num_epoch) as pbar:
        pbar.set_description("Training (with diff_recon)")
        for epoch in range(num_epoch):
            model.train()
            all_idx = list(range(nb_nodes))
            random.shuffle(all_idx)
            total_loss = 0.0

            # --- Reconstruction & Diffusion Training (Batch Loop) ---
            subgraphs = generate_rwr_subgraph(dgl_graph, subgraph_size)

            for batch_idx in range(batch_num):
                optimizer.zero_grad()
                is_final_batch = batch_idx == (batch_num - 1)
                if not is_final_batch:
                    idx = all_idx[batch_idx * batch_size : (batch_idx + 1) * batch_size]
                else:
                    idx = all_idx[batch_idx * batch_size :]

                cur_batch_size = len(idx)

                # GCN 使用归一化邻接矩阵提取子图
                ba = []
                bf = []
                added_adj_zero_row = torch.zeros(
                    (cur_batch_size, 1, subgraph_size)
                ).cuda()
                added_adj_zero_col = torch.zeros(
                    (cur_batch_size, subgraph_size + 1, 1)
                ).cuda()
                added_adj_zero_col[:, -1, :] = 1.0
                added_feat_zero_row = torch.zeros((cur_batch_size, 1, ft_size)).cuda()

                for i in idx:
                    cur_adj = norm_adj[:, subgraphs[i], :][:, :, subgraphs[i]]
                    cur_feat = enhanced_features[:, subgraphs[i], :]
                    ba.append(cur_adj)
                    bf.append(cur_feat)

                ba = torch.cat(ba)
                ba = torch.cat((ba, added_adj_zero_row), dim=1)
                ba = torch.cat((ba, added_adj_zero_col), dim=2)
                bf = torch.cat(bf)
                bf = torch.cat(
                    (bf[:, :-1, :], added_feat_zero_row, bf[:, -1:, :]), dim=1
                )

                # GADMR multi-scale reconstruction
                (
                    sub_1_en,
                    node_1_en,
                    sub_1_de,
                    node_1_de,
                    sub_2_de,
                    node_2_de,
                    sub_en,
                    node_en,
                    batch_agg_feat,
                    diffusion_loss,
                    denoised_features,
                ) = model(bf, ba, is_train=True)

                # Multi-scale reconstruction loss
                loss_all = beta * (
                    (1 - alpha) * (1 - cos_loss(sub_1_en, node_1_de))
                    + alpha * (1 - cos_loss(sub_1_de, node_1_en))
                ) + (1 - beta) * (
                    alpha * (1 - cos_loss(sub_2_de, node_en))
                    + (1 - alpha) * (1 - cos_loss(sub_en, node_2_de))
                )

                if diffusion_loss is not None:
                    loss_all = (1 - gamma) * loss_all + gamma * diffusion_loss

                # === 【实验组】额外对扩散增强特征计算 reconstruction loss ===
                with torch.no_grad():
                    # 用较少 steps 做扩散增强（节省训练时间）
                    enhanced_sub_1_de = model.sample_with_guidance(
                        sub_1_de.detach(),
                        batch_agg_feat,
                        num_steps=diff_recon_steps,
                        lamda=lamda,
                    )

                # 维度适配
                if enhanced_sub_1_de.dim() == 2 and node_1_en.dim() == 3:
                    enhanced_sub_1_de = enhanced_sub_1_de.unsqueeze(1)
                elif enhanced_sub_1_de.dim() == 3 and node_1_en.dim() == 2:
                    node_1_en_adapted = node_1_en.unsqueeze(1)
                else:
                    node_1_en_adapted = node_1_en

                if enhanced_sub_1_de.dim() == 3 and sub_1_en.dim() == 2:
                    sub_1_en_adapted = sub_1_en.unsqueeze(1)
                else:
                    sub_1_en_adapted = sub_1_en

                # 扩散增强特征的重构损失
                diff_recon_loss = (
                    (1 - alpha) * (1 - cos_loss(sub_1_en_adapted, enhanced_sub_1_de))
                    + alpha * (1 - cos_loss(enhanced_sub_1_de, node_1_en_adapted))
                )
                diff_recon_loss = torch.mean(diff_recon_loss)

                # 加权加入总损失
                loss_all = loss_all + diff_recon_weight * diff_recon_loss

                loss = torch.mean(loss_all)
                loss.backward()
                optimizer.step()

                loss_val = loss.detach().cpu().numpy()
                if not is_final_batch:
                    total_loss += loss_val

            # Logging & Scheduler
            mean_loss = (total_loss * batch_size) / nb_nodes
            monitor_loss = mean_loss
            scheduler.step(monitor_loss)

            if monitor_loss < best_loss:
                best_loss = monitor_loss
                best_t = epoch
                cnt_wait = 0
                torch.save(model.state_dict(), "best_diffusion_gadmr_model.pkl")
            else:
                cnt_wait += 1
                if cnt_wait >= patience:
                    pbar.close()
                    print(f"Early stopping at epoch {epoch}")
                    break

            pbar.set_postfix({"Loss": f"{mean_loss:.4f}"})
            pbar.update(1)

    return best_t


def init_diffusion_gadmr_arch(dataset, readout, weight_decay, param_list, subgraph_size=4):
    (
        lr,
        embedding_dim,
        batch_size,
        auc_test_rounds,
        num_epoch,
        beta,
        alpha,
        gamma,
        diffusion_steps,
        lamda,
    ) = param_list

    # 加载数据
    (
        adj,
        feat,
        idx_train,
        idx_val,
        idx_test,
        ano_labels,
        str_ano_labels,
        attr_ano_labels,
    ) = load_mat(dataset)
    features = feat.todense()
    dgl_graph = adj_to_dgl_graph(adj)
    nb_nodes = features.shape[0]
    ft_size = features.shape[1]
    print(f"Number of nodes: {nb_nodes}")

    # 1. 准备 Normalized Adjacency (Input for GCN)
    norm_adj = normalize_adj(adj)
    norm_adj = (norm_adj + sp.eye(adj.shape[0])).todense()
    norm_adj = torch.FloatTensor(norm_adj[np.newaxis]).cuda()

    features = torch.FloatTensor(features[np.newaxis]).cuda()
    batch_num = nb_nodes // batch_size + 1

    model = DiffusionEnhancedGADMR(
        n_in=ft_size, n_h=embedding_dim, readout=readout
    ).cuda()
    cos_loss = torch.nn.CosineSimilarity().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True, min_lr=1e-6
    )

    best_t = train_diffusion_gadmr(
        model,
        optimizer,
        scheduler,
        num_epoch,
        nb_nodes,
        dgl_graph,
        batch_num,
        ft_size,
        norm_adj,
        features,
        cos_loss,
        batch_size,
        alpha,
        beta,
        gamma,
        patience=15,
        subgraph_size=subgraph_size,
    )

    mean_auc = valuation_diffusion_gadmr(
        model,
        optimizer,
        nb_nodes,
        dgl_graph,
        batch_num,
        ft_size,
        norm_adj,
        features,
        cos_loss,
        best_t,
        ano_labels,
        batch_size,
        auc_test_rounds,
        alpha,
        beta,
        gamma,
        diffusion_steps,
        lamda,
        subgraph_size=subgraph_size,
    )

    print(f"Result AUC: {mean_auc:.4f}")
    return mean_auc


def init_diffusion_gadmr_arch_with_diff_recon(dataset, readout, weight_decay, param_list, subgraph_size=4, diff_recon_weight=0.3, diff_recon_steps=5):
    """初始化并运行带 diff_recon 的实验"""
    (
        lr,
        embedding_dim,
        batch_size,
        auc_test_rounds,
        num_epoch,
        beta,
        alpha,
        gamma,
        diffusion_steps,
        lamda,
    ) = param_list

    # 加载数据
    (
        adj,
        feat,
        idx_train,
        idx_val,
        idx_test,
        ano_labels,
        str_ano_labels,
        attr_ano_labels,
    ) = load_mat(dataset)
    features = feat.todense()
    dgl_graph = adj_to_dgl_graph(adj)
    nb_nodes = features.shape[0]
    ft_size = features.shape[1]
    print(f"Number of nodes: {nb_nodes}")

    # 1. 准备 Normalized Adjacency (Input for GCN)
    norm_adj = normalize_adj(adj)
    norm_adj = (norm_adj + sp.eye(adj.shape[0])).todense()
    norm_adj = torch.FloatTensor(norm_adj[np.newaxis]).cuda()

    features = torch.FloatTensor(features[np.newaxis]).cuda()
    batch_num = nb_nodes // batch_size + 1

    model = DiffusionEnhancedGADMR(
        n_in=ft_size, n_h=embedding_dim, readout=readout
    ).cuda()
    cos_loss = torch.nn.CosineSimilarity().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True, min_lr=1e-6
    )

    best_t = train_diffusion_gadmr_with_diff_recon(
        model,
        optimizer,
        scheduler,
        num_epoch,
        nb_nodes,
        dgl_graph,
        batch_num,
        ft_size,
        norm_adj,
        features,
        cos_loss,
        batch_size,
        alpha,
        beta,
        gamma,
        patience=15,
        subgraph_size=subgraph_size,
        diff_recon_weight=diff_recon_weight,
        diff_recon_steps=diff_recon_steps,
        lamda=lamda,
    )

    mean_auc = valuation_diffusion_gadmr(
        model,
        optimizer,
        nb_nodes,
        dgl_graph,
        batch_num,
        ft_size,
        norm_adj,
        features,
        cos_loss,
        best_t,
        ano_labels,
        batch_size,
        auc_test_rounds,
        alpha,
        beta,
        gamma,
        diffusion_steps,
        lamda,
        subgraph_size=subgraph_size,
    )

    print(f"Result AUC: {mean_auc:.4f}")
    return mean_auc


if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    if torch.cuda.is_available():
        print("Using CUDA!")
    else:
        raise RuntimeError("CUDA is not available!")
    parser = argparse.ArgumentParser(description="DEMR-GAD")
    parser.add_argument("--dataset", type=str, default="pubmed")
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=300)
    parser.add_argument("--auc_test_rounds", type=int, default=50)
    parser.add_argument("--num_epoch", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--readout", type=str, default="avg")
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--diffusion_steps", type=int, default=40)
    parser.add_argument("--lamda", type=float, default=0.2)
    parser.add_argument("--subgraph_size", type=int, default=4)
    args = parser.parse_args()
    print(f"Dataset: {args.dataset}")
    set_seed(args.seed)
    params = (
        args.lr,
        args.embedding_dim,
        args.batch_size,
        args.auc_test_rounds,
        args.num_epoch,
        args.beta,
        args.alpha,
        args.gamma,
        args.diffusion_steps,
        args.lamda,
    )
    init_diffusion_gadmr_arch(args.dataset, args.readout, args.weight_decay, params, subgraph_size=args.subgraph_size)
