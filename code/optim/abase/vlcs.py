from .. import basic_balancer
from .. import balancers
import torch.nn.functional as F
from CLIP import clip
import torch

import torch.nn as nn
# from sklearn.manifold import TSNE
from dist_zoo.RKD import RKDLoss
from dist_zoo.AB import ABLoss
from dist_zoo.AT import Attention
from dist_zoo.FitNet import HintLoss
from dist_zoo.CC import Correlation
from dist_zoo.SP import Similarity
from dist_zoo.FSP import FSP
from dist_zoo.FT import FactorTransfer
from dist_zoo.KDSVD import KDSVD
from dist_zoo.VID import VIDLoss
from dist_zoo.NST import NSTLoss
from dist_zoo.PKT import PKT

import numpy as np
import json
import os
def extract_task_gradient(model, task_loss, param_filter):
   
    model.zero_grad(set_to_none=True)

    task_loss.backward(retain_graph=True)

    grad_list = []

    for name, param in model.named_parameters():
        if param_filter(name, param):
            if param.grad is not None:

                grad_flat = param.grad.detach().cpu().numpy().flatten()
                grad_list.append(grad_flat)


    task_grad = np.concatenate(grad_list) if grad_list else np.array([])
    return task_grad


def compute_gradient_conflict(task_grad_dict):

    task_ids = sorted(list(task_grad_dict.keys())) 
    n_tasks = len(task_ids)
    if n_tasks < 2:
        return {
            "avg_cos_sim": 1.0,
            "conflict_score": 0.0,
            "cos_sim": {},
            "grad_norm": {tid: np.linalg.norm(grad) for tid, grad in task_grad_dict.items()}
        }


    cos_sim_dict = {}
    cos_sim_list = []
    for i in range(n_tasks):
        for j in range(i + 1, n_tasks):
            tid1, tid2 = task_ids[i], task_ids[j]
            grad1, grad2 = task_grad_dict[tid1], task_grad_dict[tid2]

            norm1 = np.linalg.norm(grad1)
            norm2 = np.linalg.norm(grad2)
            if norm1 == 0 or norm2 == 0:
                cos_sim = 0.0
            else:
                cos_sim = np.dot(grad1, grad2) / (norm1 * norm2)

            cos_sim_key = f"{tid1}-{tid2}"  
            cos_sim_dict[cos_sim_key] = cos_sim
            # print(f"{tid1}, {tid2}: {cos_sim:.4f}")
            cos_sim_list.append(cos_sim)


    avg_cos_sim = np.mean(cos_sim_list)
    conflict_score = 1.0 - avg_cos_sim

    grad_norm_dict = {tid: np.linalg.norm(grad) for tid, grad in task_grad_dict.items()}

    return {
        "avg_cos_sim": float(avg_cos_sim),
        "conflict_score": float(conflict_score),
        "cos_sim": cos_sim_dict,
        "grad_norm": grad_norm_dict
    }
class ClipTeacherModel(torch.nn.Module):


    def __init__(self, device='cuda', model_name='ViT-B/16'):
        super().__init__()
        self.device = device
        self.model, _ = clip.load(model_name, device=device)
        self.class_names = ["bird", "car", "chair", "dog", "person"]
        self.text_inputs = torch.cat([
            clip.tokenize(f"a photo of a {c}") for c in self.class_names
        ]).to(device)
        self.model = self.model.float()
        self.model.eval() 


        self.hooks = []
        self.intermediate_features = {}
        self.register_layers([8,9,10,11])
    def _get_hook(self, name):
        def hook(module, input, output):
            if name == "vit_layer10" or name == "vit_layer11":
                self.intermediate_features[name] = output[0].transpose(0, 1).detach()
            else:
                self.intermediate_features[name] = output.transpose(0,1).detach()
        return hook
    def register_layers(self, layers):

        # for h in self.hooks:
        #     h.remove()
        for idx in layers:
            # print(f"register layer {idx}")
            layer = self.model.visual.transformer.resblocks[idx]
            self.hooks.append(layer.register_forward_hook(self._get_hook(f"vit_layer{idx}")))








    def forward(self, images):
        images = images
        with torch.no_grad():
    
            image_features, attn_weights, cls_token, feats = self.model.encode_image(images)

            # image_features, x1, x2, x3, x4 = self.model.encode_image(images)
            text_features = self.model.encode_text(self.text_inputs)


            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            logit_scale = self.model.logit_scale.exp()
            logits = logit_scale * image_features @ text_features.t()

            return logits, attn_weights, cls_token, feats



def compute_cka(feat1, feat2):
    x = feat1.view(feat1.size(0), -1)
    y = feat2.view(feat2.size(0), -1)
    def center(m):
        gram = m @ m.t()
        n = gram.shape[0]
        unit = torch.ones([n, n], device=gram.device) / n
        H = torch.eye(n, device=gram.device) - unit
        return H @ gram @ H

    K = center(x)
    L = center(y)
    hsic = torch.sum(K * L)
    varK = torch.sqrt(torch.sum(K * K))
    varL = torch.sqrt(torch.sum(L * L))
    return hsic / (varK * varL + 1e-6)


def compute_rbf_kernel(X, sigma=None):


    dist_sq = torch.cdist(X, X, p=2) ** 2

    if sigma is None:
   
        median_dist_sq = torch.median(dist_sq)
        sigma = torch.sqrt(median_dist_sq)


    K = torch.exp(-dist_sq / (2 * sigma ** 2))
    return K


def center_kernel(K):
 
    n = K.shape[0]
    unit = torch.ones([n, n], device=K.device) / n
    I = torch.eye(n, device=K.device)
    H = I - unit
    return torch.matmul(torch.matmul(H, K), H)


def compute_hsic(K, L):

    Kc = center_kernel(K)
    Lc = center_kernel(L)

    return (Kc * Lc).sum()


def rbf_cka(X, Y):

    K = compute_rbf_kernel(X)
    L = compute_rbf_kernel(Y)

    hsic_kl = compute_hsic(K, L)
    hsic_kk = compute_hsic(K, K)
    hsic_ll = compute_hsic(L, L)

    return hsic_kl / (torch.sqrt(hsic_kk) * torch.sqrt(hsic_ll))
def compute_rbf_kernel(X, sigma=None):

    dist_sq = torch.cdist(X, X, p=2) ** 2


    if sigma is None:
    
        median_dist_sq = torch.median(dist_sq)
        sigma = torch.sqrt(median_dist_sq)


    K = torch.exp(-dist_sq / (2 * sigma ** 2))
    return K


def center_kernel(K):

    n = K.shape[0]
    unit = torch.ones([n, n], device=K.device) / n
    I = torch.eye(n, device=K.device)
    H = I - unit
    return torch.matmul(torch.matmul(H, K), H)


def compute_hsic(K, L):

    Kc = center_kernel(K)
    Lc = center_kernel(L)

    return (Kc * Lc).sum()


def rbf_cka(X, Y):

    K = compute_rbf_kernel(X)
    L = compute_rbf_kernel(Y)

    hsic_kl = compute_hsic(K, L)
    hsic_kk = compute_hsic(K, K)
    hsic_ll = compute_hsic(L, L)

    return hsic_kl / (torch.sqrt(hsic_kk) * torch.sqrt(hsic_ll))
@balancers.register("ourbase_vlcs")
class OurBaseBalancer(basic_balancer.BasicBalancer):
    def __init__(self, compute_stats=False):
        super().__init__(compute_stats)
        self.teacher_model = None  
        self.kd_weight = 1.0 
        self.feat_weight = 0.5  

        self.task_id_to_index = {'V': 0, 'L': 1, 'C': 2, 'S': 3}
        self.teacher_model = None
        self.mse_criterion = nn.MSELoss()
        self.proj = nn.Conv2d(1024, 768, 1).to('cuda')

    def setup_teacher(self, device='cuda'):

        if self.teacher_model is None:
            self.teacher_model = ClipTeacherModel(device=device)
            print("CLIP teacher model initialized")

    @staticmethod
    def compute_kd_loss(student_logits, teacher_logits, T=1.0):

        student_log_softmax = F.log_softmax(student_logits / T, dim=1)
        teacher_softmax = F.softmax(teacher_logits / T, dim=1)
        return F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean') * (T * T)



    def step_with_model(self, data: torch.Tensor, targets: dict, model: torch.nn.Module, criteria: dict, args, epoch:int,
                        **kwargs) -> None:

        if not hasattr(self, 'teacher_model') or self.teacher_model is None:
            self.setup_teacher(device=data.device)

        with torch.no_grad():
            # teacher_logits = self.teacher_model(data)
            teacher_logits, tea_attn_weights, tea_token, tea_feat = self.teacher_model(data)
            # teacher_logits, tea_x1, tea_x2, tea_x3, tea_x4 = self.teacher_model(data, return_features=False)

        task_label = torch.argmax(kwargs['task_targets'], dim=1)



        if 'grad' in args.arch:
            losses, hrepr = self.compute_losses_task_multidomain(
                data=data, targets=targets,
                task_targets=kwargs['task_targets'], model=model,
                criteria=criteria
            )


            for task_id in model.decoders.keys():

                task_idx = self.task_id_to_index[task_id]
                task_mask = (task_label == task_idx)
                if task_mask.sum() == 0:
                    continue


                task_data = data[task_mask]
                task_teacher_logits = teacher_logits[task_mask]


                if isinstance(model, torch.nn.DataParallel):
                    task_hrepr = model.module.encoder(task_data, task_label=kwargs['task_targets'][task_mask])
                else:
                    task_hrepr = model.encoder(task_data, task_label=kwargs['task_targets'][task_mask])

    
                avgpool = torch.nn.AdaptiveAvgPool2d((1, 1))
                task_hrepr = avgpool(task_hrepr)  
                task_hrepr = task_hrepr.view(task_hrepr.size(0), -1) 


                if isinstance(model, torch.nn.DataParallel):
                    task_student_logits = model.module.decoders[task_id](task_hrepr)
                else:
                    task_student_logits = model.decoders[task_id](task_hrepr)

           
                kd_loss = self.compute_kd_loss(task_student_logits, task_teacher_logits)
                losses[task_id] += self.kd_weight * kd_loss

        elif 'soft_router' in args.arch:


            losses, hrepr = self.compute_losses_soft_multidomain(
                data=data, targets=targets,
                task_targets=kwargs['task_targets'], model=model,
                criteria=criteria
            )


            for task_id in model.decoders.keys():

    
                task_idx = self.task_id_to_index[task_id]
                task_mask = (task_label == task_idx)
                if task_mask.sum() == 0:
                    continue
       
                task_true_labels = targets[task_mask]
     
                task_hrepr = hrepr[task_mask]
                task_teacher_logits = teacher_logits[task_mask]

               
                if isinstance(model, torch.nn.DataParallel):
                    task_student_logits = model.module.decoders[task_id](task_hrepr)
                else:
                    task_student_logits = model.decoders[task_id](task_hrepr)
                kd_loss = self.compute_kd_loss(task_student_logits, task_teacher_logits)

   
            if isinstance(model, torch.nn.DataParallel):
                hrepr, attn_weights, proj_feat, proj_token, scores, x3 = model.module.encoder(data, return_scores=True)
            else:
                hrepr, attn_weights, proj_feat, proj_token, scores, x3 = model.encoder(data, return_scores=True)


            
            pca_loss =  0.2 * self.mse_criterion(attn_weights[0],tea_attn_weights[2][:,1:,1:].detach())+0.05 * self.mse_criterion(attn_weights[1],tea_attn_weights[3][:,1:,1:].detach())
            gl_loss = self.mse_criterion(proj_token,tea_token.detach()) +  1.0 * self.mse_criterion(proj_feat,tea_feat.detach())


        
            # x3 = self.proj(x3)
            # tea_feat = tea_feat.transpose(1, 2).reshape(tea_feat.shape[0], 768, 14, 14)
            # PKT
            # pkt = PKT()
            # pkt_loss = pkt(x3, tea_feat.detach())
            # KDSVD
            # kdsvd = KDSVD()
            # kdsvd_loss = kdsvd(x3, tea_feat.detach())
            # FSP

            # fsp = FSP()
            # fsp_loss = fsp(x3, tea_feat.detach())
            # FT
            # ft = FactorTransfer()
            # ft_loss = ft(x3, tea_feat.detach())
            # VID
            # vid = VIDLoss()
            # vid_loss = vid(x3, tea_feat.detach())
            # NST
            # nst = NSTLoss()
            # nst_loss = nst(x3, tea_feat.detach())
            # SP
            # sp = Similarity()
            # sp_loss = sp(x3, tea_feat.detach())
            # AT
            # at = Attention()
            # at_loss = at(x3, tea_feat.detach())
            # print("at loss", at_loss)
            # AB
            # ab = ABLoss(len(x3[1:-1]))
            # ab_loss = ab(x3, tea_feat.detach())
            # CC
            # cc = Correlation()
            # cc_loss = cc(x3, tea_feat.detach())
            # FitNet
            # fitnet = HintLoss()
            # fitnet_loss = fitnet(x3, tea_feat.detach())
            # print("fitnet_loss", fitnet_loss)
            # RKD
            # rkd = RKDLoss()
            # rkd_loss = rkd(x3, tea_feat.detach())
            # print("rkd loss", rkd_loss)

            # print("shape:", tea_token.shape) #[32,768]


        else:
            losses, hrepr = self.compute_losses_multidomain(
                data=data, targets=targets,
                task_targets=kwargs['task_targets'], model=model,
                criteria=criteria
            )

  

            if isinstance(model, torch.nn.DataParallel):
           
                _, attn_weights, proj_feat, proj_token = model.module.encoder(data)
             
                # _, x1, x2, x3, x4 = model.module.encoder(data)
            else:

                _, attn_weights, proj_feat, proj_token = model.encoder(data)

                # _, stu_x1, stu_x2, stu_x3, stu_x4 = model.encoder(data)
            # print("attn_weights[0]:",attn_weights[0].shape)
            # print("tea_attn_weights[2][:,1:,1:]:", tea_attn_weights[2][:,1:,1:].shape)
            # print("attn_weights[1]:", attn_weights[1].shape)
            # print("tea_attn_weights[3][:,1:,1:]:", tea_attn_weights[3][:, 1:, 1:].shape)
            # print("proj_token:", proj_token.shape)
            # print("tea_token:", tea_token.shape)
            # print("proj_feat:", proj_feat.shape)
            # print("tea_feat:", tea_feat.shape)
            # pca_loss =  0.2 * self.mse_criterion(attn_weights[0],tea_attn_weights[2][:,1:,1:].detach())+0.05 * self.mse_criterion(attn_weights[1],tea_attn_weights[3][:,1:,1:].detach())
            # gl_loss = self.mse_criterion(proj_token,tea_token.detach()) +  1.0 * self.mse_criterion(proj_feat,tea_feat.detach())
            # feat_loss = self.mse_criterion(stu_x1, tea_x1)
            # print("feat_loss:", feat_loss)




        total_loss = sum(losses.values())

        total_loss.backward()
        self.set_losses(losses)




