from .. import basic_balancer
from .. import balancers
import torch.nn.functional as F
from CLIP import clip
import torch

import torch.nn as nn
import numpy as np
import json
import os
from layers.router import build_router
from code.benchmarks.vlcs import TeacherModel,VLCSBenchmark
import code.utils.utils as utils

parser = utils.common_argparser()
args, _ = parser.parse_known_args()

specific_parser = VLCSBenchmark.get_arg_parser(parser)
args = specific_parser.parse_args()

teacher = TeacherModel(args) 
router = build_router(num_experts=args.n_expert)
teacher = teacher.to('cuda')
router = router.to('cuda')
teacher.router = router
for module in teacher.modules():
    if hasattr(module, 'router'):
        module.router = router


checkpoint = torch.load("/best_test.pth", map_location='cpu')



if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:

    teacher.load_state_dict(checkpoint['state_dict'])
else:

    teacher.load_state_dict(checkpoint)

teacher.eval()
mse_loss = nn.MSELoss()
task_id_to_index = {'V': 0, 'L': 1, 'C': 2, 'S': 3}
@balancers.register("ourbase_teacher")
class OurBaseBalancer(basic_balancer.BasicBalancer):

    @staticmethod
    def compute_kd_loss(student_logits, teacher_logits, T=1.0):

        student_log_softmax = F.log_softmax(student_logits / T, dim=1)
        teacher_softmax = F.softmax(teacher_logits / T, dim=1)
        return F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean') * (T * T)
    def step_with_model(self, data: torch.Tensor, targets: dict, model: torch.nn.Module, criteria: dict, args, epoch:int,
                        **kwargs) -> None:

        task_label = torch.argmax(kwargs['task_targets'], dim=1)

        if 'grad' in args.arch:
            losses, hrepr = self.compute_losses_task_multidomain(
                data=data, targets=targets,
                task_targets=kwargs['task_targets'], model=model,
                criteria=criteria
            )



        elif 'soft_router' in args.arch:

            losses, hrepr = self.compute_losses_soft_multidomain(
                data=data, targets=targets,
                task_targets=kwargs['task_targets'], model=model,
                criteria=criteria
            )

            for task_id in model.decoders.keys():


                task_idx = task_id_to_index[task_id]
                task_mask = (task_label == task_idx)
                if task_mask.sum() == 0:
                    continue

                task_true_labels = targets[task_mask]

                task_hrepr = hrepr[task_mask]

                if isinstance(model, torch.nn.DataParallel):
                    task_teacher_logits = teacher.module.decoders[task_id](task_hrepr)
                else:
                    task_teacher_logits = teacher.decoders[task_id](task_hrepr)

                if isinstance(model, torch.nn.DataParallel):
                    task_student_logits = model.module.decoders[task_id](task_hrepr)
                else:
                    task_student_logits = model.decoders[task_id](task_hrepr)

                kd_loss = self.compute_kd_loss(task_student_logits, task_teacher_logits)

                losses[task_id] += 0.1 * kd_loss

            if isinstance(model, torch.nn.DataParallel):
                teacher_hrepr, attn_weights, proj_feat, proj_token, scores, teacher_x3 = teacher.module.encoder(data, return_scores=True)
            else:
                teacher_hrepr, attn_weights, proj_feat, proj_token, scores, teacher_x3 = teacher.encoder(data, return_scores=True)

            if isinstance(model, torch.nn.DataParallel):
                hrepr, attn_weights, proj_feat, proj_token, scores, x3 = model.module.encoder(data, return_scores=True)
            else:
                hrepr, attn_weights, proj_feat, proj_token, scores, x3 = model.encoder(data, return_scores=True)

            distill_loss = mse_loss(hrepr, teacher_hrepr)


        else:
            losses, hrepr = self.compute_losses_multidomain(
                data=data, targets=targets,
                task_targets=kwargs['task_targets'], model=model,
                criteria=criteria
            )



        total_loss = sum(losses.values())
        total_loss = total_loss + distill_loss * 0.1
        total_loss.backward()
        self.set_losses(losses)



