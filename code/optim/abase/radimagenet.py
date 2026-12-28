import torch
import torch.nn.functional as F
from CLIP import clip
import torch.nn as nn
from .. import basic_balancer
from .. import balancers


class ClipTeacherModel(torch.nn.Module):

    def __init__(self, device='cuda', model_name='ViT-B/16',finetuned_path='/home/zjl/code/MoLA/finetuned_clip/best_clip_teacher.pth'):
        super().__init__()
        self.device = device
        self.model, _ = clip.load(model_name, device=device)
        if finetuned_path is not None:
            checkpoint = torch.load(finetuned_path,map_location=device)
            self.load_state_dict(checkpoint['model_state_dict'])

        self.class_names = [
       
            "a medical image of Airspace opacity",
            "a medical image of Bronchiectasis",
            "a medical image of Nodule",
            "a medical image of Parenchyma destruction",
            "a medical image of interstitial lung disease",
            "a medical image of normal lung parenchyma",
       
            "a medical image of abnormal entire organ",
            "a medical image of adrenal pathology",
            "a medical image of arterial pathology",
            "a medical image of ascites",
            "a medical image of bil dil",
            "a medical image of bladder pathology",
            "a medical image of bowel abnormality",
            "a medical image of bowel inflammation",
            "a medical image of bowel mass",
            "a medical image of degenerative changes",
            "a medical image of dilated urinary tract",
            "a medical image of fat containing tumor",
            "a medical image of gallbladder pathology",
            "a medical image of gallstone",
            "a medical image of intraperitoneal mass",
            "a medical image of liver lesion",
            "a medical image of normal abdominal organs",
            "a medical image of osseous neoplasm",
            "a medical image of ovarian pathology",
            "a medical image of pancreatic lesion",
            "a medical image of post op",
            "a medical image of prostate lesion",
            "a medical image of renal lesion",
            "a medical image of soft tissue collection",
            "a medical image of soft tissue mass",
            "a medical image of splenic lesion",
            "a medical image of urolithiasis",
            "a medical image of uterine pathology",
   
            "a medical image of normal thyroid gland",
            "a medical image of normal thyroid nodule",
 
            "a medical image of normal aorta",
            "a medical image of normal bladder",
            "a medical image of normal cbd",
            "a medical image of normal fibroid",
            "a medical image of normal gb",
            "a medical image of normal ivc",
            "a medical image of normal kidney",
            "a medical image of normal liver",
            "a medical image of normal ovary",
            "a medical image of normal pancreas",
            "a medical image of normal portal vein",
            "a medical image of normal spleen",
            "a medical image of normal uterus",
 
            "a medical image of acl pathology",
            "a medical image of bone inflammation",
            "a medical image of chondral abnormality",
            "a medical image of fcl pathology",
            "a medical image of fracture",
            "a medical image of hematoma",
            "a medical image of intra",
            "a medical image of mcl pathology",
            "a medical image of meniscal abnormality",
            "a medical image of muscle strain",
            "a medical image of normal knee",
            "a medical image of patella pathology",
            "a medical image of pcl pathology",
            "a medical image of post operative acl",
            "a medical image of quad pathology",
            "a medical image of soft tissue edema",
            "a medical image of soft tissue fluid collection",
            "a medical image of soft tissue mass",

            "a medical image of acj oa",
            "a medical image of biceps pathology",
            "a medical image of ca++ tendinosis",
            "a medical image of ghj oa",
            "a medical image of infraspinatus pathology",
            "a medical image of labral pathology",
            "a medical image of marrow inflammation",
            "a medical image of normal shoulder",
            "a medical image of osseous lesion",
            "a medical image of post op shoulder",
            "a medical image of soft tissue edema shoulder",
            "a medical image of soft tissue fluid shoulder",
            "a medical image of subscapularis pathology",
            "a medical image of supraspinatus pathology",

            "a medical image of cord pathology",
            "a medical image of cystic lesions",
            "a medical image of disc pathology",
            "a medical image of dural epidural abn",
            "a medical image of facet arthropathy",
            "a medical image of foraminal pathlogy",
            "a medical image of normal spine",
            "a medical image of osseous abn",
            "a medical image of scoliosis",

            "a medical image of Plantar plate tear",
            "a medical image of achilles pathology",
            "a medical image of atfl pathology",
            "a medical image of bone inflammation af",
            "a medical image of cfl pathology",
            "a medical image of chondral abnormality af",
            "a medical image of coalition",
            "a medical image of deltoid pathology",
            "a medical image of extensor pathology",
            "a medical image of fat containing tumor af",
            "a medical image of flexor pathology",
            "a medical image of hematoma af",
            "a medical image of intra af",
            "a medical image of lisfranc pathology",
            "a medical image of normal af",
            "a medical image of osseous disruption",
            "a medical image of osseous neoplasm af",
            "a medical image of peroneal pathology",
            "a medical image of plantar fascia pathology",
            "a medical image of post op af",
            "a medical image of soft tissue edema af",
            "a medical image of soft tissue fluid af",
            "a medical image of soft tissue mass af",
            "a medical image of spring ligament injury",
            "a medical image of syndesmosis pathology",

            "a medical image of adrenal pathology mriabd",
            "a medical image of arterial pathology mriabd",
            "a medical image of ascites mriabd",
            "a medical image of bil dil mriabd",
            "a medical image of bladder pathology mriabd",
            "a medical image of bowel abnormality mriabd",
            "a medical image of bowel inflammation mriabd",
            "a medical image of bowel mass mriabd",
            "a medical image of degenerative changes mriabd",
            "a medical image of dilated urinary tract mriabd",
            "a medical image of enlarged organ mriabd",
            "a medical image of gallbladder pathology mriabd",
            "a medical image of intraperitoneal mass mriabd",
            "a medical image of liver disease",
            "a medical image of liver lesion mriabd",
            "a medical image of marrow abn",
            "a medical image of normal mriabd",
            "a medical image of osseous neoplasm mriabd",
            "a medical image of ovarian pathology mriabd",
            "a medical image of pancreatic lesion mriabd",
            "a medical image of prostate lesion mriabd",
            "a medical image of renal lesion mriabd",
            "a medical image of soft tissue collection mriabd",
            "a medical image of soft tissue mass mriabd",
            "a medical image of splenic lesion mriabd",
            "a medical image of uterine pathology mriabd",

            "a medical image of acute infarct",
            "a medical image of arteriovenous anomaly",
            "a medical image of chronic infarct",
            "a medical image of edema brain",
            "a medical image of extra brain",
            "a medical image of focal flair hyper",
            "a medical image of intra brain",
            "a medical image of normal brain",
            "a medical image of pituatary lesion",
            "a medical image of white matter changes",

            "a medical image of abductor pathology",
            "a medical image of capsular pathology",
            "a medical image of chondral pathology hip",
            "a medical image of hamstring pathology",
            "a medical image of hematoma hip",
            "a medical image of labral pathology hip",
            "a medical image of marrow inflammation hip",
            "a medical image of normal hip",
            "a medical image of osseous disruption hip",
            "a medical image of osseous lesion hip",
            "a medical image of post op hip",
            "a medical image of soft tissue edema hip",
            "a medical image of soft tissue fluid hip",
            "a medical image of soft tissue mass hip"
        ]
        self.text_inputs = torch.cat([clip.tokenize(p) for p in self.class_names]).to(device)
        self.model = self.model.float()
        self.model.eval()


    def forward(self, images):
        with torch.no_grad():
            try:
                image_features, attn_weights, cls_token, feats = self.model.encode_image(images)
            except:
                image_features = self.model.encode_image(images)
                attn_weights, cls_token, feats = None, None, None
            text_features = self.model.encode_text(self.text_inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            logit_scale = self.model.logit_scale.exp()
            logits = logit_scale * image_features @ text_features.t() 
        return logits, attn_weights, cls_token, feats


@balancers.register("ourbase_radimagenet")
class OurBaseBalancer(basic_balancer.BasicBalancer):
    def __init__(self, compute_stats=False):
        super().__init__(compute_stats)

        self.task_to_class_ranges = {
            0: list(range(0,6)),    
            1: list(range(6,34)),   
            2: list(range(34,36)),  
            3: list(range(36,49)),  
            4: list(range(49,67)),  
            5: list(range(67,81)),  
            6: list(range(81,90)),  
            7: list(range(90,115)), 
            8: list(range(115,141)),
            9: list(range(141,151)),
            10: list(range(151,165))
        }

        self.teacher_model = None
        self.kd_weight = 0.05      
        self.feat_weight = 0.5     
        self.teacher_feat_layer = -8
        self.student_feat_layer = "layer3"
        self.mse_criterion = nn.MSELoss()
        self.num_task = 11

    def setup_teacher(self, device='cuda'):
        if self.teacher_model is None:
            self.teacher_model = ClipTeacherModel(device=device, model_name='ViT-B/16')
            print(f"RadImageNet CLIP Teacher initialized (device: {device})")

    @staticmethod
    def compute_kd_loss(student_logits, teacher_logits, T=1.0):

        assert student_logits.shape[1] == teacher_logits.shape[1], 
        student_log_softmax = F.log_softmax(student_logits / T, dim=1)
        teacher_softmax = F.softmax(teacher_logits / T, dim=1)
        return F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean') * (T**2)


    def step_with_model(self, data: torch.Tensor, targets: dict, model: torch.nn.Module, criteria: dict, args,
                        **kwargs) -> None:

        if self.teacher_model is None:
            self.setup_teacher(device=data.device)

        with torch.no_grad():
            teacher_global_logits, _, _, _ = self.teacher_model(data)


        task_targets = kwargs.get('task_targets')
        assert task_targets is not None, 
        task_label = torch.argmax(task_targets, dim=1)  


        if 'grad' in args.arch:
            losses, hrepr = self.compute_losses_task_tasklabel(
                data=data, targets=targets, task_targets=task_targets,
                model=model, criteria=criteria, num_task=self.num_task
            )
        else:
            losses, hrepr = self.compute_losses_tasklabel(
                data=data, targets=targets, task_targets=task_targets,
                model=model, criteria=criteria, num_task=self.num_task
            )


        for task_id in range(self.num_task):

            task_mask = (task_label == task_id)
            if task_mask.sum() == 0: 
                continue


            task_class_indices = self.task_to_class_ranges[task_id] 
            task_class_num = len(task_class_indices) 



            teacher_task_logits = teacher_global_logits[task_mask][:, task_class_indices]


            task_hrepr = hrepr[task_mask] 
            if isinstance(model, torch.nn.DataParallel):
                student_task_logits = model.module.decoders[str(task_id)](task_hrepr)
            else:
                student_task_logits = model.decoders[str(task_id)](task_hrepr)

            kd_loss = self.compute_kd_loss(student_task_logits, teacher_task_logits, T=1.0)
            losses[str(task_id)] += self.kd_weight * kd_loss 

        total_loss = sum(losses.values())
        total_loss.backward()
        self.set_losses(losses)



