import torch
import numpy as np
from tqdm import tqdm
import random
import scipy
from copy import deepcopy
import os
import json
import pandas as pd

from src.utils import *
from src.dataloader import *
from src.trainer import *
from src.model import *
from src.config import *
from src.moe_classifier import MoESplitCosineLinear, MoECosineLinear

import time


def copy_classifier_weights(new_classifier, old_classifier, is_iteration_one=True):
    """
    Copy weights from old classifier to new classifier.
    Handles both baseline (CosineLinear/SplitCosineLinear) and MoE classifiers.

    Args:
        new_classifier: New classifier instance (SplitCosineLinear or MoESplitCosineLinear)
        old_classifier: Old classifier instance (CosineLinear, SplitCosineLinear, MoECosineLinear, or MoESplitCosineLinear)
        is_iteration_one: Whether this is iteration==1 (first expansion)
    """
    # Check if we're dealing with MoE classifiers
    is_new_moe = isinstance(new_classifier, MoESplitCosineLinear)
    is_old_moe_split = isinstance(old_classifier, MoESplitCosineLinear)
    is_old_moe_cosine = isinstance(old_classifier, MoECosineLinear)
    is_old_moe = is_old_moe_split or is_old_moe_cosine

    # For backward compatibility: old baseline CosineLinear doesn't have fc0, fc1, fc2 attributes
    is_old_baseline_cosine = hasattr(old_classifier, 'weight') and not hasattr(old_classifier, 'fc0')
    is_old_baseline_split = hasattr(old_classifier, 'fc0') and not is_old_moe_split

    if is_iteration_one:
        # First expansion: old_classifier is CosineLinear or MoECosineLinear
        # new_classifier is SplitCosineLinear or MoESplitCosineLinear

        if is_new_moe:
            # New classifier is MoE
            if is_old_moe_cosine:
                # Old is MoECosineLinear
                # Copy O class weight to all experts of fc0
                new_classifier.fc0.copy_weight_to_all_experts(old_classifier.weight.data[:1])
                # Copy old class weights to all experts of fc1
                new_classifier.fc1.copy_weight_to_all_experts(old_classifier.weight.data[1:])
                # Copy sigma (only at MoE level)
                # fc0 and fc1 have sigma=False, so no sigma to copy
                if new_classifier.sigma is not None and old_classifier.sigma is not None:
                    new_classifier.sigma.data = old_classifier.sigma.data.clone()
            elif is_old_baseline_cosine:
                # Old is baseline CosineLinear
                # Copy O class weight to all experts of fc0
                new_classifier.fc0.copy_weight_to_all_experts(old_classifier.weight.data[:1])
                # Copy old class weights to all experts of fc1
                new_classifier.fc1.copy_weight_to_all_experts(old_classifier.weight.data[1:])
                # Copy sigma (only at MoE level)
                # fc0 and fc1 have sigma=False, so no sigma to copy
                if new_classifier.sigma is not None and old_classifier.sigma is not None:
                    new_classifier.sigma.data = old_classifier.sigma.data.clone()
            else:
                raise ValueError(f"Unexpected old classifier type for iteration_one: {type(old_classifier)}")
        else:
            # New classifier is baseline SplitCosineLinear
            # Original logic for baseline
            new_classifier.fc0.weight.data = old_classifier.weight.data[:1]  # for O class
            new_classifier.fc1.weight.data = old_classifier.weight.data[1:]  # for old class
            new_classifier.sigma.data = old_classifier.sigma.data
    else:
        # iteration > 1: both old and new are SplitCosineLinear or MoESplitCosineLinear

        if is_new_moe:
            # New classifier is MoE
            if is_old_moe_split:
                # Old is MoESplitCosineLinear
                # Copy fc0 (O class) weights to all experts
                new_classifier.fc0.copy_weight_to_all_experts(old_classifier.fc0.weight.data)
                # Copy fc1 and fc2 weights concatenated to fc1 experts
                # In new classifier, fc1 handles both old classes (from old fc1) and previous new classes (from old fc2)
                combined_weights = torch.cat([old_classifier.fc1.weight.data, old_classifier.fc2.weight.data], dim=0)
                new_classifier.fc1.copy_weight_to_all_experts(combined_weights)
                # fc2 remains randomly initialized for new classes in current iteration
                # Copy sigma (only at MoE level)
                # fc0, fc1, fc2 have sigma=False, so no sigma to copy
                if new_classifier.sigma is not None and old_classifier.sigma is not None:
                    new_classifier.sigma.data = old_classifier.sigma.data.clone()
            elif is_old_baseline_split:
                # Old is baseline SplitCosineLinear
                # Copy fc0 (O class) weights to all experts
                new_classifier.fc0.copy_weight_to_all_experts(old_classifier.fc0.weight.data)
                # Copy fc1 and fc2 weights concatenated to fc1 experts
                # In new classifier, fc1 handles both old classes (from old fc1) and previous new classes (from old fc2)
                combined_weights = torch.cat([old_classifier.fc1.weight.data, old_classifier.fc2.weight.data], dim=0)
                new_classifier.fc1.copy_weight_to_all_experts(combined_weights)
                # Copy sigma (only at MoE level)
                # fc0, fc1, fc2 have sigma=False, so no sigma to copy
                if new_classifier.sigma is not None and old_classifier.sigma is not None:
                    new_classifier.sigma.data = old_classifier.sigma.data.clone()
            else:
                raise ValueError(f"Unexpected old classifier type for iteration>1: {type(old_classifier)}")
        else:
            # New classifier is baseline SplitCosineLinear
            # Original logic for baseline
            new_classifier.fc0.weight.data = old_classifier.fc0.weight.data  # for O classes
            new_classifier.fc1.weight.data[:old_classifier.fc1.output_dim] = old_classifier.fc1.weight.data
            if hasattr(old_classifier, 'fc2'):
                new_classifier.fc1.weight.data[old_classifier.fc1.output_dim:] = old_classifier.fc2.weight.data
            new_classifier.sigma.data = old_classifier.sigma.data


def main_cl(params):
    # ===========================================================================
    # Using Fixed Random Seed
    if params.seed: # 固定随机种子 
        random.seed(params.seed)
        np.random.seed(params.seed)
        torch.manual_seed(params.seed)
        torch.cuda.manual_seed(params.seed)
        torch.backends.cudnn.deterministic = True
        
    # Initialize Experiment
    logger = init_experiment(params, logger_filename=params.logger_filename) # 保存日志
    logger.info(params.__dict__) # 打印当前配置

    # Set domain name
    domain_name = os.path.basename(params.data_path[0]) # 数据集名字
    if domain_name=='':
        # Remove the final char '\' in the path
        domain_name = os.path.basename(params.data_path[0][:-1])

    # Generate Dataloader 
    ner_dataloader = NER_dataloader(data_path=params.data_path,
                                    domain_name=domain_name,
                                    batch_size=params.batch_size, 
                                    entity_list=params.entity_list,
                                    n_samples=params.n_samples,
                                    is_filter_O=params.is_filter_O,
                                    schema=params.schema,
                                    is_load_disjoin_train=params.is_load_disjoin_train)

    label_list = ner_dataloader.label_list # 标签列表
    entity_list = ner_dataloader.entity_list # 实体列表
    num_classes_all = len(ner_dataloader.entity_list) # 实体/类别 数量
    pad_token_id = ner_dataloader.auto_tokenizer.pad_token_id # 填充token 对应的id = 0
    class_per_entity = len(params.schema)-1 # 2  每个实体对应的label 数量 B- I-
    
    # Initialize the model for the first group of classes
    if params.model_name in ['bert-base-cased','roberta-base','bert-base-chinese']:
        # BERT-based NER Tagger
        model = BertTagger(output_dim=(1+class_per_entity*params.nb_class_fg), params=params)
    else:
        raise Exception('model name %s is invalid'%params.model_name)

    model.cuda()
    trainer = BaseTrainer(params, model, label_list)
    trainer.pad_token_id = pad_token_id # 填充token 的id=0

    # ===========================================================================
    # Start training
    total_iter = int((num_classes_all-params.nb_class_fg)/params.nb_class_pg)+1 # 任务或step的数量
    assert (num_classes_all-params.nb_class_fg)%params.nb_class_pg==0, "Invalid class number!"

    trainer.inital_nb_classes = 1+class_per_entity*params.nb_class_fg
    trainer.nb_classes = num_classes_all*class_per_entity + 1
    trainer.classes = []

    for iteration in range(total_iter): # 遍历每个任务

        logger.info("=========================================================")   
        logger.info("Beggin training the %d-th iter (total %d iters)"%(iteration+1, 
                                                                        total_iter))     
        logger.info("=========================================================")
        
        best_model_ckpt_name = "best_finetune_domain_%s_iteration_%d.pth"%(
                                domain_name, 
                                iteration) # 当前数据集 各个任务上 最好的模型名字 (基于当前任务的开发集进行选择)
        best_model_ckpt_path = os.path.join(
            params.dump_path, 
            best_model_ckpt_name
        ) # ./experiments/exp_name/exp_id/best_model_ckpt_name

        if params.is_load_common_first_model: # True
            # 相同setting下 base model 只需要训练一次，其余直接加载
            # 根据 expert_unfreeze_schedule 生成不同的 checkpoint 文件名
            # 避免不同 schedule 之间错误地共享 checkpoint
            schedule = getattr(params, 'expert_unfreeze_schedule', 'none')
            logger.info(f"Checkpoint schedule detected: '{schedule}' (expert_unfreeze_schedule={params.expert_unfreeze_schedule})")
            if schedule == "none":
                # 默认情况，保持向后兼容
                common_first_model_ckpt_name = "best_finetune_domain_%s_iteration_%d_fg_%d.pth"%(
                                        domain_name,
                                        iteration,
                                        params.nb_class_fg)
            elif schedule == "staged":
                # 第3组：t=1对齐，t=2开始staged
                common_first_model_ckpt_name = "best_finetune_domain_%s_iteration_%d_fg_%d_staged.pth"%(
                                        domain_name,
                                        iteration,
                                        params.nb_class_fg)
            elif schedule == "reserved":
                # 第4组：t=1开始渐进激活
                # 使用明确的 reserved 后缀，确保完全独立
                common_first_model_ckpt_name = "best_finetune_domain_%s_iteration_%d_fg_%d_reserved_t1_frozen_%d.pth"%(
                                        domain_name,
                                        iteration,
                                        params.nb_class_fg,
                                        params.initial_frozen_experts)
            else:
                # 未知 schedule，添加后缀以防万一
                common_first_model_ckpt_name = "best_finetune_domain_%s_iteration_%d_fg_%d_%s.pth"%(
                                        domain_name,
                                        iteration,
                                        params.nb_class_fg,
                                        schedule)

            # MoE-FFN 架构使用独立 checkpoint 路径，避免错误复用 baseline 的 common checkpoint
            if getattr(params, "use_moe_ffn", False):
                moe_ffn_experts = getattr(params, "moe_ffn_experts", 4)
                moe_top_k = getattr(params, "moe_top_k", 2)
                moe_ffn_target_layers = getattr(params, "moe_ffn_target_layers", "last1")
                moe_suffix = f"_moeffn_e{moe_ffn_experts}_top{moe_top_k}"
                if moe_ffn_target_layers != "last1":
                    moe_suffix += f"_{moe_ffn_target_layers}"
                common_first_model_ckpt_name = common_first_model_ckpt_name.replace(".pth", f"{moe_suffix}.pth")
                logger.info(f"MoE-FFN detected: appended suffix '{moe_suffix}' -> {common_first_model_ckpt_name}")

            common_first_model_ckpth_path = os.path.join(
                os.path.dirname(os.path.dirname(params.dump_path)),
                common_first_model_ckpt_name
            )
            logger.info(f"Common first-model checkpoint path: {common_first_model_ckpth_path}")

        # Initialize a new model
        if params.is_from_scratch or iteration == 0:
            # Initialize the model for the first group of classes
            if params.model_name in ['bert-base-cased','roberta-base','bert-base-chinese']:
                # BERT-based NER Tagger 输出层动态变化
                model = BertTagger(output_dim=(1+class_per_entity*(params.nb_class_fg+iteration*params.nb_class_pg)), params=params)
            else:
                raise Exception('model name %s is invalid'%params.model_name)
            trainer.model = model
            trainer.model.cuda()

            trainer.refer_model = None
            hidden_dim = trainer.model.classifier.hidden_dim # 768
            output_dim = trainer.model.classifier.output_dim # curr_entity*2 + 1 动态变化
            logger.info("hidden_dim=%d, output_dim=%d"%(hidden_dim,output_dim))

        # Update the architecture of the classifier
        elif iteration == 1:
            trainer.refer_model = deepcopy(trainer.model) # old model
            trainer.refer_model.eval()
            # Change model classifier
            hidden_dim = trainer.model.classifier.hidden_dim
            output_dim = trainer.model.classifier.output_dim
            logger.info("hidden_dim=%d, old_output_dim=%d, new_output_dim=%d"%(
                                        hidden_dim,
                                        output_dim,
                                        class_per_entity*params.nb_class_pg))
            # Choose classifier type based on num_experts
            num_experts = getattr(params, 'num_experts', 0)
            if num_experts > 0:
                new_fc = MoESplitCosineLinear(hidden_dim, output_dim, class_per_entity*params.nb_class_pg,
                                            num_experts=num_experts, sigma=True)
            else:
                new_fc = SplitCosineLinear(hidden_dim, output_dim, class_per_entity*params.nb_class_pg)

            # Copy weights using helper function
            copy_classifier_weights(new_fc, trainer.model.classifier, is_iteration_one=True)

            trainer.model.classifier = new_fc
            trainer.model.cuda()

        else:
            trainer.refer_model = deepcopy(trainer.model) # old model
            trainer.refer_model.eval()
            # Change model classifier
            hidden_dim = trainer.model.classifier.hidden_dim
            output_dim1 = trainer.model.classifier.fc1.output_dim
            output_dim2 = trainer.model.classifier.fc2.output_dim
            logger.info("hidden_dim=%d, old_output_dim=%d, new_output_dim=%d"%(
                                                            hidden_dim,
                                                            1+output_dim1+output_dim2,
                                                            class_per_entity*params.nb_class_pg))                                                
            # Choose classifier type based on num_experts
            num_experts = getattr(params, 'num_experts', 0)
            if num_experts > 0:
                new_fc = MoESplitCosineLinear(hidden_dim, 1+output_dim1+output_dim2, class_per_entity*params.nb_class_pg,
                                            num_experts=num_experts, sigma=True)
            else:
                new_fc = SplitCosineLinear(hidden_dim, 1+output_dim1+output_dim2, class_per_entity*params.nb_class_pg)

            # Copy weights using helper function
            copy_classifier_weights(new_fc, trainer.model.classifier, is_iteration_one=False)

            trainer.model.classifier = new_fc
            trainer.model.cuda()

        # Update entity list and label list
        if iteration==0:
            new_entity_list = ner_dataloader.entity_list[:params.nb_class_fg] # 当前任务的实体集合
            all_seen_entity_list = ner_dataloader.entity_list[:params.nb_class_fg] # 截至当前任务的实体集合
        else:
            new_entity_list = ner_dataloader.entity_list[\
                                params.nb_class_fg+(iteration-1)*params.nb_class_pg
                                :params.nb_class_fg+iteration*params.nb_class_pg] # 当前任务的实体集合
            all_seen_entity_list = ner_dataloader.entity_list[\
                                :params.nb_class_fg+iteration*params.nb_class_pg] # 截至当前任务的实体集合

        num_classes_new = 1+class_per_entity*len(all_seen_entity_list) # 截至当前任务的标签数量

        if iteration>0:
            num_classes_old = num_classes_new - class_per_entity*len(new_entity_list) #旧任务的标签数量
            trainer.old_classes = num_classes_old
            trainer.nb_new_classes = class_per_entity*len(new_entity_list) 
            trainer.nb_current_classes = num_classes_new
            trainer.classes.append(trainer.nb_new_classes)
        else:
            num_classes_old = 0 #第一个任务 旧标签数量为0
            trainer.old_classes = num_classes_old
            trainer.nb_new_classes = class_per_entity*len(new_entity_list) + 1
            trainer.nb_current_classes = num_classes_new
            trainer.classes.append(trainer.nb_new_classes)


        new_classes_list = list(range(num_classes_old,num_classes_new)) # 当前任务的标签集合
        logger.info("All seen entity types = %s"%str(all_seen_entity_list))
        logger.info("New entity types = %s"%str(new_entity_list))
        
        # Prepare data 当前任务下的训练集 和 开发集
        dataloader_train, dataloader_dev = ner_dataloader.get_dataloader(
                                                            first_N_classes=-1,
                                                            select_entity_list=new_entity_list,
                                                            phase=['train','dev'],
                                                            is_filter_O=params.is_filter_O,
                                                            reserved_ratio=params.reserved_ratio)
        # for debug 截至当前任务的开发集和测试集
        dataloader_dev_cumul, dataloader_test_cumul = ner_dataloader.get_dataloader(
                                                            first_N_classes=len(all_seen_entity_list),
                                                            select_entity_list=[],
                                                            phase=['dev','test'],
                                                            is_filter_O=False)


        if iteration==0: # 第一个任务
            # build scheduler and optimizer
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(),
                                            lr=trainer.lr,
                                            momentum=trainer.mu,
                                            weight_decay=trainer.weight_decay)

            trainer.scheduler = torch.optim.lr_scheduler.MultiStepLR(trainer.optimizer,
                                                                milestones=eval(params.schedule),
                                                                gamma=params.gamma)  

        else:
            # iteration>0
            # Update optimizer and scheduler: Fix the embedding of old classes
            if params.is_fix_trained_classifier: # 固定已经训练好的分类器
                # if fix the O classifier
                if params.is_unfix_O_classifier: # False
                    ignored_params = list(map(id, trainer.model.classifier.fc1.parameters()))
                    base_params = filter(lambda p: id(p) not in ignored_params, \
                                trainer.model.parameters())
                    tg_params =[{'params': base_params, 'lr': float(params.stable_lr),
                                'weight_decay': float(params.weight_decay)}, \
                                {'params': trainer.model.classifier.fc1.parameters(), 'lr': 0., 
                                'weight_decay': 0.}]
                else:
                    ignored_params = list(map(id, trainer.model.classifier.fc1.parameters())) + \
                                    list(map(id, trainer.model.classifier.fc0.parameters()))
                    base_params = filter(lambda p: id(p) not in ignored_params, \
                                trainer.model.parameters())
                    tg_params =[{'params': base_params, 'lr': float(params.stable_lr),
                                'weight_decay': float(params.weight_decay)}, \
                                {'params': trainer.model.classifier.fc0.parameters(), 'lr': 0., 
                                'weight_decay': 0.}, \
                                {'params': trainer.model.classifier.fc1.parameters(), 'lr': 0., 
                                'weight_decay': 0.}]
            else:
                tg_params = [{'params': trainer.model.parameters(), 'lr': float(params.stable_lr), 
                            'weight_decay': float(params.weight_decay)}]
            trainer.optimizer = torch.optim.SGD(tg_params, 
                                                momentum=params.mu)
            # last_epoch_or_step = last_global_step if params.is_train_by_steps \
            #                                     else last_global_epoch
            trainer.scheduler = None

        # Scaling the weights in the new classifier(imprint)
        if iteration>0 and params.is_rescale_new_weight and (not params.is_from_scratch):   # True
            # (1) compute the average norm of old embdding
            old_embedding_norm = trainer.model.classifier.fc1.weight.data.norm(dim=1, keepdim=True)
            average_old_embedding_norm = torch.mean(old_embedding_norm, dim=0).cpu().type(torch.DoubleTensor)
            # (2) compute class centers for each new classes (B-/I-)
            class_center_matrix = compute_class_feature_center(dataloader_dev, 
                                        feature_model=trainer.model.encoder, 
                                        select_class_indexes=new_classes_list, 
                                        is_normalize=True,
                                        is_return_flatten_feat_and_Y=False)
            # (3) rescale the norm for each classes (each row) 
            rescale_weight_matrix = F.normalize(class_center_matrix, p=2, dim=-1) * average_old_embedding_norm
            nan_pos_list = torch.where(torch.isnan(rescale_weight_matrix[:,0]))[0]
            for nan_pos in nan_pos_list:
                assert nan_pos%2==1, "Entity not appear in dataloader!!!"
                # replace the weight of I- with B-
                rescale_weight_matrix[nan_pos] = rescale_weight_matrix[nan_pos-1].clone()
            trainer.model.classifier.fc2.weight.data = rescale_weight_matrix.type(torch.FloatTensor).cuda()

        # Evaluation before training the target model
        # logger.info('Before training evaluation')
        # f1_dev, ma_f1_dev, f1_dev_each_class = trainer.evaluate(dataloader_dev, 
        #                                             each_class=True,
        #                                             entity_order=new_entity_list)
        # logger.info("New data: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
        #      f1_dev, ma_f1_dev, str(f1_dev_each_class)
        # ))
        # f1_dev_cuml, ma_f1_dev_cuml, f1_dev_each_class_cuml = trainer.evaluate(dataloader_dev_cumul, 
        #                                             each_class=True,
        #                                             entity_order=all_seen_entity_list)
        # logger.info("Accumulation: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
        #     f1_dev_cuml, ma_f1_dev_cuml, str(f1_dev_each_class_cuml)
        # ))

        # Init training variables
        if iteration==0 and params.first_training_epochs>0:
            training_epochs = params.first_training_epochs # 20
        else:
            training_epochs = params.training_epochs # 20

        no_improvement_num = 0
        best_f1 = -1
        step = 0
        is_finish = False

        # Reset the training epoch if train by steps
        if params.is_train_by_steps: # False
            steps_per_epoch = int(len(dataloader_train.dataset)/params.batch_size)
            if iteration==0 and params.first_training_steps>0:
                training_epochs = int(params.first_training_steps/steps_per_epoch)+1
            else:
                training_epochs = int(params.training_steps/steps_per_epoch)+1

        # Check if checkpoint exists and continal training on that checkpoint
        if params.is_load_ckpt_if_exists: # True
            # 跳过第一个任务/base的训练
            if iteration==0 and params.is_load_common_first_model:
                logger.info(f"Checking checkpoint existence for iteration={iteration+1}: common_first_model_ckpth_path exists? {os.path.isfile(common_first_model_ckpth_path)}")

            if iteration==0 and params.is_load_common_first_model and os.path.isfile(common_first_model_ckpth_path):
                logger.info("Skip training %d-th iter checkpoint %s exists"%\
                                (iteration+1, common_first_model_ckpth_path))
                training_epochs = 0
            elif os.path.isfile(best_model_ckpt_path): # 之前跑过的其他任务也可以跳过，此时没有训练 只有测试 (之前跑过的setting 相同条件下重复运行 相当于只进行测试）
                logger.info("Skip training %d-th iter checkpoint %s exists"%\
                                (iteration+1, best_model_ckpt_path))
                training_epochs = 0


        # Apply frozen experts mask for staged or reserved unfreezing (if using MoE)
        if hasattr(params, 'num_experts') and params.num_experts > 0 and hasattr(params, 'expert_unfreeze_schedule') and params.expert_unfreeze_schedule in ["staged", "reserved"]:
            schedule = params.expert_unfreeze_schedule

            if schedule == "staged":
                # Group 3: t=1 aligned with group 2, t=2 onward staged unfreezing
                if iteration == 0:
                    # t=1: No freezing, keep all experts available
                    frozen_count = 0
                    logger.info(f"Staged (Group 3): iteration={iteration+1} (t={iteration+1}) - NO FREEZING (aligned with group 2)")
                else:
                    # t=2 onward: frozen_count = max(0, initial_frozen_experts - (iteration-1) * experts_unfrozen_per_task)
                    # With initial_frozen_experts=6 and experts_unfrozen_per_task=2:
                    # t=2 (iteration=1): frozen_count = max(0, 6 - 0) = 6
                    # t=3 (iteration=2): frozen_count = max(0, 6 - 2) = 4
                    # t=4 (iteration=3): frozen_count = max(0, 6 - 4) = 2
                    # t=5 (iteration=4): frozen_count = max(0, 6 - 6) = 0
                    frozen_count = max(0, params.initial_frozen_experts - (iteration - 1) * params.experts_unfrozen_per_task)
                    logger.info(f"Staged (Group 3): iteration={iteration+1} (t={iteration+1})")
                    logger.info(f"  Formula: frozen_count = max(0, {params.initial_frozen_experts} - ({iteration}-1)×{params.experts_unfrozen_per_task}) = {frozen_count}")

            elif schedule == "reserved":
                # Group 4: progressive activation from t=1
                # frozen_count = max(0, initial_frozen_experts - iteration * experts_unfrozen_per_task)
                # With initial_frozen_experts=8 and experts_unfrozen_per_task=2:
                # t=1 (iteration=0): frozen_count = max(0, 8 - 0) = 8
                # t=2 (iteration=1): frozen_count = max(0, 8 - 2) = 6
                # t=3 (iteration=2): frozen_count = max(0, 8 - 4) = 4
                # t=4 (iteration=3): frozen_count = max(0, 8 - 6) = 2
                # t=5 (iteration=4): frozen_count = max(0, 8 - 8) = 0
                frozen_count = max(0, params.initial_frozen_experts - iteration * params.experts_unfrozen_per_task)
                logger.info(f"Reserved (Group 4): iteration={iteration+1} (t={iteration+1})")
                logger.info(f"  Formula: frozen_count = max(0, {params.initial_frozen_experts} - {iteration}×{params.experts_unfrozen_per_task}) = {frozen_count}")

            available_count = params.num_experts - frozen_count

            # Create frozen mask: first 'frozen_count' experts are frozen (True)
            frozen_mask = torch.zeros(params.num_experts, dtype=torch.bool)
            if frozen_count > 0:
                frozen_mask[:frozen_count] = True

            if schedule == "staged" and iteration == 0:
                logger.info(f"  Available experts: {available_count} (all experts available, aligned with group 2)")
            else:
                logger.info(f"  Available experts: {available_count} (indices {list(range(frozen_count, params.num_experts))})")
                logger.info(f"  Frozen experts: {frozen_count} (indices {list(range(frozen_count))})")

            # Apply frozen mask to classifier
            trainer.model.classifier.set_frozen_experts(frozen_mask)

        # Start training the target model
        if trainer.scheduler!=None:
            logger.info("Initial lr is %s"%( str(trainer.scheduler.get_last_lr())))

    
        if iteration>0 and params.use_cpfd_loss:
            trainer.before(train_loader=dataloader_train)
       
        for e in range(1, training_epochs+1):
            if is_finish:
                break
            logger.info("============== epoch %d ==============" % e)
            # loss list 总loss 蒸馏loss 交叉熵loss
            loss_list, distill_list, ce_list = [], [], []
            # average loss
            mean_loss = 0.0
            # training acc
            total_cnt, correct_cnt = 0, 0

            for X, y in dataloader_train:
                if is_finish:
                    break
                # Update the step count   累积batch 计数
                step += 1

                X, y = X.cuda(), y.cuda()
        
                # Forward
                trainer.batch_forward(X)

                # Record training accuracy
                mask_O = torch.not_equal(y, ner_dataloader.O_index) # mask 0
                mask_pad = torch.not_equal(y, pad_token_label_id) # mask -100
                eval_mask = torch.logical_and(mask_O, mask_pad)
                predictions = torch.max(trainer.logits,dim=2)[1]
                correct_cnt += int(torch.sum(torch.eq(predictions,y)[eval_mask].float()).item())
                total_cnt += int(torch.sum(eval_mask.float()).item())
                # Compute loss
                if iteration > 0 and params.use_cpfd_loss:
                    # Use CPFD loss (distillation + pseudo-label)
                    ce_loss, distill_loss = trainer.batch_loss_cpfd(y)
                    ce_list.append(ce_loss)
                    distill_list.append(distill_loss)
                else:
                    # Use simple cross-entropy loss (first task or CPFD disabled)
                    ce_loss = trainer.batch_loss(y)
                    ce_list.append(ce_loss)
                    # No distillation loss when using simple cross-entropy
                    distill_list.append(0.0)

                total_loss = trainer.batch_backward() # 总loss
                loss_list.append(total_loss) # 追加每个batch的总loss
                mean_loss = np.mean(loss_list) # 平均每个batch的总loss
                mean_distill_loss = np.mean(distill_list) if len(distill_list)>0 else 0 # 平均每个batch的distill loss
                mean_ce_loss = np.mean(ce_list) if len(ce_list)>0 else 0 # 平均每个batch的ce loss
           

                # Print training information
                if params.info_per_steps>0 and step%params.info_per_steps==0: # params.info_per_steps=0
                    logger.info("Epoch %d, Step %d: Total_loss=%.3f, CE_loss=%.3f, Distill_loss=%.3f, Training_exact_match=%.2f%%"%(
                            e, step, mean_loss, \
                            mean_ce_loss, mean_distill_loss, correct_cnt/total_cnt*100
                    ))
                    # reset the loss lst
                    loss_list = []
                    distill_list = []
                    ce_list = []
                # Update lr + save skpt + do evaluation
                if params.is_train_by_steps: # False
                    if step>=params.training_steps:
                        is_finish = True
                    # Update learning rate
                    if trainer.scheduler != None:
                        old_lr = trainer.scheduler.get_last_lr()
                        trainer.scheduler.step()
                        new_lr = trainer.scheduler.get_last_lr()
                        if old_lr != new_lr:
                            logger.info("Epoch %d, Step %d: lr is %s"%(
                                e, step, str(new_lr)
                            ))
                    # Save checkpoint 
                    if params.save_per_steps>0 and step%params.save_per_steps==0:
                        trainer.save_model("checkpoint_domain_%s_iteration_%d_steps_%d.pth"%(
                                                domain_name, 
                                                iteration,
                                                step), 
                                            path=params.dump_path)
                    # For evaluation
                    if not params.debug and step%params.evaluate_interval==0:
                        f1_dev, ma_f1_dev, f1_dev_each_class = trainer.evaluate(dataloader_dev, 
                                                                    each_class=True,
                                                                    entity_order=new_entity_list)
                        logger.info("New data: Epoch %d, Step %d: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
                            e, step, f1_dev, ma_f1_dev, str(f1_dev_each_class)
                        ))
                  
                        if f1_dev > best_f1:
                            logger.info("Find better model!!")
                            best_f1 = f1_dev
                            no_improvement_num = 0
                            if iteration==0 and params.is_load_common_first_model:
                                trainer.save_model(common_first_model_ckpt_name, 
                                                    path=os.path.dirname(os.path.dirname(params.dump_path)))
                            else:
                                trainer.save_model(best_model_ckpt_name, path=params.dump_path)
                        else:
                            no_improvement_num += 1
                            logger.info("No better model is found (%d/%d)" % (no_improvement_num, params.early_stop))
                        if no_improvement_num >= params.early_stop:
                            logger.info("Stop training because no better model is found!!!")
                            is_finish = True

    

            # Print training information
            if params.info_per_epochs>0 and e%params.info_per_epochs==0: # params.info_per_epochs=1    每隔一个epoch 输出信息s
                logger.info("Epoch %d, Step %d: Total_loss=%.3f, CE_loss=%.3f, Distill_loss=%.3f, Training_exact_match=%.2f%%"%(
                            e, step, mean_loss, \
                            mean_ce_loss, mean_distill_loss, correct_cnt/total_cnt*100
                    ))
            # Update lr + save skpt + do evaluation
            # Update learning rate
            if trainer.scheduler != None:
                old_lr = trainer.scheduler.get_last_lr()
                trainer.scheduler.step() # 学习率衰减
                new_lr = trainer.scheduler.get_last_lr()
                if old_lr != new_lr:
                    logger.info("Epoch %d, Step %d: lr is %s"%(
                        e, step, str(new_lr)
                    ))
            # Save checkpoint 
            if params.save_per_epochs>0 and e%params.save_per_epochs==0: # params.save_per_epochs=0
                trainer.save_model("checkpoint_domain_%s_iteration_%d_epoch_%d.pth"%(
                                        domain_name, 
                                        iteration,
                                        e), 
                                    path=params.dump_path)
            # For evaluation
            if not params.debug and e%params.evaluate_interval==0: # params.debug=False  params.evaluate_interval=1 每隔一个epoch 评估一次
                # 当前任务的开发集 当前任务的实体集合.
                f1_dev, ma_f1_dev, f1_dev_each_class = trainer.evaluate(dataloader_dev, 
                                                            each_class=True,
                                                            entity_order=new_entity_list)
                logger.info("New data: Epoch %d, Step %d: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
                    e, step, f1_dev, ma_f1_dev, str(f1_dev_each_class)
                ))
                
                #  选择在当前任务开发集上表现最好的模型
                if f1_dev > best_f1: # 默认是micro平均，这个是首选指标
                    logger.info("Find better model!!")
                    best_f1 = f1_dev
                    no_improvement_num = 0
                    if iteration==0 and params.is_load_common_first_model:
                        # base model
                        trainer.save_model(common_first_model_ckpt_name, 
                                            path=os.path.dirname(os.path.dirname(params.dump_path)))
                    else: # 其他任务 最好的模型
                        trainer.save_model(best_model_ckpt_name, path=params.dump_path)
                else:
                    no_improvement_num += 1
                    logger.info("No better model is found (%d/%d)" % (no_improvement_num, params.early_stop))
                if no_improvement_num >= params.early_stop:
                    logger.info("Stop training because no better model is found!!!")
                    is_finish = True

        logger.info("Finish training ...")

        # ===========================================================================
        # testing
        if params.debug: # False
            logger.info("Skip testing for debug...")
            continue

        # 加载当前任务 最好的model
        if iteration==0 and params.is_load_common_first_model:
            trainer.load_model(common_first_model_ckpt_name, 
                                path=os.path.dirname(os.path.dirname(params.dump_path)))
        else:
            trainer.load_model(best_model_ckpt_name, path=params.dump_path)
        trainer.model.cuda()

        # Router statistics collection (after training, before testing)
        if hasattr(params, 'log_router_stats') and params.log_router_stats and hasattr(params, 'num_experts') and params.num_experts > 0:
            logger.info(f"Collecting router statistics for task {iteration+1}...")

            try:
                # 确保模型在评估模式
                trainer.model.eval()

                # 确定输出目录：如果router_stats_dir是绝对路径则使用，否则放在实验目录下
                stats_dir_config = getattr(params, 'router_stats_dir', 'router_stats')
                if os.path.isabs(stats_dir_config):
                    stats_dir = stats_dir_config
                else:
                    stats_dir = os.path.join(params.dump_path, stats_dir_config)
                os.makedirs(stats_dir, exist_ok=True)
                logger.info(f"Router statistics will be saved to: {stats_dir}")

                task_id = iteration + 1
                task_str = f"task{task_id}"
                stats_format = getattr(params, 'router_stats_format', 'csv')

                # 初始化累积数据结构
                expert_load_sum = {comp: np.zeros(params.num_experts) for comp in ['fc0', 'fc1', 'fc2']}
                expert_load_count = 0

                # class-expert分布累积：每个component每个class每个专家的计数
                class_expert_counts = {comp: {} for comp in ['fc0', 'fc1', 'fc2']}

                # token级路由数据累积（采样，避免过大）
                token_router_data = []
                max_token_samples = 10000  # 最大采样token数
                token_samples_collected = 0

                # 遍历整个dev集
                total_batches = len(dataloader_dev)
                logger.info(f"Processing {total_batches} batches from dev set...")

                for batch_idx, (batch_X, batch_labels) in enumerate(dataloader_dev):
                    batch_X = batch_X.cuda()
                    batch_labels = batch_labels.cuda()

                    with torch.no_grad():
                        # 使用forward_encoder获取encoder输出
                        encoder_output = trainer.model.forward_encoder(batch_X)
                        # 提取最后一层隐藏状态
                        hidden_states = trainer.model._extract_last_hidden(encoder_output)

                        # 收集router统计
                        stats = trainer.model.classifier.collect_router_stats(
                            hidden_states,
                            labels=batch_labels,
                            task_id=task_id
                        )

                    # 累积expert load
                    for component in ['fc0', 'fc1', 'fc2']:
                        if component in stats and 'expert_load' in stats[component]:
                            expert_load_sum[component] += stats[component]['expert_load']
                    expert_load_count += 1

                    # 累积class-expert分布
                    for component in ['fc0', 'fc1', 'fc2']:
                        if component in stats and 'class_expert_dist' in stats[component]:
                            comp_counts = class_expert_counts[component]
                            for class_id, dist in stats[component]['class_expert_dist'].items():
                                if class_id not in comp_counts:
                                    comp_counts[class_id] = np.zeros(params.num_experts)
                                comp_counts[class_id] += dist * stats[component].get('num_tokens', 1)  # 加权计数

                    # 收集token级路由数据（采样）
                    if token_samples_collected < max_token_samples:
                        for component in ['fc0', 'fc1', 'fc2']:
                            if component in stats and 'selected_experts' in stats[component]:
                                selected_experts = stats[component]['selected_experts']
                                labels_flat = batch_labels.cpu().numpy().flatten()

                                # 只采样部分token
                                num_tokens = len(selected_experts)
                                sample_indices = np.random.choice(
                                    num_tokens,
                                    size=min(100, num_tokens),  # 每个batch最多采样100个token
                                    replace=False
                                )

                                for idx in sample_indices:
                                    if token_samples_collected >= max_token_samples:
                                        break

                                    token_router_data.append({
                                        'task': task_id,
                                        'component': component,
                                        'batch': batch_idx,
                                        'token_index': idx,
                                        'gold_label': int(labels_flat[idx]) if idx < len(labels_flat) else -1,
                                        'selected_expert': int(selected_experts[idx])
                                    })
                                    token_samples_collected += 1

                    # 进度日志
                    if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
                        logger.info(f"  Processed {batch_idx + 1}/{total_batches} batches, collected {token_samples_collected} token samples")

                logger.info(f"Finished processing all {total_batches} batches")

                # 计算平均expert load
                if expert_load_count > 0:
                    expert_load_avg = {comp: expert_load_sum[comp] / expert_load_count
                                      for comp in ['fc0', 'fc1', 'fc2']}

                    # 保存expert load CSV
                    expert_load_data = []
                    for component in ['fc0', 'fc1', 'fc2']:
                        load = expert_load_avg[component]
                        for expert_idx, load_value in enumerate(load):
                            expert_load_data.append({
                                'task': task_id,
                                'component': component,
                                'expert': expert_idx,
                                'load': float(load_value)
                            })

                    df_load = pd.DataFrame(expert_load_data)
                    load_csv_path = os.path.join(stats_dir, f'expert_load_{task_str}.csv')
                    df_load.to_csv(load_csv_path, index=False)
                    logger.info(f"Saved expert load to {load_csv_path}")

                # 保存class-expert分布
                for component in ['fc0', 'fc1', 'fc2']:
                    comp_counts = class_expert_counts[component]
                    if comp_counts:
                        class_expert_data = []
                        for class_id, counts in comp_counts.items():
                            total = counts.sum()
                            if total > 0:
                                probs = counts / total
                                for expert_idx, prob in enumerate(probs):
                                    class_expert_data.append({
                                        'task': task_id,
                                        'component': component,
                                        'class': int(class_id),
                                        'expert': expert_idx,
                                        'probability': float(prob),
                                        'count': int(counts[expert_idx])
                                    })

                        if class_expert_data:
                            df_class_expert = pd.DataFrame(class_expert_data)
                            class_expert_csv_path = os.path.join(stats_dir, f'class_expert_{component}_{task_str}.csv')
                            df_class_expert.to_csv(class_expert_csv_path, index=False)
                            logger.info(f"Saved class-expert distribution for {component} to {class_expert_csv_path}")

                # 保存token级路由数据
                if token_router_data:
                    df_token = pd.DataFrame(token_router_data)
                    token_csv_path = os.path.join(stats_dir, f'token_router_{task_str}.csv')
                    df_token.to_csv(token_csv_path, index=False)
                    logger.info(f"Saved token-level router data ({len(token_router_data)} samples) to {token_csv_path}")

                # 如果需要JSON格式，也保存一份汇总统计
                if stats_format == 'json':
                    summary_stats = {
                        'task_id': task_id,
                        'expert_load_avg': expert_load_avg,
                        'class_expert_counts': class_expert_counts,
                        'token_samples_collected': token_samples_collected
                    }
                    json_path = os.path.join(stats_dir, f'router_stats_{task_str}.json')
                    with open(json_path, 'w') as f:
                        json.dump(summary_stats, f, indent=2)
                    logger.info(f"Saved router statistics summary to {json_path}")

                logger.info(f"Router statistics collection completed for task {task_id}")

            except Exception as e:
                logger.error(f"Error collecting router statistics: {e}")
                import traceback
                logger.error(traceback.format_exc())

            # 恢复训练模式
            trainer.model.train()


        # testing  截至当前任务的测试集 截至当前任务的实体集合
        logger.info("Testing...")


        f1_test_cumul, ma_f1_test_cumul, f1_test_each_class_cumul = trainer.evaluate(dataloader_test_cumul, 
                                                    each_class=True,
                                                    entity_order=all_seen_entity_list,
                                                    is_plot_hist=False)   
        logger.info("Accumulation: Test_f1=%.3f, Test_ma_f1=%.3f, Test_f1_each_class=%s"%(
                    f1_test_cumul, ma_f1_test_cumul, str(f1_test_each_class_cumul)))
        logger.info("Finish testing the %d-th iter!"%(iteration+1))

        

if __name__ == "__main__":
    params = get_params() # 获取配置
    main_cl(params)

    
