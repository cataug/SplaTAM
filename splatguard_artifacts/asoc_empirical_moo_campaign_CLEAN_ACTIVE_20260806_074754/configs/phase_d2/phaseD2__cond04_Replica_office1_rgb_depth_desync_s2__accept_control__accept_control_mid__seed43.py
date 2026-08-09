from importlib.machinery import SourceFileLoader
import copy

_base = SourceFileLoader('sg_base_baseline__replica__office1__test__rgb_depth_desync_s2__seed42__none', r'/home/tahiti/SplaTAM/configs/replica/splatam_s.py').load_module()
config = copy.deepcopy(_base.config)
config['workdir'] = r'/home/tahiti/SplaTAM/splatguard_artifacts/runs/baseline'
config['run_name'] = r'baseline__replica__office1__test__rgb_depth_desync_s2__seed42__none'
config['seed'] = 42
config['primary_device'] = 'cuda:0'
config['use_wandb'] = False
config['report_iter_progress'] = False
config['report_global_progress_every'] = 100000
config['eval_every'] = 100
config['map_every'] = 2
config['keyframe_every'] = 10
config['mapping_window_size'] = 24
config['save_checkpoints'] = False
config['load_checkpoint'] = False
config['scene_radius_depth_ratio'] = 3
config['tracking']['num_iters'] = 10
config['tracking']['use_depth_loss_thres'] = False
config['tracking']['visualize_tracking_loss'] = False
config['mapping']['num_iters'] = 10
config['mapping']['pruning_dict']['stop_after'] = max(1, 10)
config['mapping']['pruning_dict']['prune_every'] = max(1, 10)
config['data']['basedir'] = r'/home/tahiti/SplaTAM/data/Replica'
config['data']['gradslam_data_cfg'] = r'/home/tahiti/SplaTAM/configs/data/replica.yaml'
config['data']['sequence'] = r'office1'
config['data']['desired_image_height'] = 680
config['data']['desired_image_width'] = 1200
config['data']['tracking_image_height'] = 680
config['data']['tracking_image_width'] = 1200
config['data']['densification_image_height'] = 340
config['data']['densification_image_width'] = 600
config['data']['start'] = 0
config['data']['end'] = -1
config['data']['stride'] = 1
config['data']['num_frames'] = -1
config['splatguard'] = {'enabled': True, 'mode': 'collect', 'dataset': 'Replica', 'sequence': 'office1', 'split': 'test', 'corruption': 'rgb_depth_desync', 'severity': 2, 'corruption_seed': 42, 'run_id': 'baseline__replica__office1__test__rgb_depth_desync_s2__seed42__none', 'policy_name': 'none', 'model_dir': '', 'policy_path': '', 'device': 'cuda:0', 'window': 10}

# =============================================================================
# ASOC empirical MOO campaign override
# This block is appended automatically by scripts/asoc_empirical_moo_campaign.py.
# It intentionally overrides the baseline/no-action generated config.
# =============================================================================

try:
    config
except NameError:
    config = {}

if not isinstance(config, dict):
    config = {}

workdir = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/runs/phase_d'
run_name = 'phaseD__cond04_Replica_office1_rgb_depth_desync_s2__balanced_metric_sum__seed43'

config["workdir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/runs/phase_d'
config["run_name"] = 'phaseD__cond04_Replica_office1_rgb_depth_desync_s2__balanced_metric_sum__seed43'
config["run_id"] = 'phaseD__cond04_Replica_office1_rgb_depth_desync_s2__balanced_metric_sum__seed43'
config["policy"] = "asoc"
config["policy_name"] = 'asoc_policy'
config["model_dir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn'
config["policy_path"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/policies/phaseD__cond04_Replica_office1_rgb_depth_desync_s2__balanced_metric_sum__seed43.json'

config["tau_refine"] = 0.353353
config["tau_freeze"] = 0.466031
config["freeze_len"] = 5
config["n_extra"] = 8
config["extra_iters"] = 8

_sg = dict(config.get("splatguard", {}))
_sg.update({
    "enabled": True,
    "active": True,
    "policy": "asoc",
    "policy_name": 'asoc_policy',
    "model_dir": '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn',
    "policy_path": '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/policies/phaseD__cond04_Replica_office1_rgb_depth_desync_s2__balanced_metric_sum__seed43.json',
    "tau_refine": 0.353353,
    "tau_freeze": 0.466031,
    "freeze_len": 5,
    "n_extra": 8,
    "extra_iters": 8,
    "rollback_pose": True,
    "run_id": 'phaseD__cond04_Replica_office1_rgb_depth_desync_s2__balanced_metric_sum__seed43',
    "output_dir": '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/runs/phase_d/phaseD__cond04_Replica_office1_rgb_depth_desync_s2__balanced_metric_sum__seed43',
})
config["splatguard"] = _sg

# Extra aliases for local patched code variants.
config["asoc"] = dict(_sg)
config["guard"] = dict(_sg)
config["splatguard_policy"] = dict(_sg)


seed = 43
config["seed"] = 43
config.setdefault("experiment", {})
if isinstance(config["experiment"], dict):
    config["experiment"]["seed"] = 43

# PHASE D2 ACTIVE VALIDATION OVERRIDE
config["workdir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/runs/phase_d2'
config["run_name"] = 'phaseD2__cond04_Replica_office1_rgb_depth_desync_s2__accept_control__accept_control_mid__seed43'
config["run_id"] = 'phaseD2__cond04_Replica_office1_rgb_depth_desync_s2__accept_control__accept_control_mid__seed43'

config["policy"] = "asoc"
config["policy_name"] = 'accept_control_mid'
config["validation_role"] = 'accept_control'
config["selected_policy_source"] = "phase_d2_active_validation"
config["validation_seed"] = 43

config["tau_refine"] = 0.5
config["tau_freeze"] = 0.9
config["freeze_len"] = 1
config["n_extra"] = 0
config["extra_iters"] = 0
config["model_dir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn'
config["policy_path"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/policies_d2/phaseD2__cond04_Replica_office1_rgb_depth_desync_s2__accept_control__accept_control_mid__seed43.json'

config.setdefault("splatguard", {})
config["splatguard"]["enabled"] = True
config["splatguard"]["active"] = True
config["splatguard"]["mode"] = "policy"
config["splatguard"]["policy"] = "asoc"
config["splatguard"]["policy_name"] = 'accept_control_mid'
config["splatguard"]["validation_role"] = 'accept_control'
config["splatguard"]["model_dir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn'
config["splatguard"]["policy_path"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_CLEAN_ACTIVE_20260806_074754/policies_d2/phaseD2__cond04_Replica_office1_rgb_depth_desync_s2__accept_control__accept_control_mid__seed43.json'
config["splatguard"]["tau_refine"] = 0.5
config["splatguard"]["tau_freeze"] = 0.9
config["splatguard"]["freeze_len"] = 1
config["splatguard"]["n_extra"] = 0
config["splatguard"]["extra_iters"] = 0
config["splatguard"]["rollback_pose"] = True
