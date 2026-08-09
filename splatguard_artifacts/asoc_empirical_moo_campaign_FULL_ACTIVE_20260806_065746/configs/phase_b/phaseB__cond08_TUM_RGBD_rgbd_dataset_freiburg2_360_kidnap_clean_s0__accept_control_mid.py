from importlib.machinery import SourceFileLoader
import copy

_base = SourceFileLoader('sg_base_baseline__tum_rgbd__freiburg2_360_kidnap__real_test__clean__seed42__none', r'/home/tahiti/SplaTAM/configs/tum/splatam.py').load_module()
config = copy.deepcopy(_base.config)
config['workdir'] = r'/home/tahiti/SplaTAM/splatguard_artifacts/runs/baseline'
config['run_name'] = r'baseline__tum_rgbd__freiburg2_360_kidnap__real_test__clean__seed42__none'
config['seed'] = 42
config['primary_device'] = 'cuda:0'
config['use_wandb'] = False
config['report_iter_progress'] = False
config['report_global_progress_every'] = 100000
config['eval_every'] = 100
config['map_every'] = 2
config['keyframe_every'] = 10
config['mapping_window_size'] = 20
config['save_checkpoints'] = False
config['load_checkpoint'] = False
config['scene_radius_depth_ratio'] = 2
config['tracking']['num_iters'] = 30
config['tracking']['use_depth_loss_thres'] = False
config['tracking']['visualize_tracking_loss'] = False
config['mapping']['num_iters'] = 10
config['mapping']['pruning_dict']['stop_after'] = max(1, 10)
config['mapping']['pruning_dict']['prune_every'] = max(1, 10)
config['data']['basedir'] = r'/home/tahiti/SplaTAM/data/TUM_RGBD'
config['data']['gradslam_data_cfg'] = r'/home/tahiti/SplaTAM/configs/data/TUM/freiburg2_xyz.yaml'
config['data']['sequence'] = r'rgbd_dataset_freiburg2_360_kidnap'
config['data']['desired_image_height'] = 480
config['data']['desired_image_width'] = 640
config['data']['tracking_image_height'] = 480
config['data']['tracking_image_width'] = 640
config['data']['densification_image_height'] = 240
config['data']['densification_image_width'] = 320
config['data']['start'] = 0
config['data']['end'] = -1
config['data']['stride'] = 1
config['data']['num_frames'] = -1
config['splatguard'] = {'enabled': True, 'mode': 'collect', 'dataset': 'TUM_RGBD', 'sequence': 'rgbd_dataset_freiburg2_360_kidnap', 'split': 'real_test', 'corruption': 'clean', 'severity': 0, 'corruption_seed': 42, 'run_id': 'baseline__tum_rgbd__freiburg2_360_kidnap__real_test__clean__seed42__none', 'policy_name': 'none', 'model_dir': '', 'policy_path': '', 'device': 'cuda:0', 'window': 10}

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

workdir = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/runs/phase_b'
run_name = 'phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__low_domain_risk_prior'

config["workdir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/runs/phase_b'
config["run_name"] = 'phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__low_domain_risk_prior'
config["run_id"] = 'phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__low_domain_risk_prior'
config["policy"] = "asoc"
config["policy_name"] = 'low_domain_risk_prior'
config["model_dir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn'
config["policy_path"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/policies/phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__low_domain_risk_prior.json'

config["tau_refine"] = 0.535
config["tau_freeze"] = 0.57
config["freeze_len"] = 15
config["n_extra"] = 8
config["extra_iters"] = 8

_sg = dict(config.get("splatguard", {}))
_sg.update({
    "enabled": True,
    "active": True,
    "policy": "asoc",
    "policy_name": 'low_domain_risk_prior',
    "model_dir": '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn',
    "policy_path": '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/policies/phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__low_domain_risk_prior.json',
    "tau_refine": 0.535,
    "tau_freeze": 0.57,
    "freeze_len": 15,
    "n_extra": 8,
    "extra_iters": 8,
    "rollback_pose": True,
    "run_id": 'phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__low_domain_risk_prior',
    "output_dir": '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/runs/phase_b/phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__low_domain_risk_prior',
})
config["splatguard"] = _sg

# Extra aliases for local patched code variants.
config["asoc"] = dict(_sg)
config["guard"] = dict(_sg)
config["splatguard_policy"] = dict(_sg)


seed = 42
config["seed"] = 42
config.setdefault("experiment", {})
if isinstance(config["experiment"], dict):
    config["experiment"]["seed"] = 42

# =============================================================================
# FULL ACTIVE POLICY GRID OVERRIDE
# =============================================================================
config["workdir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/runs/phase_b'
config["run_name"] = 'phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__accept_control_mid'
config["run_id"] = 'phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__accept_control_mid'
config["policy"] = "asoc"
config["policy_name"] = 'accept_control_mid'
config["tau_refine"] = 0.5
config["tau_freeze"] = 0.9
config["freeze_len"] = 1
config["n_extra"] = 0
config["extra_iters"] = 0
config["model_dir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn'
config["policy_path"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/policies/phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__accept_control_mid.json'

config.setdefault("splatguard", {})
config["splatguard"]["enabled"] = True
config["splatguard"]["active"] = True
config["splatguard"]["mode"] = "policy"
config["splatguard"]["policy"] = "asoc"
config["splatguard"]["policy_name"] = 'accept_control_mid'
config["splatguard"]["model_dir"] = '/home/tahiti/SplaTAM/splatguard_artifacts/models/tcn'
config["splatguard"]["policy_path"] = '/home/tahiti/SplaTAM/splatguard_artifacts/asoc_empirical_moo_campaign_FULL_ACTIVE_20260806_065746/policies/phaseB__cond08_TUM_RGBD_rgbd_dataset_freiburg2_360_kidnap_clean_s0__accept_control_mid.json'
config["splatguard"]["tau_refine"] = 0.5
config["splatguard"]["tau_freeze"] = 0.9
config["splatguard"]["freeze_len"] = 1
config["splatguard"]["n_extra"] = 0
config["splatguard"]["extra_iters"] = 0
config["splatguard"]["rollback_pose"] = True
