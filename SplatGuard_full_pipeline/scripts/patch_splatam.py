from __future__ import annotations

import py_compile
import shutil
from pathlib import Path

ROOT = Path('/home/tahiti/SplaTAM')
SOURCE = ROOT / 'scripts' / 'splatam.py'
TARGET = ROOT / 'scripts' / 'splatguard_slam.py'
PATCH_VERSION = 'splatguard-2026-08-02-v1'


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'Patch point {label!r}: expected exactly one match, found {count}.')
    return text.replace(old, new, 1)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    source = SOURCE.read_text(encoding='utf-8')
    text = source

    text = replace_once(
        text,
        'from diff_gaussian_rasterization import GaussianRasterizer as Renderer\n',
        'from diff_gaussian_rasterization import GaussianRasterizer as Renderer\n'
        'from splatguard.corruptions import wrap_dataset\n'
        'from splatguard.runtime import SplatGuardController, capture_tracking_diagnostics\n',
        'imports',
    )

    text = replace_once(
        text,
        "    weighted_losses['loss'] = loss\n\n    return loss, variables, weighted_losses\n",
        "    weighted_losses['loss'] = loss\n"
        "    if tracking:\n"
        "        capture_tracking_diagnostics(\n"
        "            params=params, curr_data=curr_data, variables=variables,\n"
        "            iter_time_idx=iter_time_idx, im=im, depth=depth,\n"
        "            silhouette=silhouette, uncertainty=uncertainty, mask=mask,\n"
        "            radius=radius, weighted_losses=weighted_losses,\n"
        "            tracking_iteration=tracking_iteration,\n"
        "        )\n\n"
        "    return loss, variables, weighted_losses\n",
        'diagnostic capture',
    )

    text = replace_once(
        text,
        '    os.makedirs(eval_dir, exist_ok=True)\n\n    # Init WandB\n',
        '    os.makedirs(eval_dir, exist_ok=True)\n'
        '    sg_controller = SplatGuardController(config.get("splatguard", {}), output_dir)\n\n'
        '    # Init WandB\n',
        'controller initialization',
    )

    text = replace_once(
        text,
        '    num_frames = dataset_config["num_frames"]\n',
        '    dataset = wrap_dataset(dataset, config, role="main")\n'
        '    num_frames = dataset_config["num_frames"]\n',
        'main dataset wrapper',
    )

    text = replace_once(
        text,
        '        # Initialize Parameters, Canonical & Densification Camera parameters\n',
        '        densify_dataset = wrap_dataset(densify_dataset, config, role="densify")\n'
        '        # Initialize Parameters, Canonical & Densification Camera parameters\n',
        'densify dataset wrapper',
    )

    text = replace_once(
        text,
        '        tracking_color, _, tracking_intrinsics, _ = tracking_dataset[0]\n',
        '        tracking_dataset = wrap_dataset(tracking_dataset, config, role="tracking")\n'
        '        tracking_color, _, tracking_intrinsics, _ = tracking_dataset[0]\n',
        'tracking dataset wrapper',
    )

    text = replace_once(
        text,
        '    for time_idx in tqdm(range(checkpoint_time_idx, num_frames)):\n'
        '        # Load RGBD frames incrementally instead of all frames\n',
        '    for time_idx in tqdm(range(checkpoint_time_idx, num_frames)):\n'
        '        sg_frame_start_time = time.time()\n'
        '        # Load RGBD frames incrementally instead of all frames\n',
        'frame timer',
    )

    text = replace_once(
        text,
        "        if time_idx > 0:\n"
        "            params = initialize_camera_pose(params, time_idx, forward_prop=config['tracking']['forward_prop'])\n"
        "        # Tracking\n",
        "        if time_idx > 0:\n"
        "            params = initialize_camera_pose(params, time_idx, forward_prop=config['tracking']['forward_prop'])\n"
        "        sg_prior_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()\n"
        "        sg_prior_tran = params['cam_trans'][..., time_idx].detach().clone()\n"
        "        # Tracking\n",
        'prior pose capture',
    )

    intervention = '''        sg_decision = sg_controller.decide(time_idx, params, gt_w2c, variables)
        if (time_idx > 0 and not config['tracking']['use_gt_poses'] and
                sg_decision.action == 'refine' and sg_decision.extra_iters > 0):
            optimizer = initialize_optimizer(params, config['tracking']['lrs'], tracking=True)
            sg_extra_bar = tqdm(range(sg_decision.extra_iters), desc=f"SplatGuard Refine: {time_idx}")
            for sg_extra_iter in range(sg_decision.extra_iters):
                loss, variables, losses = get_loss(
                    params, tracking_curr_data, variables, iter_time_idx,
                    config['tracking']['loss_weights'], config['tracking']['use_sil_for_loss'],
                    config['tracking']['sil_thres'], config['tracking']['use_l1'],
                    config['tracking']['ignore_outlier_depth_loss'], tracking=True,
                    plot_dir=eval_dir, visualize_tracking_loss=False,
                    tracking_iteration=config['tracking']['num_iters'] + sg_extra_iter,
                )
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    if loss < current_min_loss:
                        current_min_loss = loss
                        candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()
                        candidate_cam_tran = params['cam_trans'][..., time_idx].detach().clone()
                sg_extra_bar.update(1)
            sg_extra_bar.close()
            with torch.no_grad():
                params['cam_unnorm_rots'][..., time_idx] = candidate_cam_unnorm_rot
                params['cam_trans'][..., time_idx] = candidate_cam_tran
        if time_idx > 0 and sg_decision.action == 'freeze' and sg_decision.rollback_pose:
            with torch.no_grad():
                params['cam_unnorm_rots'][..., time_idx] = sg_prior_rot
                params['cam_trans'][..., time_idx] = sg_prior_tran
        # Update the runtime numbers
        tracking_end_time = time.time()
'''
    text = replace_once(
        text,
        '        # Update the runtime numbers\n        tracking_end_time = time.time()\n',
        intervention,
        'intervention block',
    )

    text = replace_once(
        text,
        "        if time_idx == 0 or (time_idx+1) % config['map_every'] == 0:\n",
        "        if (time_idx == 0 or (time_idx+1) % config['map_every'] == 0) and sg_controller.allow_mapping(time_idx, sg_decision):\n",
        'mapping gate',
    )

    old_keyframe = """        if ((time_idx == 0) or ((time_idx+1) % config['keyframe_every'] == 0) or \\
                    (time_idx == num_frames-2)) and (not torch.isinf(curr_gt_w2c[-1]).any()) and (not torch.isnan(curr_gt_w2c[-1]).any()):
"""
    new_keyframe = """        if sg_controller.allow_keyframe(time_idx, sg_decision) and (((time_idx == 0) or ((time_idx+1) % config['keyframe_every'] == 0) or \\
                    (time_idx == num_frames-2)) and (not torch.isinf(curr_gt_w2c[-1]).any()) and (not torch.isnan(curr_gt_w2c[-1]).any())):
"""
    text = replace_once(text, old_keyframe, new_keyframe, 'keyframe gate')

    text = replace_once(
        text,
        '        # Increment WandB Time Step\n',
        '        sg_controller.log_frame(\n'
        '            time_idx, params, gt_w2c, variables, sg_decision,\n'
        '            frame_runtime_s=time.time() - sg_frame_start_time,\n'
        '        )\n\n'
        '        # Increment WandB Time Step\n',
        'frame logging',
    )

    text = replace_once(
        text,
        '    # Compute Average Runtimes\n',
        '    sg_controller.close()\n'
        '    # Compute Average Runtimes\n',
        'controller close',
    )

    old_eval = """    # Evaluate Final Parameters
    with torch.no_grad():
        if config['use_wandb']:
            eval(dataset, params, num_frames, eval_dir, sil_thres=config['mapping']['sil_thres'],
                 wandb_run=wandb_run, wandb_save_qual=config['wandb']['eval_save_qual'],
                 mapping_iters=config['mapping']['num_iters'], add_new_gaussians=config['mapping']['add_new_gaussians'],
                 eval_every=config['eval_every'])
        else:
            eval(dataset, params, num_frames, eval_dir, sil_thres=config['mapping']['sil_thres'],
                 mapping_iters=config['mapping']['num_iters'], add_new_gaussians=config['mapping']['add_new_gaussians'],
                 eval_every=config['eval_every'])
"""
    new_eval = """    # Evaluate Final Parameters
    try:
        with torch.no_grad():
            if config['use_wandb']:
                eval(dataset, params, num_frames, eval_dir, sil_thres=config['mapping']['sil_thres'],
                     wandb_run=wandb_run, wandb_save_qual=config['wandb']['eval_save_qual'],
                     mapping_iters=config['mapping']['num_iters'], add_new_gaussians=config['mapping']['add_new_gaussians'],
                     eval_every=config['eval_every'])
            else:
                eval(dataset, params, num_frames, eval_dir, sil_thres=config['mapping']['sil_thres'],
                     mapping_iters=config['mapping']['num_iters'], add_new_gaussians=config['mapping']['add_new_gaussians'],
                     eval_every=config['eval_every'])
    except Exception as sg_eval_error:
        print(f'SplatGuard: final SplaTAM evaluation failed but frame diagnostics are retained: {sg_eval_error}')
        with open(os.path.join(output_dir, 'eval_failure.txt'), 'w') as sg_eval_file:
            sg_eval_file.write(repr(sg_eval_error))
"""
    text = replace_once(text, old_eval, new_eval, 'robust final evaluation')

    text = replace_once(
        text,
        '    save_params(params, output_dir)\n    # Close WandB Run\n',
        '    save_params(params, output_dir)\n'
        '    sg_controller.mark_complete()\n'
        '    # Close WandB Run\n',
        'completion marker',
    )

    header = f'# PATCHED_BY = {PATCH_VERSION!r}\n'
    TARGET.write_text(header + text, encoding='utf-8')
    py_compile.compile(str(TARGET), doraise=True)
    print(f'[OK] Created {TARGET}')
    print(f'[OK] Original remains unchanged: {SOURCE}')


if __name__ == '__main__':
    main()
