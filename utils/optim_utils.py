from classes import optimizer


def define_optimizer_manager(config_opti,pointcloud,lr_list_pos,lr_list_rgb,lr_list_sh,lr_list_factor_a,lr_list_factor_b,
                             lr_list_global_scale,
                            lr_list_scale,lr_list_normal,
                            lr_list_sph_gauss_features,lr_list_bandwidth_sharpness,lr_list_lobe_axis):
  config_factor_a,config_factor_b,config_global_scale,config_rgb,config_sh,config_pos,config_scale,config_normal,config_sph_gauss_features,config_bandwidth_sharpness,config_lobe_axis=config_opti.factor_a,config_opti.factor_b,config_opti.global_scale,config_opti.rgb,config_opti.sh,config_opti.position,config_opti.scale,config_opti.normal,config_opti.sph_gauss_features,config_opti.bandwidth_sharpness,config_opti.lobe_axis
  if config_pos.scheduler:
    optim_manag_positions=optimizer.init_ExponentialLR(
    config_pos, pointcloud.positions, lr_decay_steps=(config_pos.decay_step), lr_delay_steps=config_pos.delay_step, lr_list=lr_list_pos,donotuse_steps=config_pos.donotuse_steps
    )#lr_decay_steps=20
  else:
    optim_manag_positions=optimizer.init_ConstantLR(
    config_pos, pointcloud.positions, lr_list=lr_list_pos,donotuse_steps=config_pos.donotuse_steps
    )
  if config_rgb.scheduler:
    optim_manag_rgb=optimizer.init_ExponentialLR(
      config_rgb, pointcloud.rgb, lr_decay_steps=(config_rgb.decay_step), lr_delay_steps=config_rgb.delay_step, lr_list=lr_list_rgb,donotuse_steps=config_rgb.donotuse_steps
    )
  else:
    optim_manag_rgb=optimizer.init_ConstantLR(
      config_rgb, pointcloud.rgb, lr_list=lr_list_rgb,donotuse_steps=config_rgb.donotuse_steps
    )
  if config_sh.scheduler:
    optim_manag_spherical_harmonics=optimizer.init_ExponentialLR(
      config_sh, pointcloud.spherical_harmonics, lr_decay_steps=(config_sh.decay_step), lr_delay_steps=config_sh.delay_step, lr_list=lr_list_sh,donotuse_steps=config_sh.donotuse_steps
    )
  else:
    optim_manag_spherical_harmonics=optimizer.init_ConstantLR(
      config_sh, pointcloud.spherical_harmonics, lr_list=lr_list_sh,donotuse_steps=config_sh.donotuse_steps
    )
  if config_factor_a.scheduler:
    optim_manag_factor_a=optimizer.init_ExponentialLR(
      config_factor_a, pointcloud.factor_a, lr_decay_steps=(config_factor_a.decay_step), lr_delay_steps=config_factor_a.delay_step, lr_list=lr_list_factor_a,donotuse_steps=config_factor_a.donotuse_steps
    )
  else:
    optim_manag_factor_a=optimizer.init_ConstantLR(
      config_factor_a, pointcloud.factor_a, lr_list=lr_list_factor_a,donotuse_steps=config_factor_a.donotuse_steps
    )
  if config_factor_b.scheduler:
    optim_manag_factor_b=optimizer.init_ExponentialLR(
      config_factor_b, pointcloud.factor_b, lr_decay_steps=(config_factor_b.decay_step), lr_delay_steps=config_factor_b.delay_step, lr_list=lr_list_factor_b,donotuse_steps=config_factor_b.donotuse_steps
    )
  else:
    optim_manag_factor_b=optimizer.init_ConstantLR(
      config_factor_b, pointcloud.factor_b, lr_list=lr_list_factor_b,donotuse_steps=config_factor_b.donotuse_steps
    )
  if config_global_scale.scheduler:
      optim_manag_global_scale=optimizer.init_ExponentialLR(
        config_global_scale,pointcloud.global_scale, lr_decay_steps=(config_global_scale.decay_step), lr_delay_steps=config_global_scale.delay_step, lr_list=lr_list_global_scale,donotuse_steps=config_global_scale.donotuse_steps
      )
  else:
      optim_manag_global_scale=optimizer.init_ConstantLR(
        config_global_scale,pointcloud.global_scale, lr_list=lr_list_global_scale,donotuse_steps=config_global_scale.donotuse_steps
      )
  if config_scale.scheduler:
    optim_manag_scale=optimizer.init_ExponentialLR(
      config_scale,pointcloud.radii, lr_decay_steps=(config_scale.decay_step), lr_delay_steps=config_scale.delay_step, lr_list=lr_list_scale,donotuse_steps=config_scale.donotuse_steps
    )
  else:
    optim_manag_scale=optimizer.init_ConstantLR(
      config_scale,pointcloud.radii, lr_list=lr_list_scale,donotuse_steps=config_scale.donotuse_steps
    )
  if config_normal.scheduler:
    print("config.normal.decay_step",config_normal.decay_step)
    optim_manag_normal=optimizer.init_ExponentialLR(
      config_normal,pointcloud.normals, lr_decay_steps=(config_normal.decay_step), lr_delay_steps=config_normal.delay_step, lr_list=lr_list_normal,
        donotuse_steps=config_normal.donotuse_steps
    )
  else:
    optim_manag_normal=optimizer.init_ConstantLR(
      config_normal,pointcloud.normals, lr_list=lr_list_normal,donotuse_steps=config_normal.donotuse_steps
    )
  if config_sph_gauss_features.scheduler:
    optim_manag_sph_gauss_features=optimizer.init_ExponentialLR(
      config_sph_gauss_features,pointcloud.sph_gauss_features, lr_decay_steps=(config_sph_gauss_features.decay_step), lr_delay_steps=config_sph_gauss_features.delay_step, lr_list=lr_list_sph_gauss_features,donotuse_steps=config_sph_gauss_features.donotuse_steps
    )
  else:
    optim_manag_sph_gauss_features=optimizer.init_ConstantLR(
      config_sph_gauss_features,pointcloud.sph_gauss_features, lr_list=lr_list_sph_gauss_features,donotuse_steps=config_sph_gauss_features.donotuse_steps
    )
  if config_bandwidth_sharpness.scheduler:
    optim_manag_bandwidth_sharpness=optimizer.init_ExponentialLR(
      config_bandwidth_sharpness,pointcloud.bandwidth_sharpness, lr_decay_steps=(config_bandwidth_sharpness.decay_step), lr_delay_steps=config_bandwidth_sharpness.delay_step, lr_list=lr_list_bandwidth_sharpness,donotuse_steps=config_bandwidth_sharpness.donotuse_steps
    )
  else:
    optim_manag_bandwidth_sharpness=optimizer.init_ConstantLR(
      config_bandwidth_sharpness,pointcloud.bandwidth_sharpness, lr_list=lr_list_bandwidth_sharpness,donotuse_steps=config_bandwidth_sharpness.donotuse_steps
    )
  if config_lobe_axis.scheduler:
    optim_manag_lobe_axis=optimizer.init_ExponentialLR(
      config_lobe_axis,pointcloud.lobe_axis, lr_decay_steps=(config_lobe_axis.decay_step), lr_delay_steps=config_lobe_axis.delay_step, lr_list=lr_list_lobe_axis,donotuse_steps=config_lobe_axis.donotuse_steps
    )
  else:
    optim_manag_lobe_axis=optimizer.init_ConstantLR(
      config_lobe_axis,pointcloud.lobe_axis, lr_list=lr_list_lobe_axis,donotuse_steps=config_lobe_axis.donotuse_steps
    )
  return [optim_manag_positions,optim_manag_rgb,optim_manag_spherical_harmonics,optim_manag_factor_a,optim_manag_factor_b,
          optim_manag_global_scale,
          optim_manag_scale,optim_manag_normal,optim_manag_sph_gauss_features,optim_manag_bandwidth_sharpness,optim_manag_lobe_axis]
  
