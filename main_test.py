import argparse, os
import torch
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from classes import point_cloud,scene
from scripts import test
from utils.loss_utils import ssim
from lpipsPyTorch import LPIPS
from utils.logging_utils import configure_run_logging
from utils.run_config import RunConfigError, find_run_config, latest_checkpoint_iteration

from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description="Ray Gauss Training.")
parser.add_argument("-output", type=str, default="output", help="Path to output folder")
parser.add_argument("-iter", type=int, default=-1, help="Test iteration")
args = parser.parse_args()

if __name__ == "__main__":
    ############################################################################################################
    path_output = args.output
    #Check if output folder exists
    if not os.path.exists(path_output):
        print("Output folder not found")
        exit()
    configure_run_logging(path_output)
    path_model = os.path.join(path_output, "models")
    test_iter = args.iter
    if test_iter == -1:
        try:
            test_iter = latest_checkpoint_iteration(path_model)
        except RunConfigError as exc:
            parser.error(str(exc))

    config_path = find_run_config(path_output)
    config=OmegaConf.load(config_path)
    if config.scene.eval==False:
        print("This scene was trained with no test data: eval==False")
        exit()
    test_point_cloud=point_cloud.PointCloud(data_type=config.pointcloud.data_type,device=device)
    tested_scene=scene.Scene(config=config,pointcloud=test_point_cloud,train_resolution_radii=config.scene.train_resolution_radii,test_resolution_radii=config.scene.test_resolution_radii,init_pc=False)
    #Load the model
    tested_scene.pointcloud.restore_model(test_iter,path_model,config.training.optimization)

    tested_cams=tested_scene.getTestCameras()
    PSNR_list, gt_images_list, images_list=test.inference(
        tested_scene.pointcloud,
        tested_cams,
        config.training.max_prim_slice,
        rnd_sample=config.training.rnd_sample,
        supersampling=(config.training.supersampling_x, config.training.supersampling_y),
        white_background=config.scene.white_background,
        background_model=test.checkpoint_background(test_point_cloud),
        hard_support_3r=bool(
            getattr(config.training, "hard_gaussian_support_3r", True)
        ),
    )
    path_test_results = os.path.join(path_output, "test_results", f"iter_{test_iter}")
    os.makedirs(os.path.join(path_test_results, "renders"), exist_ok=True)
    os.makedirs(os.path.join(path_test_results, "gts"), exist_ok=True)

    SSIM_list=[]
    LPIPS_list=[]
    lpips_metric = LPIPS(net_type="vgg", version="0.1").to(device).eval()
    with torch.no_grad():
        for i in tqdm(range(len(gt_images_list))):
            path_gt=os.path.join(path_test_results,"gts","gt"+str(i)+".png")
            path_render=os.path.join(path_test_results,"renders","render"+str(i)+".png")
            plt.imsave(path_gt,gt_images_list[i])
            plt.imsave(path_render,images_list[i])
            permute_images=torch.tensor(images_list[i].transpose(2,0,1),dtype=torch.float32,device=device)[None,...]
            permute_gt_images=torch.tensor(gt_images_list[i].transpose(2,0,1),dtype=torch.float32,device=device)[None,...]
            SSIM_list.append(ssim(permute_images,permute_gt_images).item())
            LPIPS_list.append(lpips_metric(permute_images,permute_gt_images).item())

    with open(os.path.join(path_test_results,"metrics.txt"),"w") as f:
        f.write("Mean PSNR SSIM LPIPS\n")
        mean_PSNR=sum(PSNR_list)/len(PSNR_list)
        mean_SSIM=sum(SSIM_list)/len(SSIM_list)
        mean_LPIPS=sum(LPIPS_list)/len(LPIPS_list)
        f.write(str(mean_PSNR)+" "+str(mean_SSIM)+" "+str(mean_LPIPS)+"\n")
        f.write("Iter PSNR SSIM LPIPS\n")
        for i in range(len(PSNR_list)):
            f.write(str(test_iter)+" "+str(PSNR_list[i])+" "+str(SSIM_list[i])+" "+str(LPIPS_list[i])+"\n")
