#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
from glob import glob
import imageio.v2 as imageio
import skimage
import cv2
import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from utils.graphics_utils import BasicPointCloud
from skimage.restoration import denoise_tv_chambolle
from decimal import Decimal, ROUND_HALF_UP


class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FoVy: np.array
    FoVx: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    mask: np.array = None
    Px: float = 0.5
    Py: float = 0.5
    z_near: float = 0.1
    z_far: float = 100.0
    

class SceneInfo(NamedTuple):
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist) # Half the diagonal of the bounding box
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, images_folder,zmin_zmax=None,resize_im=False,scale=1):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        #sys.stdout.write('\r')
        # the exact output you're looking for:
        #sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        #sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FoVy = focal2fov(focal_length_x, height)
            FoVx = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FoVy = focal2fov(focal_length_y, height)
            FoVx = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)
        if resize_im:
            orig_w, orig_h = image.size
            # resolution = (int(orig_w / scale), int(orig_h / scale))
            resolution = round(orig_w/(scale)), round(orig_h/(scale))
            image=image.resize(resolution)

        if zmin_zmax is not None:
            z_near, z_far = zmin_zmax[idx]
            cam_info = CameraInfo(uid=uid, R=R, T=T, FoVy=FoVy, FoVx=FoVx, image=image,
                                    image_path=image_path, image_name=image_name, width=width, height=height, z_near=z_near, z_far=z_far)
        else:
            cam_info = CameraInfo(uid=uid, R=R, T=T, FoVy=FoVy, FoVx=FoVx, image=image,
                              image_path=image_path, image_name=image_name, width=width, height=height)
        cam_infos.append(cam_info)
        # cam_info = CameraInfo(uid=uid, R=R, T=T, FoVy=FoVy, FoVx=FoVx, image=image,
        #                       image_path=image_path, image_name=image_name, width=width, height=height)
    sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    #If normals are not present, just return zeros
    try:
        normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    except:
        normals = np.zeros_like(positions)
        # normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, eval, config,llffhold=8):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    #Open poses_bounds.npy if it exists
    if os.path.exists(os.path.join(path, "poses_bounds.npy")):
        poses_bounds = np.load(os.path.join(path, "poses_bounds.npy"))
        zmin_zmax = poses_bounds[:, 15:17]            
        cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir), zmin_zmax=zmin_zmax)
    else:
        cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))
    
    # cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []
    nerf_normalization = getNerfppNorm(train_cam_infos)

    #########################################Mip NeRF Multi-scale like dataset############################################
    own_resize_im=True #If true, the image will be resized there, if false, we use the image folder with the resized images, to match mip-splatting way of training
    
    #Merge config.scene.train_resolution_radii and config.scene.test_resolution_radii
    radii_list=config.scene.train_resolution_radii+config.scene.test_resolution_radii
    #Extract the unique values 
    radii_list = list(set(radii_list))
    if len(radii_list) > 0:
        train_cam_infos = {}
        test_cam_infos = {}
        for scale in radii_list:
            #Check if images folder exists for this resolution
            if own_resize_im:
                images_folder=os.path.join(path, reading_dir)
            else:
                images_folder = os.path.join(path, reading_dir + f"_{int(scale)}") if scale != 1.0 else os.path.join(path, reading_dir)
            if os.path.exists(images_folder):
                scaled_intrinsics=cam_intrinsics.copy()
                #Scale the intrinsics
                for key in scaled_intrinsics:
                    #Round to nearest integer
                    nearest_width =int( Decimal(scaled_intrinsics[key].width/scale).to_integral_value(rounding=ROUND_HALF_UP))
                    ratio_x = nearest_width/scaled_intrinsics[key].width
                    scaled_intrinsics[key]=scaled_intrinsics[key]._replace(width=nearest_width)
                    nearest_height =int( Decimal(scaled_intrinsics[key].height/scale).to_integral_value(rounding=ROUND_HALF_UP))
                    ratio_y = nearest_height/scaled_intrinsics[key].height
                    scaled_intrinsics[key]=scaled_intrinsics[key]._replace(height=nearest_height)
                    if scaled_intrinsics[key].model=="SIMPLE_PINHOLE":
                        scaled_intrinsics[key]=scaled_intrinsics[key]._replace(model="PINHOLE")
                        f=scaled_intrinsics[key].params[0]
                        cx,cy=scaled_intrinsics[key].params[1],scaled_intrinsics[key].params[2]
                        fx,fy=f*ratio_x,f*ratio_y
                        cx,cy=cx*ratio_x,cy*ratio_y
                    elif scaled_intrinsics[key].model=="PINHOLE":
                        fx,fy,cx,cy=scaled_intrinsics[key].params
                        fx,fy,cx,cy=fx*ratio_x,fy*ratio_y,cx*ratio_x,cy*ratio_y
                    scaled_params=np.array([fx,fy,cx,cy])
                    scaled_intrinsics[key]=scaled_intrinsics[key]._replace(params=scaled_params)
                    # scaled_intrinsics[key]=scaled_intrinsics[key]._replace(params=(scaled_intrinsics[key].params[0]*ratio_x,scaled_intrinsics[key].params[1]*ratio_y,scaled_intrinsics[key].params[2]*ratio_x,scaled_intrinsics[key].params[3]*ratio_y))
                #Load it
                #Open poses_bounds.npy if it exists
                if os.path.exists(os.path.join(path, "poses_bounds.npy")):
                    poses_bounds = np.load(os.path.join(path, "poses_bounds.npy"))
                    zmin_zmax = poses_bounds[:, 15:17]
                    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=scaled_intrinsics, images_folder=images_folder, zmin_zmax=zmin_zmax,resize_im=own_resize_im,scale=scale)
                else:
                    cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=scaled_intrinsics, images_folder=images_folder,resize_im=own_resize_im,scale=scale)
                
                # cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, images_folder=os.path.join(path, reading_dir))
                cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)           
                        
                if eval:
                    train_cam_infos_scale = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
                    test_cam_infos_scale = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
                else:
                    train_cam_infos_scale = cam_infos
                    test_cam_infos_scale = []
                train_cam_infos[scale] = train_cam_infos_scale
                test_cam_infos[scale] = test_cam_infos_scale
            else:
                print(f"Images folder for scale {scale} not found, skipping...")
    ########################################################################################################################

    if config.pointcloud.init_method=="ply":
        ply_path = config.pointcloud.ply.ply_path
        bin_path = os.path.join(path, "sparse/0/points3D.bin")
        txt_path = os.path.join(path, "sparse/0/points3D.txt")
        if not os.path.exists(ply_path):
            print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
            try:
                xyz, rgb, _ = read_points3D_binary(bin_path)
            except:
                xyz, rgb, _ = read_points3D_text(txt_path)
            storePly(ply_path, xyz, rgb)

    scene_info = SceneInfo(train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           )
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png", denoising_image = False):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1
            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)

            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])

            if (denoising_image):
                arr = denoise_tv_chambolle(arr, weight=0.02, eps=0.0002, max_num_iter=200, channel_axis=-1)
                denoised_image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")
                denoised_cam_name = os.path.join(path, frame["file_path"] +'_denoised' + extension)
                denoised_image_path = os.path.join(path, denoised_cam_name)
                denoised_image.save(denoised_image_path)

            image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")
            

            FoVy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FoVy = FoVy
            FoVx = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FoVy=FoVy, FoVx=FoVx, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, config,extension=".png"):
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    if config.pointcloud.init_method=="ply":
        ply_path = config.pointcloud.ply.ply_path
        if not os.path.exists(ply_path): #If the ply file does not exist, we generate a random point cloud
            # Since this data set has no colmap data, we start with random points
            num_pts = config.pointcloud.ply.n_rnd_pts
            print(f"Generating random point cloud ({num_pts})...")
            
            # We create random points inside the bounds of the synthetic Blender scenes

            xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
            shs = np.random.random((num_pts, 3)) / 255.0

            storePly(ply_path, xyz, SH2RGB(shs) * 255) 
            
    scene_info = SceneInfo(train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           )
    return scene_info


def readMultiScale(path, white_background,split, only_highres=False):
    #Read Multiscale but only works for the NeRF multiscale dataset
    cam_infos = []
    
    with open(os.path.join(path, 'metadata.json'), 'r') as fp:
        meta = json.load(fp)[split]
        
    meta = {k: np.array(meta[k]) for k in meta}
    
    #if only_highres is True, we only load the high resolution images else we load all images and store it by resolution in a dictionary
    if not only_highres:
        cam_infos = {}
        cam_infos[1.0]=[]
        cam_infos[2.0]=[]
        cam_infos[4.0]=[]
        cam_infos[8.0]=[]
    # should now have ['pix2cam', 'cam2world', 'width', 'height'] in self.meta
    for idx, relative_path in enumerate(meta['file_path']):
        if only_highres and not relative_path.endswith("d0.png"):
            continue
        image_path = os.path.join(path, relative_path)
        image_name = Path(image_path).stem
        
        # NeRF 'transform_matrix' is a camera-to-world transform
        c2w = meta["cam2world"][idx]
        # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
        c2w[:3, 1:3] *= -1

        # get the world-to-camera transform and set R, T
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
        T = w2c[:3, 3]

        image = Image.open(image_path)

        im_data = np.array(image.convert("RGBA"))

        bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

        norm_data = im_data / 255.0
        arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
        image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")

        fovx = focal2fov(meta["focal"][idx], image.size[0])
        FoVy = focal2fov(meta["focal"][idx], image.size[1])
        FoVy = FoVy 
        FoVx = fovx

        if only_highres:
            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FoVy=FoVy, FoVx=FoVx, image=image,
                        image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
        else:
            width = meta["width"][idx] #Not very clean but ok for now
            scale=800.0/width
            cam_infos[scale].append(CameraInfo(uid=idx, R=R, T=T, FoVy=FoVy, FoVx=FoVx, image=image,
                        image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
    return cam_infos


def readMultiScaleNerfSyntheticInfo(path,name_ply, white_background, eval,load_allres=False):
    train_cam_infos = readMultiScale(path, white_background, "train", only_highres=(not load_allres))
    #By default, we load all resolutions for testing
    test_cam_infos = readMultiScale(path, white_background, "test", only_highres=False)
    if not eval:
        print("adding test cameras to training")
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    #If train_cam_infos is a dictionary, then it is a native multi-scale dataset
    if isinstance(train_cam_infos, dict):
        nerf_normalization = getNerfppNorm(train_cam_infos[1.0])
    else:
        nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, name_ply)
    print("ply path", ply_path)
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


def glob_imgs(path):
    imgs = []
    for ext in ['*.png', '*.jpg', '*.JPEG', '*.JPG']:
        imgs.extend(glob(os.path.join(path, ext)))
    return imgs

def load_rgb(path):
    img = imageio.imread(path)
    img = skimage.img_as_float32(img)

    # pixel values between [-1,1]
    img -= 0.5
    img *= 2.
    img = img.transpose(2, 0, 1)
    return img

def load_mask(path):
    alpha = imageio.imread(path, mode='F')
    alpha = skimage.img_as_float32(alpha) / 255
    return alpha


def readIDRCameras(path, apply_object_masks=True, white_background=True):
    # copy from IDR: https://github.com/lioryariv/idr/

    assert os.path.exists(path), "Data directory is empty"

    image_dir = '{0}/image'.format(path)
    image_paths = sorted(glob_imgs(image_dir))
    mask_dir = '{0}/mask'.format(path)
    mask_paths = sorted(glob_imgs(mask_dir))
    cam_file = '{0}/cameras_sphere.npz'.format(path)

    if mask_paths and len(mask_paths) != len(image_paths):
        raise ValueError(f"Expected one mask per image, got {len(mask_paths)} masks for {len(image_paths)} images")

    with np.load(cam_file) as cameras:
        scale_mats = [cameras[f"scale_mat_{i}"].astype(np.float32) for i in range(len(image_paths))]
        world_mats = [cameras[f"world_mat_{i}"].astype(np.float32) for i in range(len(image_paths))]

    background = 255.0 if white_background else 0.0
    cam_infos = []
    for i, image_path in enumerate(image_paths):
        P = world_mats[i] @ scale_mats[i]
        K, R, t = cv2.decomposeProjectionMatrix(P[:3, :4])[:3]
        K = K / K[2, 2]
        t = t[:3, :] / t[3:, :]
        T = -R @ t
        T = T[:, 0]
        R = R.T

        image_name = Path(image_path).stem
        suffix = image_name.rsplit("_", 1)[-1]
        uid = int(suffix) if suffix.isdecimal() else i
        image = (load_rgb(image_path).transpose(1, 2, 0) * 0.5 + 0.5) * 255
        mask = load_mask(mask_paths[i]) if mask_paths else np.ones(image.shape[:2], dtype=np.float32)
        if image.shape[-1] == 4:
            mask *= image[..., 3] / 255
            image = image[..., :3]
        if apply_object_masks:
            image = image * mask[..., None] + (1.0 - mask[..., None]) * background

        image = Image.fromarray(image.astype(np.uint8))
        px, py = K[:2, 2] / image.size
        cam_infos.append(CameraInfo(
            uid=uid, R=R, T=T,
            FoVy=focal2fov(K[1, 1], image.height), FoVx=focal2fov(K[0, 0], image.width),
            image=image, image_path=image_path, image_name=image_name,
            width=image.width, height=image.height, mask=mask[None], Px=px, Py=py,
        ))
    return cam_infos, scale_mats


def readIDRSceneInfo(path, eval,config, testskip=8):
    use_neural_background = bool(getattr(config.training, "use_neural_background", False))
    cam_infos, scale_mats = readIDRCameras(
        path, apply_object_masks=not use_neural_background, white_background=config.scene.white_background
    )

    if eval:
        # test_cams = [i for i in range(len(cam_infos)) if i % testskip == 0]
        # test split following NeuS2
        test_cams = [8, 13, 16, 21, 26, 31, 34]
        if len(cam_infos) > 56:
            test_cams.append(56)

        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx not in test_cams]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx in test_cams]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []
    

    nerf_normalization = getNerfppNorm(train_cam_infos)

    scene_info = SceneInfo(train_cameras=train_cam_infos,
                        test_cameras=test_cam_infos,
                        nerf_normalization=nerf_normalization,
                        )
    
    return scene_info,scale_mats

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo,
    "Multi-scale": readMultiScaleNerfSyntheticInfo,
    "IDR": readIDRSceneInfo
}
