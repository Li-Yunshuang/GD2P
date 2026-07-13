import torch
import matplotlib.pyplot as plt
from PIL import Image as Im

from isaacgym import gymapi
# from utils.torch_jit_utils import *

class CameraConfig:
    def __init__(self, width, height):
        self.width = width
        self.height = height

        # Create camera properties
        self.camera_props = gymapi.CameraProperties()
        self.camera_props.width = self.width
        self.camera_props.height = self.height
        self.camera_props.enable_tensors = False  # Enable GPU tensor output

class FixedCameraConfig(CameraConfig):
    def __init__(self, width, height, camera_position: list, camera_target):
        assert len(camera_position) == 3
        assert len(camera_target) == 3

        super().__init__(width, height)

        # Camera default state
        x, y, z = camera_position
        self.camera_position = gymapi.Vec3(x, y, z)
        x, y, z = camera_target
        self.camera_target = gymapi.Vec3(x, y, z)

class WristCameraConfig(CameraConfig):
    def __init__(self, width, height, camera_transform):
        assert len(camera_transform) == 2
        assert "position" in camera_transform
        assert "rotation" in camera_transform
        assert len(camera_transform["position"]) == 3
        assert len(camera_transform["rotation"]) == 3

        super().__init__(width, height)

        # Camera default state
        self.camera_transform = gymapi.Transform()
        x, y, z = camera_transform["position"]
        self.camera_transform.p = gymapi.Vec3(x, y, z)
        x, y, z = camera_transform["rotation"]
        self.camera_transform.r = gymapi.Quat().from_euler_zyx(x, y, z)

class CameraPointCloudState:
    def __init__(self, cameras, camera_pc_config = None, device = "cuda:0"):
        # self.cameras = {
        #     "left": FixedCameraConfig(
        #         640, 480, 
        #         [1.0, 0.0, 0.5], [0.5, 0.0, 0.3]
        #     ),
        #     "wrist": WristCameraConfig(
        #         640, 480, 
        #         {"position": [0.03, 0.107-0.098, 0.067 + 0.107], "rotation": [3.141, -3.141 + 0.5, 1.571]}
        #     )
        # }
        self.cameras = cameras

        self.point_cloud_downsample_num = 8000
        self.point_cloud_bounding_box = [[-0.5, 0.5], [1e-3, 0.8], [-0.5, 0.5]] # x, y--gravity, z
        self.sample_mathed = 'random'
        self.depth_bar = 10

        self.debug_camera = False
        self.debug_point_cloud = False

        if self.debug_point_cloud:
            import open3d as o3d
            from utils.o3dviewer import PointcloudVisualizer
            self.pointCloudVisualizer = PointcloudVisualizer()
            self.pointCloudVisualizerInitialized = False
            self.o3d_pc = o3d.geometry.PointCloud()
        else :
            self.pointCloudVisualizer = None
        
        # to be set by the environment
        self.cameras_depth_images_tensor = {cam_name: [] for cam_name in self.cameras}
        self.cameras_color_images_tensor = {cam_name: [] for cam_name in self.cameras}
        self.cameras_camera_view_matrixs = {cam_name: [] for cam_name in self.cameras}
        self.cameras_camera_proj_matrixs = {cam_name: [] for cam_name in self.cameras}
        self.cameras_camera_u2 = {cam_name: None for cam_name in self.cameras}
        self.cameras_camera_v2 = {cam_name: None for cam_name in self.cameras}
        
        self.num_envs = None
        self.device = device

    def get_num_cameras(self):
        return len(self.cameras)
    
    def _get_cam_env_raw_point_cloud(self, camera_name, env_index, bounding_box=None) -> torch.Tensor:
        assert camera_name in self.cameras
        assert env_index < self.num_envs
        assert camera_name != "wrist"

        raw_points = depth_image_to_point_cloud_GPU(
            self.cameras_depth_images_tensor[camera_name][env_index], 
            self.cameras_camera_view_matrixs[camera_name][env_index], 
            self.cameras_camera_proj_matrixs[camera_name][env_index], 
            self.cameras_camera_u2[camera_name], 
            self.cameras_camera_v2[camera_name], 
            self.cameras[camera_name].width,
            self.cameras[camera_name].height,
            self.depth_bar, "cuda")

        if bounding_box != None:
            assert len(bounding_box) == 3
            for i in range(3):
                assert len(bounding_box[i]) == 2
            raw_points = raw_points[(raw_points[:, 0] > bounding_box[0][0]) & (raw_points[:, 0] < bounding_box[0][1])]
            raw_points = raw_points[(raw_points[:, 1] > bounding_box[1][0]) & (raw_points[:, 1] < bounding_box[1][1])]
            raw_points = raw_points[(raw_points[:, 2] > bounding_box[2][0]) & (raw_points[:, 2] < bounding_box[2][1])]
        
        assert raw_points.shape[1] == 3

        return raw_points

    def get_point_cloud_cam_single(self, camera_name, env_index, bounding_box=None) -> torch.Tensor:
        points = self._get_cam_env_raw_point_cloud(camera_name, env_index, bounding_box)
        sampled_points = self._sample_points(points, self.point_cloud_downsample_num, self.sample_mathed)
        
        assert sampled_points.shape[0] == self.point_cloud_downsample_num
        assert sampled_points.shape[1] == 3

        return sampled_points
    
    def get_point_cloud_cam_fused(self, env_index, bounding_box=None) -> torch.Tensor:
        points = []
        for camera_name in self.cameras:
            if camera_name == "wrist":
                continue # Skip wrist camera
            points.append(self._get_cam_env_raw_point_cloud(camera_name, env_index, bounding_box))
        points = torch.cat(points, dim=0)
        sampled_points = self._sample_points(points, self.point_cloud_downsample_num, self.sample_mathed)
        
        assert sampled_points.shape[0] == self.point_cloud_downsample_num
        assert sampled_points.shape[1] == 3

        return sampled_points
    
    def get_point_cloud_all(self) -> torch.Tensor:
        env_points = []
        for env_index in range(self.num_envs):
            env_points.append(self.get_point_cloud_cam_fused(env_index, bounding_box=self.point_cloud_bounding_box))
        env_points = torch.stack(env_points, dim=0) # (envs, points, 3)

        assert env_points.shape[0] == self.num_envs
        assert env_points.shape[1] == self.point_cloud_downsample_num
        assert env_points.shape[2] == 3

        return env_points

    def _rand_row(self, tensor, dim_needed):  
        row_total = tensor.shape[0]
        assert row_total >= dim_needed, "dim_needed is larger than row_total"
        return tensor[torch.randint(low=0, high=row_total, size=(dim_needed,)),:]

    def _sample_points(self, points, sample_num=100, sample_mathed='furthest'):
        if sample_mathed == 'random':
            sampled_points = self._rand_row(points, sample_num)
        return sampled_points

    def visualize_camera(self, is_depth_image=False, camera_name="left", env_id=0):
        if self.debug_camera == False:
            return
        
        plt.figure("CAMERA_RGBD_DEBUG")

        if is_depth_image:
            image_tensor = self.cameras_depth_images_tensor[camera_name][env_id]
            image_tensor = torch.clamp(image_tensor, -1, 1)
            image_tensor = scale(image_tensor, to_torch([0], dtype=torch.float, device=self.device),
                                                            to_torch([256], dtype=torch.float, device=self.device))
        else:
            image_tensor = self.cameras_color_images_tensor[camera_name][env_id]
        
        camera_image = image_tensor.cpu().numpy()
        camera_image = Im.fromarray(camera_image)
    
        print(camera_image)
        plt.imshow(camera_image)
        plt.pause(1e-9)
    
    def visualize_point_cloud(self, camera_name="fused", env_id=0):
        if self.debug_point_cloud == False:
            return
        
        if camera_name == "fused":
            env_points = self.get_point_cloud_cam_fused(env_id, bounding_box=self.point_cloud_bounding_box)
        else:
            env_points = self.get_point_cloud_cam_single(camera_name, env_id, bounding_box=self.point_cloud_bounding_box)

        if self.pointCloudVisualizer != None :
            import open3d as o3d
            points = env_points[:, :3].cpu().numpy()
            # colors = plt.get_cmap()(first_env_points[:, 3].cpu().numpy())
            self.o3d_pc.points = o3d.utility.Vector3dVector(points)
            # self.o3d_pc.colors = o3d.utility.Vector3dVector(colors[..., :3])

        if self.pointCloudVisualizerInitialized == False :
            self.pointCloudVisualizer.add_geometry(self.o3d_pc)
            self.pointCloudVisualizerInitialized = True
        else :
            self.pointCloudVisualizer.update(self.o3d_pc)
    
@torch.jit.script
def depth_image_to_point_cloud_GPU(camera_tensor, camera_view_matrix_inv, camera_proj_matrix, 
                                   u, v, width:float, height:float, depth_bar:float, device:torch.device):
    # time1 = time.time()
    depth_buffer = camera_tensor.to(device)

    # Get the camera view matrix and invert it to transform points from camera to world space
    vinv = camera_view_matrix_inv

    # Get the camera projection matrix and get the necessary scaling
    # coefficients for deprojection
    
    proj = camera_proj_matrix
    fu = 2/proj[0, 0]
    fv = 2/proj[1, 1]

    centerU = width/2
    centerV = height/2

    Z = depth_buffer
    X = -(u-centerU)/width * Z * fu
    Y = (v-centerV)/height * Z * fv

    Z = Z.view(-1)
    valid = Z > -depth_bar
    X = X.view(-1)
    Y = Y.view(-1)

    position = torch.vstack((X, Y, Z, torch.ones(len(X), device=device)))[:, valid]
    position = position.permute(1, 0)
    position = position@vinv # TODO: position = position @ vinv.T  # Note the transpose

    points = position[:, 0:3]

    return points